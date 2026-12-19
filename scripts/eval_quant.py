"""Storage-format check for the Placard index: how much match quality does each
way of storing the 512-d CLIP vectors cost?

The published index only keeps int4 rows, so this script first rebuilds float
vectors for every work it can download (same CLIP model, same mean-centering as
the site), then stores those float vectors in each format below and runs the
same phone-photo queries against every one:

  float32           baseline, 2048 bytes per work
  float16           1024 bytes per work
  int8-row          symmetric, one float32 scale per row (max |x|), 516 bytes
  int8-dim          asymmetric per dimension (min/max calibrated on the index),
                    plus a float32 per-row norm fix, 516 bytes
  int4-row          the live format: symmetric, per-row scale, levels -7..7, 260 bytes
  int4-dim          asymmetric per dimension, 16 levels, plus row norm, 260 bytes
  binary            sign bits only, 64 bytes
  int4-row + f16@K  search int4-row, re-score the top K (50, 100) with float16
  binary + f16@K    search sign bits, re-score the top K with float16

Every dequantized row is re-normalized before scoring (the site does the same).
Queries stay float32, as they are computed live in the browser.

It also runs every format on smaller random sub-indexes (targets always kept)
to show how the gap moves as the index grows: more works means more look-alikes.

Writes stages/eval/output/quant_report.md, quant_results.json and
index_vectors.npz (the rebuilt vectors, so later runs can skip the downloads with
--vectors).

Usage:
  py -I scripts/eval_quant.py --queries-per-museum 300 --device cpu
  py -I scripts/eval_quant.py --self-test   # quantizer and ranking math only, no model or network
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np  # noqa: E402

import eval_retrieval as ev  # noqa: E402
import ingest_met as met  # noqa: E402

EVAL_OUT = ev.EVAL_OUT
TOP_K_RERANK = ev.TOP_K_RERANK
RESCORE_KS = (50, 100)


# ---------------------------------------------------------------- quantizers

def renorm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def q_float16(x: np.ndarray) -> np.ndarray:
    return renorm(x.astype(np.float16).astype(np.float32))


def q_row_symmetric(x: np.ndarray, qmax: int) -> np.ndarray:
    scale = np.abs(x).max(axis=1, keepdims=True)
    scale = np.where(scale < 1e-12, 1.0, scale)
    q = np.clip(np.rint(x / scale * qmax), -qmax, qmax)
    return renorm(q * (scale / qmax))


def q_dim_asymmetric(x: np.ndarray, bits: int, calib: np.ndarray) -> np.ndarray:
    levels = (1 << bits) - 1
    lo = calib.min(axis=0)
    hi = calib.max(axis=0)
    step = np.where(hi - lo < 1e-12, 1.0, (hi - lo) / levels)
    q = np.clip(np.rint((x - lo) / step), 0, levels)
    return renorm(q * step + lo)


def q_binary(x: np.ndarray) -> np.ndarray:
    return renorm(np.where(x >= 0, 1.0, -1.0).astype(np.float32))


def build_formats(index_f32: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "float32": index_f32,
        "float16": q_float16(index_f32),
        "int8-row": q_row_symmetric(index_f32, 127),
        "int8-dim": q_dim_asymmetric(index_f32, 8, index_f32),
        "int4-row": q_row_symmetric(index_f32, 7),
        "int4-dim": q_dim_asymmetric(index_f32, 4, index_f32),
        "binary": q_binary(index_f32),
    }


BYTES_PER_WORK = {
    "float32": "2048",
    "float16": "1024",
    "int8-row": "516",
    "int8-dim": "516",
    "int4-row": "260",
    "int4-dim": "260",
    "binary": "64",
}
for _k in RESCORE_KS:
    BYTES_PER_WORK[f"int4-row + f16@{_k}"] = "260 searched + 1024 fetched for top K"
    BYTES_PER_WORK[f"binary + f16@{_k}"] = "64 searched + 1024 fetched for top K"


# ---------------------------------------------------------------- ranking

class Reranker:
    """The site's photo reranker over the top 40, with a harmony cache."""

    def __init__(self, records: list[dict[str, Any]], q_palettes: list[list[str] | None],
                 q_ratios: list[float | None]) -> None:
        self.records = records
        self.q_palettes = q_palettes
        self.q_ratios = q_ratios
        self.cache: dict[tuple[int, int], float] = {}

    def extra(self, qi: int, ri: int) -> float:
        key = (qi, ri)
        val = self.cache.get(key)
        if val is None:
            rec = self.records[ri]
            pal = self.q_palettes[qi]
            ratio = self.q_ratios[qi]
            harmony = met.compute_palette_harmony(pal, rec["palette"]) if pal else 0.5
            aspect = met.compute_aspect_match(ratio, rec["aspectRatio"]) if ratio else 0.5
            val = 0.15 * harmony + 0.05 * aspect
            self.cache[key] = val
        return val


def rank_one(scores: np.ndarray, target: int, rescore: np.ndarray | None, k: int,
             rr: Reranker | None, qi: int, rec_ids: np.ndarray) -> tuple[int, int]:
    """Return (clip-only rank, reranked rank) of target. rec_ids maps rows to record indexes."""
    if rescore is not None:
        top = np.argpartition(-scores, k)[:k]
        if target not in top:
            r = int((scores > scores[target]).sum()) + 1  # beyond K: first-stage rank
            return r, r
        s = rescore[top]
        order = top[np.argsort(-s)]
        final = dict(zip(order.tolist(), np.sort(s)[::-1].tolist()))
        clip_rank = order.tolist().index(target) + 1
        cand = order[:TOP_K_RERANK]
        cand_scores = [final[int(i)] for i in cand]
    else:
        clip_rank = int((scores > scores[target]).sum()) + 1
        cand = np.argpartition(-scores, TOP_K_RERANK)[:TOP_K_RERANK]
        cand = cand[np.argsort(-scores[cand])]
        cand_scores = scores[cand].tolist()
    if rr is None:
        return clip_rank, clip_rank
    if target not in cand:
        return clip_rank, clip_rank
    finals = sorted(
        ((0.80 * float(cs) + rr.extra(qi, int(rec_ids[i])), int(i)) for cs, i in zip(cand_scores, cand)),
        reverse=True,
    )
    return clip_rank, [i for _, i in finals].index(target) + 1


def metrics(ranks: list[int]) -> dict[str, float]:
    n = len(ranks)
    return {
        "n": n,
        "r1": sum(r <= 1 for r in ranks) / n,
        "r5": sum(r <= 5 for r in ranks) / n,
        "r10": sum(r <= 10 for r in ranks) / n,
        "mrr": sum(1.0 / r for r in ranks) / n,
    }


def evaluate(index_f32: np.ndarray, queries: np.ndarray, targets: list[int],
             rr: Reranker | None, rec_ids: np.ndarray) -> dict[str, dict[str, Any]]:
    """targets are row positions in index_f32; rec_ids maps rows to record indexes for the reranker."""
    formats = build_formats(index_f32)
    scores = {name: queries @ mat.T for name, mat in formats.items()}
    runs: list[tuple[str, str, str | None, int]] = [(n, n, None, 0) for n in formats]
    for k in RESCORE_KS:
        runs.append((f"int4-row + f16@{k}", "int4-row", "float16", k))
        runs.append((f"binary + f16@{k}", "binary", "float16", k))

    base = scores["float32"]
    out: dict[str, dict[str, Any]] = {}
    for label, first, second, k in runs:
        s1 = scores[first]
        s2 = scores[second] if second else None
        clip_ranks, rr_ranks = [], []
        for qi, t in enumerate(targets):
            c, r = rank_one(s1[qi], t, s2[qi] if s2 is not None else None, k, rr, qi, rec_ids)
            clip_ranks.append(c)
            rr_ranks.append(r)
        res = {"clip": metrics(clip_ranks), "reranked": metrics(rr_ranks),
               "clip_ranks": clip_ranks, "reranked_ranks": rr_ranks}
        if second is None:
            res["mean_abs_score_err"] = float(np.mean(np.abs(s1 - base)))
        out[label] = res
    return out


def paired(base: list[int], other: list[int]) -> tuple[int, int]:
    """(lost, gained) top-1 hits relative to base."""
    lost = sum(1 for a, b in zip(base, other) if a == 1 and b != 1)
    gained = sum(1 for a, b in zip(base, other) if a != 1 and b == 1)
    return lost, gained


# ---------------------------------------------------------------- rebuild floats

async def _download(urls: list[tuple[int, str, dict[str, str]]], concurrency: int) -> dict[int, bytes]:
    import httpx

    sem = asyncio.Semaphore(concurrency)
    got: dict[int, bytes] = {}
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=30, follow_redirects=True, limits=limits) as client:
        async def one(i: int, url: str, headers: dict[str, str]) -> None:
            async with sem:
                for attempt in range(3):
                    try:
                        r = await client.get(url, headers=headers)
                        if r.status_code == 200 and r.content:
                            got[i] = r.content
                            return
                        if r.status_code in (403, 404):
                            return
                    except Exception:
                        pass
                    await asyncio.sleep(1.5 * (attempt + 1))
        await asyncio.gather(*(one(i, u, h) for i, u, h in urls))
    return got


def rebuild(args: argparse.Namespace, records: list[dict[str, Any]], mean: np.ndarray,
            target_set: set[int]) -> tuple[np.ndarray, list[int], dict[int, Any], dict[int, Any]]:
    """Download and embed every work. Returns (float rows, record ids, query vecs, query side info)."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(os.cpu_count() or 4)
    device = met.resolve_torch_device(args.device)
    processor = CLIPProcessor.from_pretrained(met.CLIP_MODEL_PY)
    model = CLIPModel.from_pretrained(met.CLIP_MODEL_PY).to(device).eval()

    def embed(imgs: list[Any]) -> np.ndarray:
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.inference_mode():
            feats = met.extract_feature_tensor(model.get_image_features(**inputs))
        unit = met.l2_normalize_np(feats.float().cpu().numpy())
        return met.l2_normalize_np(unit - mean[None, :]).astype(np.float32)

    rng = random.Random(args.seed)
    order = list(range(len(records)))
    if args.limit:
        keep = set(rng.sample(order, min(args.limit, len(order)))) | target_set
        order = [i for i in order if i in keep]

    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    tmp = EVAL_OUT / "_q.jpg"
    rows: list[np.ndarray] = []
    ids: list[int] = []
    qvec: dict[int, np.ndarray] = {}
    qside: dict[int, tuple[float, list[str]]] = {}
    failed: dict[str, int] = {}
    t0 = time.time()
    chunk = args.chunk
    for start in range(0, len(order), chunk):
        part = order[start:start + chunk]
        reqs = []
        for i in part:
            rec = records[i]
            h = {"User-Agent": met.BROWSER_USER_AGENT}
            if rec["museum"] in ev.REFERERS:
                h["Referer"] = ev.REFERERS[rec["museum"]]
            reqs.append((i, rec["image"], h))
        blobs = asyncio.run(_download(reqs, args.concurrency))
        imgs, idx = [], []
        for i in part:
            b = blobs.get(i)
            img = None
            if b is not None:
                try:
                    img = Image.open(io.BytesIO(b)).convert("RGB")
                except Exception:
                    img = None
            if img is None:
                failed[records[i]["museum"]] = failed.get(records[i]["museum"], 0) + 1
                continue
            imgs.append(img)
            idx.append(i)
            if i in target_set:
                photo = ev.phone_photo(img, random.Random(args.seed * 1_000_003 + i))
                photo.save(tmp, quality=95)
                ratio, palette = met.extract_palette_and_ratio(tmp)
                qside[i] = (ratio, palette)
                qvec[i] = embed([photo])[0]
        for b0 in range(0, len(imgs), args.batch):
            rows.append(embed(imgs[b0:b0 + args.batch]))
        ids.extend(idx)
        done = start + len(part)
        rate = done / max(time.time() - t0, 1e-6)
        print(f"[rebuild] {done}/{len(order)} works, {len(ids)} embedded, {rate:.1f}/s, failed {failed}", flush=True)
    tmp.unlink(missing_ok=True)
    print(f"[rebuild] failed downloads by museum: {failed}")
    return np.vstack(rows), ids, qvec, qside


# ---------------------------------------------------------------- report

def fmt_table(results: dict[str, dict[str, Any]]) -> list[str]:
    base_rr = results["float32"]["reranked_ranks"]
    lines = [
        "| Format | Bytes per work | R@1 | R@5 | R@10 | MRR | R@1 CLIP only | Top-1 lost / gained vs float32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, res in results.items():
        m, c = res["reranked"], res["clip"]
        lost, gained = paired(base_rr, res["reranked_ranks"])
        lines.append(
            f"| {label} | {BYTES_PER_WORK[label]} | {m['r1']:.1%} | {m['r5']:.1%} | {m['r10']:.1%} | "
            f"{m['mrr']:.3f} | {c['r1']:.1%} | {lost} / {gained} |"
        )
    return lines


def run(args: argparse.Namespace) -> int:
    live_int4, mean, records = ev.load_index()
    rng = random.Random(args.seed)
    targets_all = ev.pick_targets(records, args.queries_per_museum, rng)
    target_set = set(targets_all)

    if args.vectors:
        z = np.load(args.vectors, allow_pickle=False)
        index_f32 = renorm(z["index"].astype(np.float32))
        ids = z["ids"].tolist()
        qids = z["qids"].tolist()
        qv = renorm(z["queries"].astype(np.float32))
        qvec = {int(i): qv[n] for n, i in enumerate(qids)}
        side = json.loads(str(z["qside"]))
        qside = {int(k): (float(v[0]), v[1]) for k, v in side.items()}
    else:
        index_f32, ids, qvec, qside = rebuild(args, records, mean, target_set)

    pos = {rec_id: p for p, rec_id in enumerate(ids)}
    targets = [t for t in targets_all if t in qvec and t in pos]
    queries = np.vstack([qvec[t] for t in targets])
    rec_ids = np.asarray(ids)

    # Sanity: rebuilt float rows vs the live int4 rows for the same works.
    agree = np.sum(index_f32 * live_int4[rec_ids], axis=1)

    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EVAL_OUT / "index_vectors.npz",
        index=index_f32, ids=rec_ids,
        queries=queries, qids=np.asarray(targets),
        qside=json.dumps({str(t): [qside[t][0], qside[t][1]] for t in targets}),
    )

    q_pal = [qside[t][1] for t in targets]
    q_ratio = [qside[t][0] for t in targets]
    rr = Reranker(records, q_pal, q_ratio)
    full = evaluate(index_f32, queries, [pos[t] for t in targets], rr, rec_ids)

    # Index-size sweep: targets always present, plus random other works.
    others = [p for p in range(len(ids)) if ids[p] not in target_set]
    sweep: dict[int, dict[str, dict[str, Any]]] = {}
    srng = random.Random(args.seed + 1)
    tpos = [pos[t] for t in targets]
    for size in args.sweep:
        if size >= len(ids) or size <= len(tpos):
            continue
        rows = sorted(set(tpos) | set(srng.sample(others, size - len(tpos))))
        remap = {p: n for n, p in enumerate(rows)}
        sub = evaluate(index_f32[rows], queries, [remap[p] for p in tpos], rr, rec_ids[rows])
        sweep[len(rows)] = sub
    sweep[len(ids)] = full

    museums = sorted({records[t]["museum"] for t in targets})
    lines = [
        "# Placard storage-format check",
        "",
        f"Index: {len(ids):,} works rebuilt as float vectors from museum images "
        f"(of {len(records):,} published; the rest could not be downloaded). "
        f"Queries: {len(targets)} phone-style photos ({args.queries_per_museum} per museum asked, "
        f"museums: {', '.join(museums)}; seed {args.seed}).",
        f"Rebuilt float rows vs the live int4 rows of the same works: median cosine {np.median(agree):.3f}, "
        f"5th percentile {np.percentile(agree, 5):.3f}.",
        "",
        "R@k and MRR use the site's photo reranker (0.80 clip + 0.15 color + 0.05 aspect over the top 40). "
        "Lost / gained counts queries whose rank-1 result changed against float32.",
        "",
        *fmt_table(full),
        "",
        "Mean absolute score error against float32 (all query x work pairs): "
        + ", ".join(f"{k} {v['mean_abs_score_err']:.4f}" for k, v in full.items() if "mean_abs_score_err" in v),
        "",
        "## R@1 as the index grows",
        "",
        "| Format | " + " | ".join(f"{n:,} works" for n in sorted(sweep)) + " |",
        "|---|" + "---:|" * len(sweep),
    ]
    for label in full:
        lines.append(f"| {label} | " + " | ".join(f"{sweep[n][label]['reranked']['r1']:.1%}" for n in sorted(sweep)) + " |")
    report = "\n".join(lines) + "\n"
    (EVAL_OUT / "quant_report.md").write_text(report, encoding="utf-8")
    slim = {str(n): {k: {"reranked": v["reranked"], "clip": v["clip"]} for k, v in res.items()} for n, res in sweep.items()}
    (EVAL_OUT / "quant_results.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")
    print(report)
    return 0


def self_test() -> int:
    """Math only: use the live int4 rows as stand-in floats and noisy copies as queries."""
    live, _, records = ev.load_index()
    rng = np.random.default_rng(0)
    pick = rng.choice(len(live), 300, replace=False)
    queries = renorm(live[pick] + rng.normal(0, 0.07, live[pick].shape).astype(np.float32))
    rr = Reranker(records, [records[i]["palette"] for i in pick], [records[i]["aspectRatio"] for i in pick])
    res = evaluate(live, queries, pick.tolist(), rr, np.arange(len(live)))
    for label, r in res.items():
        m, c = r["reranked"], r["clip"]
        print(f"{label:22s} R@1 {m['r1']:.1%}  R@10 {m['r10']:.1%}  MRR {m['mrr']:.3f}  (CLIP only R@1 {c['r1']:.1%})")
    print("\n".join(fmt_table(res)))
    ok = res["float32"]["clip"]["r1"] > 0.5 and res["int4-row + f16@100"]["clip"]["r1"] >= res["int4-row"]["clip"]["r1"] - 0.01
    print("self-test", "passed" if ok else "FAILED")
    return 0 if ok else 1


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queries-per-museum", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0, help="embed only this many random works plus the targets (smoke runs)")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--sweep", type=int, nargs="*", default=[2000, 5000])
    p.add_argument("--vectors", help="reuse an index_vectors.npz from an earlier run instead of downloading")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args(sys.argv[1:])
    sys.exit(self_test() if a.self_test else run(a))
