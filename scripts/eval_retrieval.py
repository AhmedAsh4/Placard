"""Match-quality check for the published Placard index.

The question it answers: if someone takes a phone photo of an artwork that is in
the index, does Placard find that artwork?

For a seeded sample of works from each museum it:
  1. downloads the museum image,
  2. makes a "phone photo" of it (crop, tilt, perspective, lighting and white
     balance shift, blur, JPEG, a bit of wall around the frame),
  3. embeds the photo with the same CLIP model and the same mean-centering the
     site uses,
  4. scans the published int4 index (web/public/data) and applies the photo
     reranker (0.80 clip + 0.15 color + 0.05 aspect over the top 40),
  5. records where the original work landed.

It reports recall@1, @5 and @10, mean reciprocal rank, and the match % shown for
the correct work against the best wrong one. A clean (unaltered) copy of each
image is also run as a sanity check for the int4 index.

This measures re-identification, not taste: it does not say whether a cat photo
gets a "good" painting. It is the one part of matching with a right answer.

Usage:
  pip install -r scripts/requirements.txt
  py -I scripts/eval_retrieval.py --per-museum 50 --device auto
  py -I scripts/eval_retrieval.py --self-check   # index plumbing only, no model or downloads

Writes stages/eval/output/report.md and results.csv.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ingest_met as met  # noqa: E402

DATA_DIR = met.PUBLISH_DIR
EVAL_OUT = met.STAGES_DIR / "eval" / "output"
TOP_K_RERANK = 40
REFERERS = {"aic": "https://www.artic.edu/"}


# ---------------------------------------------------------------- index loading

def load_index() -> tuple[Any, Any, list[dict[str, Any]]]:
    """Return (dequantized unit rows [N, 512], mean [512], row records)."""
    import base64

    import numpy as np

    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    dim = int(manifest["dimensions"])
    mean_raw = manifest["mean"]
    if isinstance(mean_raw, str):
        mean = np.frombuffer(base64.b64decode(mean_raw), dtype="<f4").astype(np.float32)
    else:
        mean = np.asarray(mean_raw, dtype=np.float32)

    blocks = []
    records: list[dict[str, Any]] = []
    for museum in manifest["museums"]:
        count = int(museum["count"])
        blob = (DATA_DIR / museum["embeddingsFile"]).read_bytes()
        scales = np.frombuffer(blob[: 4 * count], dtype="<f4")
        packed = np.frombuffer(blob[4 * count :], dtype=np.uint8).reshape(count, dim // 2)
        q = np.empty((count, dim), dtype=np.float32)
        q[:, 0::2] = (packed >> 4).astype(np.float32) - 8.0
        q[:, 1::2] = (packed & 0x0F).astype(np.float32) - 8.0
        deq = q * (scales[:, None] / 7.0)
        blocks.append(met.l2_normalize_np(deq))

        meta = json.loads((DATA_DIR / museum["metadataFile"]).read_text(encoding="utf-8"))
        prefix = meta.get("imgPrefix", "")
        suffix = meta.get("imgSuffix", "")
        for row in meta["rows"]:
            img = str(row[8])
            image_url = img if img.startswith("http") else f"{prefix}{img}{suffix}"
            palette_hex = str(row[10])
            records.append({
                "id": row[0],
                "title": row[1],
                "museum": museum["slug"],
                "image": image_url,
                "aspectRatio": float(row[9]),
                "palette": [f"#{palette_hex[i:i + 6]}" for i in range(0, 30, 6)],
            })
        if len(meta["rows"]) != count:
            raise ValueError(f"{museum['slug']}: {len(meta['rows'])} metadata rows vs {count} vectors")

    return np.vstack(blocks), mean, records


# ---------------------------------------------------------------- phone photo

def phone_photo(img: Any, rng: random.Random) -> Any:
    """Simulate a handheld photo of a framed work on a wall."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    img = img.convert("RGB")
    # A bit of wall around the work, then a loose crop.
    pad = int(min(img.size) * rng.uniform(0.04, 0.12))
    wall = tuple(int(rng.uniform(200, 240)) for _ in range(3))
    img = ImageOps.expand(img, border=pad, fill=wall)
    w, h = img.size
    keep = rng.uniform(0.82, 0.97)
    cw, ch = int(w * keep), int(h * keep)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    # Slight tilt and keystone.
    img = img.rotate(rng.uniform(-6, 6), resample=Image.BICUBIC, expand=False, fillcolor=wall)
    w, h = img.size
    d = 0.06
    quad = [
        rng.uniform(0, d) * w, rng.uniform(0, d) * h,
        rng.uniform(0, d) * w, h - rng.uniform(0, d) * h,
        w - rng.uniform(0, d) * w, h - rng.uniform(0, d) * h,
        w - rng.uniform(0, d) * w, rng.uniform(0, d) * h,
    ]
    img = img.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC)
    # Room lighting and white balance.
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.1))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.8, 1.15))
    r, g, b = img.split()
    warm = rng.uniform(-0.08, 0.08)
    r = r.point(lambda v: max(0, min(255, int(v * (1 + warm)))))
    b = b.point(lambda v: max(0, min(255, int(v * (1 - warm)))))
    img = Image.merge("RGB", (r, g, b))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.2)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(55, 80))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------- scoring

def rank_of(target: int, query_unit: Any, index: Any, records: list[dict[str, Any]],
            query_palette: list[str] | None, query_ratio: float | None) -> dict[str, Any]:
    import numpy as np

    clip_scores = index @ query_unit
    raw_rank = int((clip_scores > clip_scores[target]).sum()) + 1

    top = np.argsort(-clip_scores)[:TOP_K_RERANK]
    finals = []
    for i in top:
        rec = records[int(i)]
        harmony = met.compute_palette_harmony(query_palette, rec["palette"]) if query_palette else 0.5
        aspect = met.compute_aspect_match(query_ratio, rec["aspectRatio"]) if query_ratio else 0.5
        finals.append((0.80 * float(clip_scores[i]) + 0.15 * harmony + 0.05 * aspect, int(i)))
    finals.sort(reverse=True)
    order = [i for _, i in finals]
    final_rank = order.index(target) + 1 if target in order else None

    target_final = next((s for s, i in finals if i == target), None)
    best_wrong = next(s for s, i in finals if i != target)
    return {
        "raw_rank": raw_rank,
        "rank": final_rank,
        "match_pct": met.calibrate_match_percent(target_final, "photo") if target_final is not None else None,
        "best_wrong_pct": met.calibrate_match_percent(best_wrong, "photo"),
    }


def summarize(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    n = len(rows)
    ranks = [r[key] for r in rows]

    def recall(k: int) -> float:
        return sum(1 for x in ranks if x is not None and x <= k) / n

    mrr = sum(1.0 / x for x in ranks if x is not None) / n
    return {"n": n, "r1": recall(1), "r5": recall(5), "r10": recall(10), "mrr": mrr}


# ---------------------------------------------------------------- main

def self_check(index: Any, records: list[dict[str, Any]], per_museum: int, seed: int) -> int:
    """No model, no downloads: every index row must find itself first."""
    rng = random.Random(seed)
    picks = pick_targets(records, per_museum, rng)
    misses = [t for t in picks if int((index @ index[t]).argmax()) != t]
    print(f"self-check: {len(picks) - len(misses)}/{len(picks)} rows return themselves at rank 1")
    return 0 if not misses else 1


def pick_targets(records: list[dict[str, Any]], per_museum: int, rng: random.Random) -> list[int]:
    by_museum: dict[str, list[int]] = {}
    for i, rec in enumerate(records):
        by_museum.setdefault(rec["museum"], []).append(i)
    picks: list[int] = []
    for slug in sorted(by_museum):
        ids = by_museum[slug]
        picks.extend(rng.sample(ids, min(per_museum, len(ids))))
    return picks


def run(args: argparse.Namespace) -> int:
    import httpx
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    index, mean, records = load_index()
    rng = random.Random(args.seed)
    targets = pick_targets(records, args.per_museum, rng)
    device = met.resolve_torch_device(args.device)
    processor = CLIPProcessor.from_pretrained(met.CLIP_MODEL_PY)
    model = CLIPModel.from_pretrained(met.CLIP_MODEL_PY).to(device).eval()

    def embed(img: Any) -> Any:
        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            feats = met.extract_feature_tensor(model.get_image_features(**inputs))
        v = met.l2_normalize_np(feats.float().cpu().numpy()[0])
        if v.shape[-1] != mean.shape[-1]:
            raise ValueError(f"CLIP returned {v.shape[-1]} dims, index has {mean.shape[-1]}")
        return met.l2_normalize_np(v - mean)

    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    tmp_path = EVAL_OUT / "_query.jpg"
    results: list[dict[str, Any]] = []
    skipped = 0
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for n, t in enumerate(targets, 1):
            rec = records[t]
            headers = {"User-Agent": met.BROWSER_USER_AGENT}
            if rec["museum"] in REFERERS:
                headers["Referer"] = REFERERS[rec["museum"]]
            try:
                resp = client.get(rec["image"], headers=headers)
                resp.raise_for_status()
                clean = Image.open(io.BytesIO(resp.content)).convert("RGB")
            except Exception as exc:  # network or decode failure: skip, but count it
                skipped += 1
                print(f"[{n}/{len(targets)}] skip {rec['id']}: {exc}")
                continue

            row: dict[str, Any] = {"id": rec["id"], "museum": rec["museum"], "title": rec["title"]}
            clean_res = rank_of(t, embed(clean), index, records, rec["palette"], rec["aspectRatio"])
            row["clean_rank"] = clean_res["rank"]

            photo = phone_photo(clean, rng)
            photo.save(tmp_path, quality=95)
            ratio, palette = met.extract_palette_and_ratio(tmp_path)
            res = rank_of(t, embed(photo), index, records, palette, ratio)
            row.update(res)
            results.append(row)
            print(f"[{n}/{len(targets)}] {rec['id']}: rank {res['rank']} (clip only {res['raw_rank']}), {res['match_pct']}%")
    tmp_path.unlink(missing_ok=True)

    if not results:
        print("No images could be downloaded.")
        return 1

    with (EVAL_OUT / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    photo = summarize(results, "rank")
    raw = summarize(results, "raw_rank")
    clean = summarize(results, "clean_rank")
    hits = [r for r in results if r["rank"] == 1]
    misses = [r for r in results if r["rank"] != 1]
    med = lambda xs: float(np.median(xs)) if xs else float("nan")  # noqa: E731

    lines = [
        "# Placard match-quality check",
        "",
        f"Works tested: {photo['n']} ({args.per_museum} per museum, seed {args.seed}); "
        f"{skipped} skipped because the image could not be downloaded.",
        "",
        "| Query | Recall@1 | Recall@5 | Recall@10 | MRR |",
        "|---|---:|---:|---:|---:|",
        f"| Clean museum image | {clean['r1']:.1%} | {clean['r5']:.1%} | {clean['r10']:.1%} | {clean['mrr']:.3f} |",
        f"| Phone-style photo, CLIP only | {raw['r1']:.1%} | {raw['r5']:.1%} | {raw['r10']:.1%} | {raw['mrr']:.3f} |",
        f"| Phone-style photo, with reranker | {photo['r1']:.1%} | {photo['r5']:.1%} | {photo['r10']:.1%} | {photo['mrr']:.3f} |",
        "",
        f"Median match % shown for the right work when it ranks first: {med([r['match_pct'] for r in hits]):.0f}%.",
        f"Median match % of the best wrong work when the right one does not rank first: "
        f"{med([r['best_wrong_pct'] for r in misses]):.0f}%.",
        "",
        "By museum (phone-style photo, with reranker):",
        "",
        "| Museum | n | Recall@1 | Recall@5 |",
        "|---|---:|---:|---:|",
    ]
    for slug in sorted({r["museum"] for r in results}):
        s = summarize([r for r in results if r["museum"] == slug], "rank")
        lines.append(f"| {slug} | {s['n']} | {s['r1']:.1%} | {s['r5']:.1%} |")
    (EVAL_OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-museum", type=int, default=50, help="works sampled per museum (default 50)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--self-check", action="store_true", help="check the index only, no model or downloads")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args(sys.argv[1:])
    if a.self_check:
        idx, _, recs = load_index()
        sys.exit(self_check(idx, recs, a.per_museum, a.seed))
    sys.exit(run(a))
