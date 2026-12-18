#!/usr/bin/env python3
"""Offline Met Open Access ingestion pipeline for Placard.

Drives the 3 ICM stages cleanly with check gates between every stage:
  01_curate  -> balanced ~10k public-domain Met works (manifest.jsonl)
  02_acquire -> Met API image URLs, 5-hex palettes & aspect ratios (catalog.jsonl)
  03_embed   -> mean-centered 512d CLIP embeddings quantized to int8 (embeddings.bin)

Usage:
  py -I scripts/ingest_met.py --stage all --target 10000
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import html
import json
import math
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SHARED_DIR = ROOT / "_shared"
SAMPLES_MANIFEST_PATH = SHARED_DIR / "samples-manifest.json"
STAGES_DIR = ROOT / "stages"
CURATE_OUT = STAGES_DIR / "01_curate" / "output"
ACQUIRE_OUT = STAGES_DIR / "02_acquire" / "output"
THUMBS_DIR = ACQUIRE_OUT / "thumbs"
EMBED_OUT = STAGES_DIR / "03_embed" / "output"
WEB_PUBLIC_DIR = ROOT / "web" / "public"
PUBLISH_DIR = WEB_PUBLIC_DIR / "data"

MET_CSV_URLS = [
    "https://media.githubusercontent.com/media/metmuseum/openaccess/master/MetObjects.csv",
    "https://raw.githubusercontent.com/metmuseum/openaccess/master/MetObjects.csv",
]
HF_METADATA_IMAGES_URL = (
    "https://huggingface.co/datasets/metmuseum/openaccess/resolve/main/source/metadata_just_images.csv.gz"
)
CURATOR_DEPARTMENTS = (
    "Paintings",
    "Sculpture",
    "Photography",
    "Ancient",
    "Armor & Objects",
)
CLIP_MODEL_PY = "openai/clip-vit-base-patch32"
CLIP_MODEL_WEB = "Xenova/clip-vit-base-patch32"
VECTOR_DIM = 512
PAGES_MAX_FILE_BYTES = 25 * 1024 * 1024
IMG_PREFIX = "https://images.metmuseum.org/CRDImages/"
URL_PREFIX = "https://www.metmuseum.org/art/collection/search/"

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BLOAT_PATTERN = re.compile(
    r"\b(coin|coins|medal|medallion|token|tokens|seal|sealing|sherd|shard|fragment|fragments|weight|arrowhead|bead|button|textile design|linen mark)\b",
    re.IGNORECASE,
)
GENERIC_TITLE_RE = re.compile(
    r"^(piece|sealing|fragment|sherd|shard|sheet,\s*linen mark|textile design)\b",
    re.IGNORECASE,
)
RESTRICTED_IMAGE_URL_RE = re.compile(
    r"(images[-_]?restricted|restricted[-_]?image|no[-_]?image|placeholder|not[-_]?available|unavailable)",
    re.IGNORECASE,
)
RESTRICTED_IMAGE_SHA256 = frozenset({
    "680e849f52b23dd246c6e185c4d319bb705bda0c4f6446708211ea8402263043",
})

VIBE_STOP_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "with", "by", "and", "or", "for", "to", "from",
})


def load_samples_manifest() -> dict[str, Any]:
    if not SAMPLES_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing samples manifest: {SAMPLES_MANIFEST_PATH}")
    return json.loads(SAMPLES_MANIFEST_PATH.read_text(encoding="utf-8"))


def ensure_passed(check_path: Path, stage_name: str) -> None:
    if not check_path.is_file():
        raise RuntimeError(
            f"Gate blocked: missing {check_path}. Run the prior stage ({stage_name}) first."
        )
    first_line = check_path.read_text(encoding="utf-8").splitlines()[0].strip().lower()
    if not first_line.startswith("pass"):
        raise RuntimeError(
            f"Gate blocked: {check_path} did not pass ({first_line}). Fix before continuing."
        )


def write_check(path: Path, passed: bool, summary: str, details: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    status_line = f"pass: {summary}" if passed else f"fail: {summary}"
    body = "\n".join([status_line, "", *details]) + "\n"
    path.write_text(body, encoding="utf-8")


def map_curator_department(row: dict[str, str]) -> str | None:
    dept = (row.get("Department") or "").strip().lower()
    cls = (row.get("Classification") or "").strip().lower()
    obj_name = (row.get("Object Name") or "").strip().lower()
    medium = (row.get("Medium") or "").strip().lower()

    if "photograph" in dept or "photograph" in cls or "daguerreotype" in cls or "gelatin silver" in medium:
        return "Photography"

    if "arms and armor" in dept or "armor" in cls or "sword" in obj_name or "helmet" in obj_name:
        return "Armor & Objects"

    if any(k in dept for k in ("egyptian", "greek and roman", "ancient near eastern")):
        if "sculpture" in cls or "statue" in obj_name or "bust" in obj_name or "marble" in medium:
            return "Sculpture"
        return "Ancient"

    if "painting" in dept or "painting" in cls or "oil on" in medium or "tempera" in medium or "watercolor" in cls:
        return "Paintings"

    if "sculpture" in cls or "statue" in obj_name or "bust" in obj_name or "relief" in obj_name:
        return "Sculpture"

    if any(k in dept for k in ("asian art", "islamic art", "european sculpture and decorative arts", "american decorative arts", "musical instruments")):
        if any(k in cls or k in obj_name for k in ("ceramic", "porcelain", "vessel", "vase", "jar", "bowl", "astrolabe", "metalwork", "clock", "glass", "jade", "lacquer", "bronze", "textile", "instrument")):
            return "Armor & Objects"
        if "scroll" in cls or "screen" in cls or "print" in cls or "drawing" in cls:
            return "Paintings"

    if "drawings and prints" in dept and ("watercolor" in medium or "gouache" in medium or "pastel" in medium or "woodblock" in medium):
        return "Paintings"

    return None


def derive_era(begin_raw: str, end_raw: str) -> str:
    years: list[int] = []
    for val in (begin_raw, end_raw):
        val = (val or "").strip()
        if not val:
            continue
        try:
            years.append(int(float(val)))
        except ValueError:
            pass
    if not years:
        return "Undated"
    yr = sum(years) // len(years)
    if yr < 500:
        return "Antiquity"
    if yr < 1600:
        return "Medieval & Renaissance"
    if yr < 1800:
        return "17th-18th c."
    return "19th-20th c."


def clean_str(value: str | None, fallback: str = "", limit: int = 160) -> str:
    raw = html.unescape(value or "")
    raw = re.sub(r"<[^>]+>", "", raw)
    text = re.sub(r"\s+", " ", raw).strip()
    if not text:
        return fallback
    return text[:limit].rstrip() if len(text) > limit else text


def clean_title(value: str | None, fallback: str = "", limit: int = 160) -> str:
    text = clean_str(value, fallback="", limit=10_000)
    if not text:
        return fallback
    if "|" in text:
        segments = [seg.strip() for seg in text.split("|") if seg.strip()]
        if segments:
            ascii_segments = [seg for seg in segments if re.search(r"[A-Za-z]", seg)]
            text = ascii_segments[-1] if ascii_segments else segments[-1]
    return text[:limit].rstrip() if len(text) > limit else text


def is_restricted_image_url(url: str) -> bool:
    return bool(RESTRICTED_IMAGE_URL_RE.search(url or ""))


def is_restricted_placeholder_image(image_path: Path) -> bool:
    try:
        raw_bytes = image_path.read_bytes()
    except OSError:
        return False

    if hashlib.sha256(raw_bytes).hexdigest() in RESTRICTED_IMAGE_SHA256:
        return True

    if len(raw_bytes) >= 40_000:
        return False

    import numpy as np
    from PIL import Image

    try:
        with Image.open(image_path) as raw_img:
            w, h = raw_img.size
            if w != h or w < 400:
                return False
            arr = np.asarray(raw_img.convert("RGB"), dtype=np.float32)
    except Exception:
        return False

    sat = arr.max(axis=2) - arr.min(axis=2)
    if float(sat.mean()) >= 1.5:
        return False

    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    border_mean = float(border.mean())
    border_std = float(border.std())
    full_std = float(arr.std())
    return 135.0 <= border_mean <= 175.0 and border_std < 6.0 and full_std < 25.0


def clean_artist(value: str | None, fallback: str = "Unknown Artisan", limit: int = 120) -> str:
    raw = value or ""
    parts: list[str] = []
    seen: set[str] = set()
    for seg in raw.split("|"):
        cleaned = clean_str(seg, fallback="", limit=limit)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            parts.append(cleaned)
    if not parts:
        return fallback
    joined = " · ".join(parts)
    return joined[:limit].rstrip() if len(joined) > limit else joined


def download_met_csv(dest: Path) -> Path:
    import httpx
    from tqdm import tqdm

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 10_000_000:
        print(f"[01_curate] Using cached CSV: {dest}")
        return dest

    last_err: Exception | None = None
    for url in MET_CSV_URLS:
        print(f"[01_curate] Downloading Met Open Access CSV from {url} ...")
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("Content-Length") or 0) or None
                tmp = dest.with_suffix(".csv.part")
                with tmp.open("wb") as fh, tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="Met CSV",
                    dynamic_ncols=True,
                ) as pbar:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
                        pbar.update(len(chunk))
                tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            print(f"[01_curate] Download attempt failed ({exc}); trying fallback...")

    raise RuntimeError(f"Could not download MetObjects.csv: {last_err}")


# ============================================================================
# STAGE 01: CURATE
# ============================================================================
def run_stage_curate(args: argparse.Namespace) -> None:
    from tqdm import tqdm

    CURATE_OUT.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv) if args.csv else download_met_csv(CURATE_OUT / "MetObjects.csv")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Met CSV not found at {csv_path}")

    rng = random.Random(args.seed)
    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        dept: {"highlight": [], "regular": []} for dept in CURATOR_DEPARTMENTS
    }
    seen_ids: set[str] = set()
    total_rows = 0
    public_domain_rows = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in tqdm(reader, desc="01_curate", unit="row", mininterval=0.25, dynamic_ncols=True):
            total_rows += 1
            is_pd = (row.get("Is Public Domain") or "").strip().lower() in {"true", "1", "yes"}
            if not is_pd:
                continue
            public_domain_rows += 1

            obj_id = (row.get("Object ID") or "").strip()
            if not obj_id or not obj_id.isdigit() or obj_id in seen_ids:
                continue

            title = clean_title(row.get("Title"), fallback="")
            if not title or GENERIC_TITLE_RE.search(title):
                continue

            bloat_haystack = " ".join([
                row.get("Classification") or "",
                row.get("Object Name") or "",
                title,
            ])
            if BLOAT_PATTERN.search(bloat_haystack):
                continue

            bucket = map_curator_department(row)
            if bucket is None:
                continue

            seen_ids.add(obj_id)
            is_highlight = (row.get("Is Highlight") or "").strip().lower() in {"true", "1", "yes"}
            record = {
                "id": obj_id,
                "title": title,
                "artist": clean_artist(row.get("Artist Display Name"), fallback="Unknown Artisan", limit=120),
                "date": clean_str(row.get("Object Date"), fallback="Undated", limit=64),
                "medium": clean_str(row.get("Medium"), fallback="Mixed media", limit=140),
                "culture": clean_str(
                    row.get("Culture") or row.get("Country") or row.get("Artist Nationality"),
                    fallback="Unknown",
                    limit=80,
                ),
                "department": bucket,
                "era": derive_era(row.get("Object Begin Date") or "", row.get("Object End Date") or ""),
                "url": clean_str(
                    row.get("Link Resource"),
                    fallback=f"https://www.metmuseum.org/art/collection/search/{obj_id}",
                    limit=200,
                ),
                "isHighlight": is_highlight,
            }
            tier = "highlight" if is_highlight else "regular"
            pools[bucket][tier].append(record)

    per_bucket_quota = math.ceil((args.target * 1.45) / len(CURATOR_DEPARTMENTS))
    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}

    for dept in CURATOR_DEPARTMENTS:
        hl = pools[dept]["highlight"]
        reg = pools[dept]["regular"]
        rng.shuffle(hl)
        rng.shuffle(reg)
        chosen = hl[:per_bucket_quota]
        if len(chosen) < per_bucket_quota:
            chosen.extend(reg[: per_bucket_quota - len(chosen)])
        selected.extend(chosen)
        bucket_counts[dept] = len(chosen)

    rng.shuffle(selected)

    manifest_path = CURATE_OUT / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as out:
        for item in selected:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")

    report_lines = [
        "# Stage 01 — Curation Report",
        "",
        f"- Source CSV: `{csv_path.name}` ({total_rows:,} total rows, {public_domain_rows:,} CC0 public domain)",
        f"- Target index size: `{args.target:,}` (curated `{len(selected):,}` candidates with buffer)",
        "",
        "## Department Pool & Sampled Quotas",
        "",
        "| Curator Department | Highlights | Regular | Sampled |",
        "|---|---:|---:|---:|",
    ]
    for dept in CURATOR_DEPARTMENTS:
        report_lines.append(
            f"| {dept} | {len(pools[dept]['highlight']):,} | {len(pools[dept]['regular']):,} | {bucket_counts[dept]:,} |"
        )
    (CURATE_OUT / "curation-report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    passed = len(selected) >= min(args.target, 100) and all(c > 0 for c in bucket_counts.values())
    write_check(
        CURATE_OUT / "check.md",
        passed,
        f"curated {len(selected)} unique CC0 candidates across 5 departments",
        [f"- {dept}: {bucket_counts[dept]} candidates" for dept in CURATOR_DEPARTMENTS],
    )
    print(f"[01_curate] Wrote {len(selected):,} candidates to {manifest_path}")
    if not passed:
        raise RuntimeError("Stage 01 curation check failed; inspect stages/01_curate/output/check.md")


# ============================================================================
# STAGE 02: ACQUIRE MET CDN URLS (VIA HF BULK INDEX) & EXTRACT PALETTES
# ============================================================================
def resolve_hf_image_urls(cache_path: Path) -> dict[str, str]:
    import httpx
    from tqdm import tqdm

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and len(cached) > 10_000:
                print(f"[02_acquire] Loaded {len(cached):,} Met image URLs from {cache_path.name}")
                return cached
        except Exception:
            pass

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gz_tmp = cache_path.with_suffix(".csv.gz.part")

    try:
        with httpx.stream(
            "GET",
            HF_METADATA_IMAGES_URL,
            follow_redirects=True,
            timeout=90.0,
            headers={"User-Agent": BROWSER_USER_AGENT},
        ) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length") or 0) or None
            with gz_tmp.open("wb") as fh, tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="02_urls (Met HF)",
                dynamic_ncols=True,
            ) as pbar:
                for chunk in resp.iter_bytes(chunk_size=256 * 1024):
                    fh.write(chunk)
                    pbar.update(len(chunk))

        url_map: dict[str, str] = {}
        with gzip.open(gz_tmp, "rt", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in tqdm(reader, desc="02_urls (parse)", unit="row", mininterval=0.25, dynamic_ncols=True):
                oid = (row.get("Object ID") or "").strip()
                img = (row.get("primaryImageSmall") or "").strip()
                if oid and img.startswith("https://images.metmuseum.org/") and not is_restricted_image_url(img):
                    url_map[oid] = img
    finally:
        gz_tmp.unlink(missing_ok=True)

    tmp_path = cache_path.with_suffix(".json.part")
    tmp_path.write_text(json.dumps(url_map, separators=(",", ":")), encoding="utf-8")
    tmp_path.replace(cache_path)
    print(f"[02_acquire] Indexed {len(url_map):,} Met image URLs to {cache_path.name}")
    return url_map


def extract_palette_and_ratio(image_path: Path) -> tuple[float, list[str]]:
    import numpy as np
    from PIL import Image

    k = 5
    with Image.open(image_path) as raw_img:
        w, h = raw_img.size
        if w <= 0 or h <= 0:
            raise ValueError("Invalid zero-dimension image")
        aspect_ratio = round(w / h, 3)

        thumb = raw_img.convert("RGBA")
        thumb.thumbnail((128, 128), Image.Resampling.LANCZOS)
        arr = np.asarray(thumb, dtype=np.float64)

    th, tw, _ = arr.shape
    alpha_mask = arr[:, :, 3] >= 128
    border_mask = np.zeros((th, tw), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    opaque_pixels = arr[alpha_mask, :3]
    if len(opaque_pixels) == 0:
        opaque_pixels = arr[:, :, :3].reshape(-1, 3)
        border_opaque_pixels = arr[border_mask, :3]
    else:
        border_opaque_pixels = arr[alpha_mask & border_mask, :3]

    count = len(opaque_pixels)
    if count == 0:
        return aspect_ratio, ["#1C1B19", "#6E6A63", "#9E4735", "#C9B9A2", "#ECE6DA"]

    min_rgb = opaque_pixels.min(axis=1)
    max_rgb = opaque_pixels.max(axis=1)
    near_white = (min_rgb >= 238.0) & ((max_rgb - min_rgb) <= 15.0)
    clipped_white = (min_rgb >= 248.0) & ((max_rgb - min_rgb) <= 8.0)

    border_count = len(border_opaque_pixels)
    if border_count > 0:
        b_min = border_opaque_pixels.min(axis=1)
        b_max = border_opaque_pixels.max(axis=1)
        border_near_white_ratio = float(
            np.mean((b_min >= 238.0) & ((b_max - b_min) <= 15.0))
        )
    else:
        border_near_white_ratio = 0.0

    foreground_count = int(np.sum(~near_white))
    is_cutout_backdrop = (
        border_count > 0
        and border_near_white_ratio >= 0.4
        and foreground_count >= max(k * 4, int(count * 0.08))
    )

    weights = np.ones(count, dtype=np.float64)
    if is_cutout_backdrop:
        weights[near_white] = 0.04
        weights[~near_white & clipped_white] = 0.35
    else:
        weights[clipped_white] = 0.35

    lum = (
        0.2126 * opaque_pixels[:, 0]
        + 0.7152 * opaque_pixels[:, 1]
        + 0.0722 * opaque_pixels[:, 2]
    )
    order = np.argsort(lum, kind="mergesort")
    sorted_weights = weights[order]
    cum_weights = np.cumsum(sorted_weights)
    total_weight = float(cum_weights[-1]) if count > 0 else 1.0

    centroids = np.empty((k, 3), dtype=np.float64)
    for c in range(k):
        target_w = ((c + 0.5) / k) * total_weight
        idx = int(np.searchsorted(cum_weights, target_w, side="left"))
        idx = min(count - 1, max(0, idx))
        centroids[c] = opaque_pixels[order[idx]]

    for _ in range(6):
        diffs = opaque_pixels[:, None, :] - centroids[None, :, :]
        dists = np.sum(diffs * diffs, axis=2)
        labels = np.argmin(dists, axis=1)
        w_sums = np.bincount(labels, weights=weights, minlength=k)
        for ch in range(3):
            c_sums = np.bincount(labels, weights=opaque_pixels[:, ch] * weights, minlength=k)
            valid = w_sums > 0
            centroids[valid, ch] = c_sums[valid] / w_sums[valid]

    c_lum = 0.2126 * centroids[:, 0] + 0.7152 * centroids[:, 1] + 0.0722 * centroids[:, 2]
    c_order = np.argsort(c_lum, kind="mergesort")
    hexes: list[str] = []
    for c in c_order:
        r, g, b = [max(0, min(255, round(float(v)))) for v in centroids[c]]
        hexes.append(f"#{r:02X}{g:02X}{b:02X}")
    return aspect_ratio, hexes[:5]


async def acquire_async(
    candidates: list[dict[str, Any]],
    target: int,
    concurrency: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import httpx
    from tqdm import tqdm

    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    url_map = resolve_hf_image_urls(ACQUIRE_OUT / "hf_image_urls.json")

    # Merge any existing valid URLs cached earlier from api_cache.jsonl
    api_cache_path = ACQUIRE_OUT / "api_cache.jsonl"
    if api_cache_path.is_file():
        for line in api_cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            img = str(row.get("image") or "")
            if img.startswith("https://images.metmuseum.org/") and not is_restricted_image_url(img):
                url_map.setdefault(str(row["id"]), img)

    stats: Counter[str] = Counter()
    queue: asyncio.Queue[tuple[dict[str, Any], str]] = asyncio.Queue()
    for item in candidates:
        image_url = url_map.get(str(item["id"]))
        if not image_url or is_restricted_image_url(image_url):
            stats["skipped_no_image"] += 1
            continue
        queue.put_nowait((item, image_url))

    cache_lock = asyncio.Lock()
    results: list[dict[str, Any]] = []
    decode_pool = ThreadPoolExecutor(max_workers=8)
    per_bucket_cap = math.ceil(target / len(CURATOR_DEPARTMENTS))
    bucket_counts: dict[str, int] = defaultdict(int)
    stop_event = asyncio.Event()

    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    async with httpx.AsyncClient(
        timeout=25.0,
        follow_redirects=True,
        headers=headers,
        limits=httpx.Limits(max_connections=max(concurrency * 2, 64), max_keepalive_connections=concurrency),
    ) as client:
        pbar = tqdm(total=target, desc="02_acquire", unit="art", dynamic_ncols=True)

        def refresh_postfix() -> None:
            errs = (
                stats["skipped_img_http"]
                + stats["skipped_img_err"]
                + stats["skipped_corrupt"]
                + stats["skipped_restricted"]
            )
            pbar.set_postfix(
                skip=stats["skipped_no_image"],
                err=errs,
                refresh=False,
            )

        async def worker() -> None:
            loop = asyncio.get_running_loop()
            while not stop_event.is_set():
                try:
                    item, image_url = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return

                try:
                    dept = item["department"]
                    if bucket_counts[dept] >= per_bucket_cap:
                        continue

                    obj_id = item["id"]
                    thumb_path = THUMBS_DIR / f"{obj_id}.jpg"
                    if not thumb_path.is_file() or thumb_path.stat().st_size == 0:
                        downloaded = False
                        for attempt in range(3):
                            if stop_event.is_set():
                                break
                            try:
                                img_resp = await client.get(image_url)
                                if img_resp.status_code == 200 and img_resp.content:
                                    thumb_path.write_bytes(img_resp.content)
                                    downloaded = True
                                    break
                                if img_resp.status_code == 404:
                                    stats["skipped_img_http"] += 1
                                    break
                                await asyncio.sleep(0.3 * (2 ** attempt))
                            except Exception:
                                await asyncio.sleep(0.3 * (2 ** attempt))
                        else:
                            stats["skipped_img_err"] += 1

                        if not downloaded:
                            continue

                    try:
                        is_restricted = await loop.run_in_executor(
                            decode_pool, is_restricted_placeholder_image, thumb_path
                        )
                        if is_restricted:
                            thumb_path.unlink(missing_ok=True)
                            stats["skipped_restricted"] += 1
                            continue
                        aspect_ratio, palette = await loop.run_in_executor(
                            decode_pool, extract_palette_and_ratio, thumb_path
                        )
                    except Exception:
                        thumb_path.unlink(missing_ok=True)
                        stats["skipped_corrupt"] += 1
                        continue

                    async with cache_lock:
                        if bucket_counts[dept] >= per_bucket_cap or len(results) >= target:
                            continue
                        bucket_counts[dept] += 1
                        enriched = {
                            **item,
                            "image": image_url,
                            "aspectRatio": aspect_ratio,
                            "palette": palette,
                            "thumbPath": str(thumb_path.relative_to(ROOT).as_posix()),
                        }
                        results.append(enriched)
                        stats["acquired"] += 1
                        pbar.update(1)
                        refresh_postfix()
                        if len(results) >= target:
                            stop_event.set()
                finally:
                    queue.task_done()

        try:
            workers = [asyncio.create_task(worker()) for _ in range(max(1, concurrency))]
            await asyncio.gather(*workers)
            refresh_postfix()
            pbar.refresh()
        finally:
            pbar.close()
            decode_pool.shutdown(wait=False)

    return results, dict(stats)


def run_stage_acquire(args: argparse.Namespace) -> None:
    ensure_passed(CURATE_OUT / "check.md", "01_curate")
    manifest_path = CURATE_OUT / "manifest.jsonl"
    candidates = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    results, stats = asyncio.run(
        acquire_async(
            candidates=candidates,
            target=args.target,
            concurrency=args.concurrency,
        )
    )

    catalog_path = ACQUIRE_OUT / "catalog.jsonl"
    with catalog_path.open("w", encoding="utf-8", newline="\n") as out:
        for item in results:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")

    dept_counts = Counter(item["department"] for item in results)
    report_lines = [
        "# Stage 02 — Acquire Report",
        "",
        f"- Acquired valid Met artworks: `{len(results):,}` (target `{args.target:,}`)",
        f"- Stats: `{json.dumps(stats)}`",
        "",
        "## Verified Department Counts",
        "",
        "| Curator Department | Count |",
        "|---|---:|",
    ]
    for dept in CURATOR_DEPARTMENTS:
        report_lines.append(f"| {dept} | {dept_counts.get(dept, 0):,} |")
    (ACQUIRE_OUT / "acquire-report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    passed = len(results) > 0 and all(
        item["image"].startswith("https://images.metmuseum.org/")
        and item["aspectRatio"] > 0
        and len(item["palette"]) == 5
        for item in results
    )
    write_check(
        ACQUIRE_OUT / "check.md",
        passed,
        f"verified {len(results)} Met CDN images, aspect ratios, and 5-hex palettes",
        [f"- {dept}: {dept_counts.get(dept, 0)}" for dept in CURATOR_DEPARTMENTS],
    )
    print(f"[02_acquire] Wrote {len(results):,} catalog records to {catalog_path}")
    if not passed:
        raise RuntimeError("Stage 02 acquire check failed; inspect stages/02_acquire/output/check.md")


# ============================================================================
# STAGE 03: EMBED, MEAN-CENTER, QUANTIZE INT8 & BUILD SAMPLES
# ============================================================================
def l2_normalize_np(arr: Any) -> Any:
    import numpy as np

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def resolve_torch_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def extract_feature_tensor(raw_out: Any) -> Any:
    import torch

    if isinstance(raw_out, torch.Tensor):
        return raw_out
    if hasattr(raw_out, "image_embeds") and raw_out.image_embeds is not None:
        return raw_out.image_embeds
    if hasattr(raw_out, "text_embeds") and raw_out.text_embeds is not None:
        return raw_out.text_embeds
    if hasattr(raw_out, "pooler_output") and raw_out.pooler_output is not None:
        return raw_out.pooler_output
    if isinstance(raw_out, (tuple, list)) and len(raw_out) > 0:
        return raw_out[0]
    raise TypeError(f"Unsupported CLIP output type: {type(raw_out)}")


def hex_to_lab(hex_str: str) -> tuple[float, float, float]:
    clean = hex_str.lstrip("#").strip()
    if len(clean) != 6:
        r8, g8, b8 = 128, 120, 110
    else:
        r8, g8, b8 = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)

    def lin(c255: int) -> float:
        s = max(0.0, min(1.0, c255 / 255.0))
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = lin(r8), lin(g8), lin(b8)
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.0
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def f(t: float) -> float:
        return math.cbrt(t) if t > 0.008856 else 7.787 * t + 16.0 / 116.0

    fx, fy, fz = f(x), f(y), f(z)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def compute_palette_harmony(palette_a: list[str], palette_b: list[str]) -> float:
    if not palette_a or not palette_b:
        return 0.5
    labs_a = [hex_to_lab(h) for h in palette_a]
    labs_b = [hex_to_lab(h) for h in palette_b]

    def dist(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
        return math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2)

    total = sum(min(dist(a, b) for b in labs_b) for a in labs_a)
    total += sum(min(dist(b, a) for a in labs_a) for b in labs_b)
    mean_de = total / (len(labs_a) + len(labs_b))
    return max(0.0, min(1.0, 1.0 - mean_de / 85.0))


def compute_aspect_match(ratio_a: float, ratio_b: float) -> float:
    if ratio_a <= 0 or ratio_b <= 0:
        return 0.5
    return min(ratio_a, ratio_b) / max(ratio_a, ratio_b)


def compute_vibe_metadata_boost(query_text: str, rec: dict[str, Any]) -> float:
    tokens = sorted({
        t for t in re.sub(r"[^a-z0-9\s-]", " ", query_text.lower()).split()
        if len(t) >= 3 and t not in VIBE_STOP_WORDS
    })
    if not tokens:
        return 0.0
    primary = f"{rec['era']} {rec['medium']} {rec['culture']} {rec['department']}".lower()
    title_artist = f"{rec['title']} {rec['artist']}".lower()
    hits = 0.0
    for tok in tokens:
        if tok in primary:
            hits += 1.0
        elif tok in title_artist:
            hits += 0.7
    return min(1.0, hits / len(tokens))


def _normalized_logistic(x: float, mid: float, k: float) -> float:
    lo = 1.0 / (1.0 + math.exp(k * mid))
    hi = 1.0 / (1.0 + math.exp(-k * (1.0 - mid)))
    return (1.0 / (1.0 + math.exp(-k * (x - mid))) - lo) / (hi - lo)


def calibrate_match_percent(score: float, mode: str = "photo") -> int:
    if not math.isfinite(score):
        return 75
    clamped = max(0.0, min(1.0, float(score)))
    if mode == "photo":
        mapped = _normalized_logistic(clamped, 0.34, 7.0)
    elif mode == "walk":
        mapped = _normalized_logistic(clamped, 0.50, 5.5)
    else:
        mapped = clamped
    return min(99, max(58, round(58 + mapped * 41)))


def encode_vec_f32_b64(vec: Any) -> str:
    import numpy as np

    raw = np.asarray(vec, dtype="<f4")
    return base64.b64encode(raw.tobytes()).decode("ascii")


def encode_compact_metadata(records: list[dict[str, Any]]) -> dict[str, Any]:
    depts = list(dict.fromkeys([*CURATOR_DEPARTMENTS, *(r["department"] for r in records)]))
    dept_idx = {d: i for i, d in enumerate(depts)}
    eras = list(dict.fromkeys(r["era"] for r in records))
    era_idx = {e: i for i, e in enumerate(eras)}

    rows: list[list[Any]] = []
    for r in records:
        obj_id = str(r["id"])
        img = str(r["image"])
        img_rel = img[len(IMG_PREFIX) :] if img.startswith(IMG_PREFIX) else img
        palette_hex = "".join(
            (h.lstrip("#").upper() + "000000")[:6] for h in (r.get("palette") or [])[:5]
        ).ljust(30, "0")
        row: list[Any] = [
            obj_id,
            r["title"],
            r["artist"],
            r["date"],
            r["medium"],
            r["culture"],
            dept_idx[r["department"]],
            era_idx[r["era"]],
            img_rel,
            round(float(r["aspectRatio"]), 3),
            palette_hex,
        ]
        default_url = f"{URL_PREFIX}{obj_id}"
        if r.get("url") and r["url"] != default_url:
            row.append(r["url"])
        rows.append(row)

    return {
        "v": 2,
        "imgPrefix": IMG_PREFIX,
        "urlPrefix": URL_PREFIX,
        "depts": depts,
        "eras": eras,
        "rows": rows,
    }


def decode_metadata_payload(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, dict) or raw.get("v") != 2:
        raise ValueError("Unsupported metadata.json format")
    img_prefix = raw.get("imgPrefix") or IMG_PREFIX
    url_prefix = raw.get("urlPrefix") or URL_PREFIX
    depts: list[str] = raw["depts"]
    eras: list[str] = raw["eras"]
    out: list[dict[str, Any]] = []
    for row in raw["rows"]:
        obj_id = str(row[0])
        img_rel = str(row[8])
        image = img_rel if img_rel.startswith("http") else f"{img_prefix}{img_rel}"
        hex30 = str(row[10])
        palette = [f"#{hex30[i * 6 : (i + 1) * 6]}" for i in range(5)]
        url = str(row[11]) if len(row) > 11 and row[11] else f"{url_prefix}{obj_id}"
        out.append({
            "id": obj_id,
            "title": str(row[1]),
            "artist": str(row[2]),
            "date": str(row[3]),
            "medium": str(row[4]),
            "culture": str(row[5]),
            "department": depts[int(row[6])],
            "era": eras[int(row[7])],
            "image": image,
            "url": url,
            "aspectRatio": float(row[9]),
            "palette": palette,
        })
    return out


def _load_rgb_image(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


def build_samples_bundle(
    quantized: Any,
    metadata_out: list[dict[str, Any]],
    mean_vec: Any,
    quant_scale: float,
    processor: Any,
    model: Any,
    device: str,
) -> dict[str, Any]:
    import numpy as np
    import torch

    manifest = load_samples_manifest()
    sample_specs = manifest["samples"]
    vibe_presets_list: list[str] = manifest["vibePresets"]

    for spec in sample_specs:
        img_rel = spec["image"].lstrip("/")
        if not (WEB_PUBLIC_DIR / img_rel).is_file():
            raise FileNotFoundError(f"Missing sample photograph: {WEB_PUBLIC_DIR / img_rel}")

    deq_scale = quant_scale / 127.0
    quant_f32 = quantized.astype(np.float32)

    # 1. Embed real sample photographs from web/public/samples/ and rerank with CIELAB + aspectRatio
    sample_pil = []
    sample_ratios: list[float] = []
    sample_palettes: list[list[str]] = []
    for spec in sample_specs:
        img_path = WEB_PUBLIC_DIR / spec["image"].lstrip("/")
        ratio, pal = extract_palette_and_ratio(img_path)
        sample_ratios.append(ratio)
        sample_palettes.append(pal)
        sample_pil.append(_load_rgb_image(img_path))

    with torch.inference_mode():
        sample_img_inputs = processor(images=sample_pil, return_tensors="pt").to(device)
        sample_img_feats = extract_feature_tensor(model.get_image_features(**sample_img_inputs))
        sample_img_raw = sample_img_feats.detach().cpu().numpy().astype(np.float32)

        vibe_text_inputs = processor(
            text=vibe_presets_list, padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        vibe_text_feats = extract_feature_tensor(model.get_text_features(**vibe_text_inputs))
        vibe_text_raw = vibe_text_feats.detach().cpu().numpy().astype(np.float32)

    # Image queries subtract dataset image mean; text queries stay L2-normalized to avoid modality gap.
    sample_centered = l2_normalize_np(l2_normalize_np(sample_img_raw) - mean_vec)
    vibe_unit = l2_normalize_np(vibe_text_raw)

    samples_out: list[dict[str, Any]] = []
    for s_idx, spec in enumerate(sample_specs):
        q = sample_centered[s_idx]
        scores = (quant_f32 @ q) * deq_scale
        top_40 = np.argsort(-scores)[:40]

        reranked: list[dict[str, Any]] = []
        for row_idx in top_40.tolist():
            rec = metadata_out[row_idx]
            clip_score = float(scores[row_idx])
            harmony = compute_palette_harmony(sample_palettes[s_idx], rec["palette"])
            aspect = compute_aspect_match(sample_ratios[s_idx], rec["aspectRatio"])
            final_score = 0.80 * clip_score + 0.15 * harmony + 0.05 * aspect
            reranked.append({
                **rec,
                "index": row_idx,
                "clipScore": round(clip_score, 6),
                "score": round(final_score, 6),
                "matchPercent": calibrate_match_percent(final_score, "photo"),
            })
        reranked.sort(key=lambda item: item["score"], reverse=True)
        samples_out.append({
            "id": spec["id"],
            "label": spec["label"],
            "image": spec["image"],
            "vibePrompt": spec["vibePrompt"],
            "palette": sample_palettes[s_idx],
            "aspectRatio": sample_ratios[s_idx],
            "queryVectorB64": encode_vec_f32_b64(q),
            "matches": reranked,
        })

    # 2. Precompute 0ms Vibe Preset chip matches matching web/src/lib/vibe-boost.ts 1:1
    vibe_presets_out: dict[str, list[dict[str, Any]]] = {}
    vibe_preset_vectors_out: dict[str, str] = {}
    for v_idx, prompt in enumerate(vibe_presets_list):
        q = vibe_unit[v_idx]
        scores = (quant_f32 @ q) * deq_scale
        top_40 = np.argsort(-scores)[:40]
        clip_vals = [float(scores[i]) for i in top_40.tolist()]
        min_c, max_c = min(clip_vals), max(clip_vals)
        denom = max(max_c - min_c, 0.06)

        reranked = []
        for row_idx in top_40.tolist():
            rec = metadata_out[row_idx]
            clip_score = float(scores[row_idx])
            clip_norm = max(0.0, 1.0 - (max_c - clip_score) / denom)
            meta_boost = compute_vibe_metadata_boost(prompt, rec)
            final_score = 0.82 * clip_norm + 0.18 * meta_boost
            reranked.append({
                **rec,
                "index": row_idx,
                "clipScore": round(clip_score, 6),
                "score": round(final_score, 6),
                "matchPercent": calibrate_match_percent(final_score, "vibe"),
            })
        reranked.sort(key=lambda item: item["score"], reverse=True)
        norm_prompt = prompt.strip().lower()
        vibe_presets_out[norm_prompt] = reranked
        vibe_preset_vectors_out[norm_prompt] = encode_vec_f32_b64(q)

    return {
        "samples": samples_out,
        "vibePresets": vibe_presets_out,
        "vibePresetVectors": vibe_preset_vectors_out,
    }


def _has_near_white_swatch(palette: list[str]) -> bool:
    for hx in palette:
        clean = hx.lstrip("#").strip()
        if len(clean) != 6:
            continue
        r, g, b = int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)
        if min(r, g, b) >= 235 and max(r, g, b) - min(r, g, b) <= 15:
            return True
    return False


def _recover_titles_from_csv(
    metadata_in: list[dict[str, Any]],
    csv_path: Path,
) -> int:
    if not csv_path.is_file():
        return 0
    needs_recovery: set[str] = {
        str(rec["id"])
        for rec in metadata_in
        if "|" in str(rec.get("title") or "") or len(str(rec.get("title") or "")) >= 158
    }
    if not needs_recovery:
        return 0

    raw_titles: dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            oid = (row.get("Object ID") or "").strip()
            if oid in needs_recovery:
                t = row.get("Title") or ""
                if t:
                    raw_titles[oid] = t
                if len(raw_titles) >= len(needs_recovery):
                    break

    updated = 0
    for rec in metadata_in:
        oid = str(rec["id"])
        if oid in raw_titles:
            rec["title"] = clean_title(raw_titles[oid], fallback=str(rec.get("title") or "Untitled"))
            updated += 1
    return updated


def polish_index(
    quantized: Any,
    metadata_in: list[dict[str, Any]],
    quant_scale: float,
    similarity_threshold: float = 0.93,
    max_title_repeats: int = 3,
    thumbs_dir: Path | None = THUMBS_DIR,
) -> tuple[Any, list[dict[str, Any]], dict[str, int]]:
    import numpy as np

    cleaned: list[dict[str, Any]] = []
    for rec in metadata_in:
        cleaned.append({
            **rec,
            "id": str(rec["id"]),
            "title": clean_title(rec.get("title"), fallback="Untitled"),
            "artist": clean_artist(rec.get("artist"), fallback="Unknown Artisan", limit=120),
            "date": clean_str(rec.get("date"), fallback="Undated", limit=64),
            "medium": clean_str(rec.get("medium"), fallback="Mixed media", limit=140),
            "culture": clean_str(rec.get("culture"), fallback="Unknown", limit=80),
        })

    # Prefer works by named artists when deduplicating identical titles & near-duplicates.
    order = sorted(
        range(len(cleaned)),
        key=lambda i: 0 if cleaned[i]["artist"] != "Unknown Artisan" else 1,
    )

    title_counts: Counter[str] = Counter()
    step1_indices: list[int] = []
    dropped_restricted = 0
    dropped_generic = 0
    dropped_title_cap = 0

    for i in order:
        rec = cleaned[i]
        if is_restricted_image_url(str(rec.get("image") or "")):
            dropped_restricted += 1
            continue
        if thumbs_dir is not None:
            tp = thumbs_dir / f"{rec['id']}.jpg"
            if tp.is_file() and is_restricted_placeholder_image(tp):
                dropped_restricted += 1
                continue

        t_norm = rec["title"].strip().lower()
        if GENERIC_TITLE_RE.search(t_norm):
            dropped_generic += 1
            continue
        if title_counts[t_norm] >= max_title_repeats:
            dropped_title_cap += 1
            continue
        title_counts[t_norm] += 1
        step1_indices.append(i)

    qf = quantized[step1_indices].astype(np.float32) * (quant_scale / 127.0)
    qu = l2_normalize_np(qf)

    dup = np.zeros(len(step1_indices), dtype=bool)
    keep_orig_indices: list[int] = []
    dropped_near_dup = 0
    for start in range(0, len(qu), 1000):
        end = min(len(qu), start + 1000)
        sims = qu[start:end] @ qu.T
        for local_i in range(end - start):
            gi = start + local_i
            if dup[gi]:
                continue
            keep_orig_indices.append(step1_indices[gi])
            later = np.where(sims[local_i, gi + 1 :] > similarity_threshold)[0] + (gi + 1)
            if len(later) > 0:
                dup[later] = True
    dropped_near_dup = int(dup.sum())

    keep_orig_indices.sort()
    kept_quantized = quantized[keep_orig_indices]
    kept_metadata = [cleaned[i] for i in keep_orig_indices]
    stats = {
        "input": len(metadata_in),
        "kept": len(kept_metadata),
        "droppedRestricted": dropped_restricted,
        "droppedGeneric": dropped_generic,
        "droppedTitleCap": dropped_title_cap,
        "droppedNearDup": dropped_near_dup,
    }
    return kept_quantized, kept_metadata, stats


def run_stage_polish(args: argparse.Namespace) -> None:
    import numpy as np
    from transformers import CLIPModel, CLIPProcessor

    base_dir = (
        EMBED_OUT
        if all((EMBED_OUT / f).is_file() for f in ("embeddings.bin", "metadata.json", "mean_vector.json"))
        else PUBLISH_DIR
    )
    bin_path = base_dir / "embeddings.bin"
    meta_path = base_dir / "metadata.json"
    mean_path = base_dir / "mean_vector.json"
    if not (bin_path.is_file() and meta_path.is_file() and mean_path.is_file()):
        raise FileNotFoundError(
            "Missing indexed assets (embeddings.bin, metadata.json, mean_vector.json). Run --stage embed first."
        )

    mean_payload = json.loads(mean_path.read_text(encoding="utf-8"))
    metadata_in = decode_metadata_payload(json.loads(meta_path.read_text(encoding="utf-8")))
    mean_vec = np.array(mean_payload["mean"], dtype=np.float32)
    quant_scale = float(mean_payload["quantScale"])
    quantized = np.frombuffer(bin_path.read_bytes(), dtype=np.int8).reshape(-1, VECTOR_DIM)

    if len(quantized) != len(metadata_in):
        raise RuntimeError(
            f"Index length mismatch: embeddings={len(quantized)} vs metadata={len(metadata_in)}"
        )

    recovered_titles = _recover_titles_from_csv(metadata_in, CURATE_OUT / "MetObjects.csv")
    kept_quantized, kept_metadata, stats = polish_index(quantized, metadata_in, quant_scale)

    palette_jobs: list[tuple[int, Path]] = []
    for idx_pos, rec in enumerate(kept_metadata):
        tp = THUMBS_DIR / f"{rec['id']}.jpg"
        if tp.is_file() and _has_near_white_swatch(rec.get("palette") or []):
            palette_jobs.append((idx_pos, tp))

    refreshed_palettes = 0
    if palette_jobs:
        def _reextract(job: tuple[int, Path]) -> tuple[int, float, list[str]] | None:
            pos, path = job
            try:
                ratio, pal = extract_palette_and_ratio(path)
                return pos, ratio, pal
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            for res in pool.map(_reextract, palette_jobs):
                if res is not None:
                    pos, ratio, pal = res
                    kept_metadata[pos]["aspectRatio"] = ratio
                    kept_metadata[pos]["palette"] = pal
                    refreshed_palettes += 1

    stats["recoveredCsvTitles"] = recovered_titles
    stats["refreshedWhitePalettes"] = refreshed_palettes
    print(f"[polish] {stats['input']:,} -> {stats['kept']:,} works ({stats})")

    EMBED_OUT.mkdir(parents=True, exist_ok=True)
    out_bin = EMBED_OUT / "embeddings.bin"
    out_meta = EMBED_OUT / "metadata.json"
    out_mean = EMBED_OUT / "mean_vector.json"
    out_samples = EMBED_OUT / "samples.json"

    out_bin.write_bytes(kept_quantized.tobytes(order="C"))
    compact_meta = encode_compact_metadata(kept_metadata)
    out_meta.write_text(json.dumps(compact_meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    mean_payload["count"] = len(kept_metadata)
    out_mean.write_text(json.dumps(mean_payload, separators=(",", ":")), encoding="utf-8")

    device = resolve_torch_device(args.device)
    print(f"[polish] Loading {CLIP_MODEL_PY} on {device} for sample bundles...")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_PY)
    model = CLIPModel.from_pretrained(CLIP_MODEL_PY).to(device)
    model.eval()

    samples_bundle = build_samples_bundle(
        quantized=kept_quantized,
        metadata_out=kept_metadata,
        mean_vec=mean_vec,
        quant_scale=quant_scale,
        processor=processor,
        model=model,
        device=device,
    )
    out_samples.write_text(
        json.dumps(samples_bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    bin_bytes = out_bin.stat().st_size
    meta_bytes = out_meta.stat().st_size
    within_pages_limit = max(bin_bytes, meta_bytes) < PAGES_MAX_FILE_BYTES
    passed = (
        bin_bytes == len(kept_metadata) * VECTOR_DIM
        and within_pages_limit
        and all(len(s["matches"]) > 0 for s in samples_bundle["samples"])
        and all(len(v) > 0 for v in samples_bundle["vibePresets"].values())
    )
    write_check(
        EMBED_OUT / "check.md",
        passed,
        f"polished {len(kept_metadata)} works, bin={bin_bytes / (1024 * 1024):.2f}MB, meta={meta_bytes / (1024 * 1024):.2f}MB",
        [
            f"- bin bytes: {bin_bytes} (expected {len(kept_metadata) * VECTOR_DIM})",
            f"- metadata bytes: {meta_bytes} (< {PAGES_MAX_FILE_BYTES})",
            f"- polish stats: {json.dumps(stats)}",
        ],
    )
    if not passed:
        raise RuntimeError("Stage 03 polish check failed; inspect stages/03_embed/output/check.md")

    if args.publish:
        PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
        for fname in ("embeddings.bin", "metadata.json", "mean_vector.json", "samples.json"):
            shutil.copy2(EMBED_OUT / fname, PUBLISH_DIR / fname)
        print(f"[polish] Published static bundle to {PUBLISH_DIR}")


def run_stage_samples(args: argparse.Namespace) -> None:
    import numpy as np
    from transformers import CLIPModel, CLIPProcessor

    base_dir = (
        EMBED_OUT
        if all((EMBED_OUT / f).is_file() for f in ("embeddings.bin", "metadata.json", "mean_vector.json"))
        else PUBLISH_DIR
    )
    bin_path = base_dir / "embeddings.bin"
    meta_path = base_dir / "metadata.json"
    mean_path = base_dir / "mean_vector.json"
    if not (bin_path.is_file() and meta_path.is_file() and mean_path.is_file()):
        raise FileNotFoundError(
            "Missing indexed assets (embeddings.bin, metadata.json, mean_vector.json). Run --stage embed first."
        )

    mean_payload = json.loads(mean_path.read_text(encoding="utf-8"))
    metadata_out = decode_metadata_payload(json.loads(meta_path.read_text(encoding="utf-8")))
    mean_vec = np.array(mean_payload["mean"], dtype=np.float32)
    quant_scale = float(mean_payload["quantScale"])
    quantized = np.frombuffer(bin_path.read_bytes(), dtype=np.int8).reshape(-1, VECTOR_DIM)

    if len(quantized) != len(metadata_out):
        raise RuntimeError(
            f"Index length mismatch: embeddings={len(quantized)} vs metadata={len(metadata_out)}"
        )

    device = resolve_torch_device(args.device)
    print(f"[samples] Loading {CLIP_MODEL_PY} on {device} for {len(metadata_out):,} artworks...")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_PY)
    model = CLIPModel.from_pretrained(CLIP_MODEL_PY).to(device)
    model.eval()

    samples_bundle = build_samples_bundle(
        quantized=quantized,
        metadata_out=metadata_out,
        mean_vec=mean_vec,
        quant_scale=quant_scale,
        processor=processor,
        model=model,
        device=device,
    )

    EMBED_OUT.mkdir(parents=True, exist_ok=True)
    embed_samples_path = EMBED_OUT / "samples.json"
    payload_text = json.dumps(samples_bundle, ensure_ascii=False, separators=(",", ":"))
    embed_samples_path.write_text(payload_text, encoding="utf-8")
    print(f"[samples] Wrote {embed_samples_path}")

    if args.publish:
        PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(embed_samples_path, PUBLISH_DIR / "samples.json")
        print(f"[samples] Published {PUBLISH_DIR / 'samples.json'}")


def run_stage_embed(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import CLIPModel, CLIPProcessor

    ensure_passed(ACQUIRE_OUT / "check.md", "02_acquire")
    manifest = load_samples_manifest()
    for spec in manifest["samples"]:
        img_rel = spec["image"].lstrip("/")
        if not (WEB_PUBLIC_DIR / img_rel).is_file():
            raise FileNotFoundError(f"Missing sample photograph: {WEB_PUBLIC_DIR / img_rel}")

    EMBED_OUT.mkdir(parents=True, exist_ok=True)
    catalog_path = ACQUIRE_OUT / "catalog.jsonl"
    records = [
        json.loads(line)
        for line in catalog_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise RuntimeError("Stage 02 catalog.jsonl is empty")

    device = resolve_torch_device(args.device)
    print(f"[03_embed] Loading {CLIP_MODEL_PY} on {device}...")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_PY)
    model = CLIPModel.from_pretrained(CLIP_MODEL_PY).to(device)
    model.eval()

    raw_embeddings: list[Any] = []
    valid_records: list[dict[str, Any]] = []
    batch_size = max(1, args.batch_size)

    def open_item(item: dict[str, Any]) -> tuple[dict[str, Any], Any] | None:
        thumb = ROOT / item["thumbPath"]
        try:
            return item, _load_rgb_image(thumb)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as io_pool, torch.inference_mode(), tqdm(
        total=len(records), desc="03_embed", unit="img", dynamic_ncols=True
    ) as pbar:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            opened = [res for res in io_pool.map(open_item, batch) if res is not None]
            if opened:
                batch_valid = [pair[0] for pair in opened]
                pil_images = [pair[1] for pair in opened]

                inputs = processor(images=pil_images, return_tensors="pt").to(device)
                feats = extract_feature_tensor(model.get_image_features(**inputs))
                raw_embeddings.append(feats.detach().cpu().numpy().astype(np.float32))
                valid_records.extend(batch_valid)
            pbar.update(len(batch))

    raw_matrix = np.vstack(raw_embeddings)
    if raw_matrix.shape != (len(valid_records), VECTOR_DIM):
        raise RuntimeError(f"Unexpected embedding matrix shape: {raw_matrix.shape}")

    # Canonical mean-centering transform (must match web/src/lib/vector-math.ts 1:1)
    unit_matrix = l2_normalize_np(raw_matrix)
    mean_vec = unit_matrix.mean(axis=0).astype(np.float32)
    centered = l2_normalize_np(unit_matrix - mean_vec)

    quant_scale = float(np.max(np.abs(centered)))
    if quant_scale < 1e-12:
        quant_scale = 1.0
    quantized = np.clip(np.rint((centered / quant_scale) * 127.0), -127, 127).astype(np.int8)

    sample_n = min(400, len(valid_records))
    rng = np.random.default_rng(args.seed)
    idx_a = rng.integers(0, len(valid_records), size=sample_n)
    idx_b = rng.integers(0, len(valid_records), size=sample_n)
    exact_cos = np.sum(centered[idx_a] * centered[idx_b], axis=1)
    deq = quantized.astype(np.float32) * (quant_scale / 127.0)
    approx_cos = np.sum(centered[idx_a] * deq[idx_b], axis=1)
    mean_abs_err = float(np.mean(np.abs(exact_cos - approx_cos)))

    bin_path = EMBED_OUT / "embeddings.bin"
    bin_path.write_bytes(quantized.tobytes(order="C"))

    metadata_out = [
        {
            "id": str(rec["id"]),
            "title": clean_title(rec.get("title"), fallback="Untitled"),
            "artist": clean_artist(rec.get("artist"), fallback="Unknown Artisan", limit=120),
            "date": clean_str(rec.get("date"), fallback="Undated", limit=64),
            "medium": clean_str(rec.get("medium"), fallback="Mixed media", limit=140),
            "culture": clean_str(rec.get("culture"), fallback="Unknown", limit=80),
            "department": rec["department"],
            "era": rec["era"],
            "image": rec["image"],
            "url": rec["url"],
            "aspectRatio": rec["aspectRatio"],
            "palette": rec["palette"],
        }
        for rec in valid_records
    ]
    meta_path = EMBED_OUT / "metadata.json"
    meta_path.write_text(
        json.dumps(encode_compact_metadata(metadata_out), ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    mean_payload = {
        "model": CLIP_MODEL_WEB,
        "dimensions": VECTOR_DIM,
        "count": len(valid_records),
        "quantScale": round(quant_scale, 7),
        "isPlaceholder": False,
        "mean": [round(float(x), 7) for x in mean_vec.tolist()],
    }
    mean_path = EMBED_OUT / "mean_vector.json"
    mean_path.write_text(json.dumps(mean_payload, separators=(",", ":")), encoding="utf-8")

    samples_bundle = build_samples_bundle(
        quantized=quantized,
        metadata_out=metadata_out,
        mean_vec=mean_vec,
        quant_scale=quant_scale,
        processor=processor,
        model=model,
        device=device,
    )
    samples_out = samples_bundle["samples"]
    vibe_presets_out = samples_bundle["vibePresets"]

    samples_path = EMBED_OUT / "samples.json"
    samples_path.write_text(
        json.dumps(samples_bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    bin_bytes = bin_path.stat().st_size
    meta_bytes = meta_path.stat().st_size
    within_pages_limit = max(bin_bytes, meta_bytes) < PAGES_MAX_FILE_BYTES
    passed = (
        bin_bytes == len(valid_records) * VECTOR_DIM
        and len(valid_records) == len(metadata_out)
        and mean_abs_err < 0.015
        and within_pages_limit
        and all(len(s["matches"]) > 0 for s in samples_out)
        and all(len(v) > 0 for v in vibe_presets_out.values())
    )

    eval_lines = [
        "# Stage 03 — Embedding & Quantization Eval Report",
        "",
        f"- Model: `{CLIP_MODEL_PY}` -> `{CLIP_MODEL_WEB}` (512d)",
        f"- Total indexed artworks: `{len(valid_records):,}`",
        f"- `embeddings.bin`: `{bin_bytes / (1024 * 1024):.2f} MB` (`quantScale={quant_scale:.6f}`)",
        f"- `metadata.json`: `{meta_bytes / (1024 * 1024):.2f} MB`",
        f"- Quantization cosine MAE ({sample_n} pairs): `{mean_abs_err:.6f}`",
        "",
        "## Real Sample Photographs Top-1",
        "",
    ]
    for s in samples_out:
        top = s["matches"][0]
        eval_lines.append(f"- **{s['label']}** -> *{top['title']}* ({top['department']}, No. {top['id']})")
    (EMBED_OUT / "eval-report.md").write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    write_check(
        EMBED_OUT / "check.md",
        passed,
        f"embedded {len(valid_records)} works, bin={bin_bytes / (1024 * 1024):.2f}MB, MAE={mean_abs_err:.5f}",
        [
            f"- bin bytes: {bin_bytes} (expected {len(valid_records) * VECTOR_DIM})",
            f"- metadata bytes: {meta_bytes} (< {PAGES_MAX_FILE_BYTES})",
            f"- quantization MAE: {mean_abs_err:.6f}",
        ],
    )
    print(f"[03_embed] Wrote static bundle to {EMBED_OUT} (MAE={mean_abs_err:.5f})")

    if not passed:
        raise RuntimeError("Stage 03 embed check failed; inspect stages/03_embed/output/check.md")

    if args.publish:
        PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
        for fname in ("embeddings.bin", "metadata.json", "mean_vector.json", "samples.json"):
            shutil.copy2(EMBED_OUT / fname, PUBLISH_DIR / fname)
        print(f"[03_embed] Published static bundle to {PUBLISH_DIR}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Placard offline Met Open Access ingestion")
    parser.add_argument(
        "--stage",
        choices=("all", "curate", "acquire", "embed", "samples", "polish"),
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument("--target", type=int, default=10000, help="Target curated artwork count (default: 10000)")
    parser.add_argument("--csv", type=str, default=None, help="Optional local path to MetObjects.csv")
    parser.add_argument("--rate-limit", type=float, default=20.0, help=argparse.SUPPRESS)
    parser.add_argument("--concurrency", type=int, default=32, help="Async CDN HTTP worker count (default: 32)")
    parser.add_argument("--batch-size", type=int, default=64, help="CLIP inference batch size (default: 64)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="PyTorch device")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument("--publish", action=argparse.BooleanOptionalAction, default=True, help="Copy Stage 03 outputs to web/public/data/")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.stage == "samples":
        run_stage_samples(args)
        return 0
    if args.stage == "polish":
        run_stage_polish(args)
        return 0
    if args.stage in ("all", "curate"):
        run_stage_curate(args)
    if args.stage in ("all", "acquire"):
        run_stage_acquire(args)
    if args.stage in ("all", "embed"):
        run_stage_embed(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
