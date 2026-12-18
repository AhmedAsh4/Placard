#!/usr/bin/env python3
"""Multi-museum open-access ingestion pipeline for Placard.

Adds Art Institute of Chicago (AIC), Cleveland Museum of Art (CMA), and
National Gallery of Art (NGA) alongside The Met, emitting per-museum packed
int4 shards + compact v3 metadata for minimal Cloudflare Pages downloads.

Usage:
  py -I scripts/ingest_museums.py --stage all --per-museum 2500 --publish
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ingest_met as met  # noqa: E402

ROOT = met.ROOT
CURATE_OUT = met.CURATE_OUT
ACQUIRE_OUT = met.ACQUIRE_OUT
EMBED_OUT = met.EMBED_OUT
PUBLISH_DIR = met.PUBLISH_DIR
WEB_PUBLIC_DIR = met.WEB_PUBLIC_DIR
CURATOR_DEPARTMENTS = met.CURATOR_DEPARTMENTS
VECTOR_DIM = met.VECTOR_DIM
PAGES_MAX_FILE_BYTES = met.PAGES_MAX_FILE_BYTES
BLOAT_PATTERN = met.BLOAT_PATTERN
GENERIC_TITLE_RE = met.GENERIC_TITLE_RE
l2_normalize_np = met.l2_normalize_np
load_samples_manifest = met.load_samples_manifest
resolve_torch_device = met.resolve_torch_device
extract_feature_tensor = met.extract_feature_tensor
decode_metadata_payload = met.decode_metadata_payload

NEW_MUSEUMS = ("aic", "cma", "nga")
ALL_MUSEUMS = ("met", *NEW_MUSEUMS)

MUSEUM_SPECS: dict[str, dict[str, str]] = {
    "met": {
        "name": "The Metropolitan Museum of Art",
        "shortName": "Met",
        "linkLabel": "The Met",
        "imgPrefix": "https://images.metmuseum.org/CRDImages/",
        "imgSuffix": "",
        "urlPrefix": "https://www.metmuseum.org/art/collection/search/",
        "urlSuffix": "",
    },
    "aic": {
        "name": "Art Institute of Chicago",
        "shortName": "AIC",
        "linkLabel": "Art Institute",
        "imgPrefix": "https://www.artic.edu/iiif/2/",
        "imgSuffix": "/full/600,/0/default.jpg",
        "urlPrefix": "https://www.artic.edu/artworks/",
        "urlSuffix": "",
    },
    "cma": {
        "name": "Cleveland Museum of Art",
        "shortName": "CMA",
        "linkLabel": "Cleveland Museum",
        "imgPrefix": "https://openaccess-cdn.clevelandart.org/",
        "imgSuffix": "",
        "urlPrefix": "https://clevelandart.org/art/",
        "urlSuffix": "",
    },
    "nga": {
        "name": "National Gallery of Art",
        "shortName": "NGA",
        "linkLabel": "National Gallery",
        "imgPrefix": "https://api.nga.gov/iiif/",
        "imgSuffix": "/full/!600,600/0/default.jpg",
        "urlPrefix": "https://www.nga.gov/collection/art-object-page.",
        "urlSuffix": ".html",
    },
}

NGA_OBJECTS_URL = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects.csv"
NGA_IMAGES_URL = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/published_images.csv"
AIC_SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
CMA_API_URL = "https://openaccess-api.clevelandart.org/api/artworks/"


def map_generic_department(
    dept: str = "",
    cls: str = "",
    art_type: str = "",
    medium: str = "",
    title: str = "",
) -> str | None:
    d = dept.lower()
    c = f"{cls} {art_type}".lower()
    m = medium.lower()
    t = title.lower()
    hay = f"{d} {c} {m}"

    if any(k in hay for k in ("photograph", "daguerreotype", "gelatin silver", "albumen", "cyanotype", "ambrotype")):
        return "Photography"

    if any(k in hay for k in ("arms and armor", "armor", "sword", "helmet", "shield", "dagger", "halberd", "firearm")):
        return "Armor & Objects"

    if any(k in d or k in c for k in ("ancient", "egyptian", "greek and roman", "classical", "near eastern", "byzantine")):
        if any(k in c or k in t for k in ("sculpture", "statue", "bust", "relief", "head of")):
            return "Sculpture"
        return "Ancient"

    if any(k in c for k in ("sculpture", "statue", "bust", "relief", "figurine")) or any(
        k in m for k in ("marble", "terracotta", "limestone", "alabaster")
    ):
        return "Sculpture"

    if any(
        k in c or k in m
        for k in (
            "painting",
            "oil on",
            "tempera",
            "watercolor",
            "gouache",
            "pastel",
            "print",
            "drawing",
            "etching",
            "lithograph",
            "engraving",
            "woodcut",
            "woodblock",
            "scroll",
            "screen",
            "miniature",
            "illuminated",
        )
    ):
        return "Paintings"

    if any(
        k in hay
        for k in (
            "ceramic",
            "porcelain",
            "vessel",
            "vase",
            "jar",
            "bowl",
            "metalwork",
            "silver",
            "gold",
            "bronze",
            "clock",
            "glass",
            "jade",
            "lacquer",
            "textile",
            "tapestry",
            "furniture",
            "decorative",
            "applied arts",
            "instrument",
            "jewelry",
            "vessel",
            "enamel",
        )
    ):
        return "Armor & Objects"

    if any(k in d for k in ("painting", "european", "american", "modern", "prints and drawings")):
        return "Paintings"

    return None


def sample_balanced_candidates(
    pools: dict[str, dict[str, list[dict[str, Any]]]],
    target_count: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    per_bucket_quota = math.ceil(target_count / len(CURATOR_DEPARTMENTS))
    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {d: 0 for d in CURATOR_DEPARTMENTS}
    leftovers: list[dict[str, Any]] = []

    for dept in CURATOR_DEPARTMENTS:
        hl = pools[dept]["highlight"]
        reg = pools[dept]["regular"]
        rng.shuffle(hl)
        rng.shuffle(reg)
        combined = hl + reg
        take = combined[:per_bucket_quota]
        selected.extend(take)
        bucket_counts[dept] = len(take)
        leftovers.extend(combined[per_bucket_quota:])

    if len(selected) < target_count and leftovers:
        rng.shuffle(leftovers)
        needed = target_count - len(selected)
        extra = leftovers[:needed]
        selected.extend(extra)
        for rec in extra:
            bucket_counts[rec["department"]] += 1

    rng.shuffle(selected)
    return selected, bucket_counts


# ============================================================================
# MUSEUM CURATION ADAPTERS (STAGE 01)
# ============================================================================
def curate_aic(target_cand: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import httpx
    from tqdm import tqdm

    fields = [
        "id",
        "title",
        "artist_title",
        "date_display",
        "date_start",
        "date_end",
        "medium_display",
        "place_of_origin",
        "department_title",
        "classification_title",
        "artwork_type_title",
        "image_id",
        "is_boosted",
    ]

    queries: list[tuple[str, dict[str, Any], int]] = [
        (
            "AIC highlights",
            {
                "bool": {
                    "must": [
                        {"term": {"is_public_domain": True}},
                        {"exists": {"field": "image_id"}},
                    ]
                }
            },
            18,
        ),
        (
            "AIC photography",
            {
                "bool": {
                    "must": [
                        {"term": {"is_public_domain": True}},
                        {"exists": {"field": "image_id"}},
                        {"match": {"artwork_type_title": "Photograph"}},
                    ]
                }
            },
            12,
        ),
        (
            "AIC sculpture",
            {
                "bool": {
                    "must": [
                        {"term": {"is_public_domain": True}},
                        {"exists": {"field": "image_id"}},
                        {"match": {"artwork_type_title": "Sculpture"}},
                    ]
                }
            },
            12,
        ),
        (
            "AIC ancient",
            {
                "bool": {
                    "must": [
                        {"term": {"is_public_domain": True}},
                        {"exists": {"field": "image_id"}},
                        {"match": {"department_title": "Ancient"}},
                    ]
                }
            },
            12,
        ),
        (
            "AIC objects & armor",
            {
                "bool": {
                    "must": [
                        {"term": {"is_public_domain": True}},
                        {"exists": {"field": "image_id"}},
                        {
                            "multi_match": {
                                "query": "Armor Ceramic Vessel Metalwork Decorative Textile",
                                "fields": ["artwork_type_title", "department_title", "classification_title"],
                            }
                        },
                    ]
                }
            },
            16,
        ),
    ]

    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        dept: {"highlight": [], "regular": []} for dept in CURATOR_DEPARTMENTS
    }
    seen_ids: set[str] = set()

    with httpx.Client(
        timeout=30.0,
        follow_redirects=True,
        headers={"User-Agent": met.BROWSER_USER_AGENT},
    ) as client:
        for label, es_query, max_pages in queries:
            for page in tqdm(range(1, max_pages + 1), desc=label, unit="pg", dynamic_ncols=True):
                payload = {
                    "query": es_query,
                    "fields": fields,
                    "limit": 100,
                    "page": page,
                    "sort": [{"is_boosted": "desc"}, {"_score": "desc"}],
                }
                resp = None
                for attempt in range(3):
                    try:
                        resp = client.post(AIC_SEARCH_URL, json=payload)
                        if resp.status_code == 200:
                            break
                    except Exception:
                        pass
                    import time

                    time.sleep(0.5 * (2**attempt))

                if resp is None or resp.status_code != 200:
                    break
                body = resp.json()
                items = body.get("data") or []
                if not items:
                    break

                for item in items:
                    raw_id = str(item.get("id") or "").strip()
                    img_id = str(item.get("image_id") or "").strip()
                    if not raw_id.isdigit() or not img_id or raw_id in seen_ids:
                        continue
                    title = met.clean_title(item.get("title"), fallback="")
                    if not title or GENERIC_TITLE_RE.search(title):
                        continue
                    haystack = " ".join([
                        item.get("classification_title") or "",
                        item.get("artwork_type_title") or "",
                        title,
                    ])
                    if BLOAT_PATTERN.search(haystack):
                        continue
                    bucket = map_generic_department(
                        dept=item.get("department_title") or "",
                        cls=item.get("classification_title") or "",
                        art_type=item.get("artwork_type_title") or "",
                        medium=item.get("medium_display") or "",
                        title=title,
                    )
                    if bucket is None:
                        continue

                    seen_ids.add(raw_id)
                    is_hl = bool(item.get("is_boosted"))
                    record = {
                        "id": f"aic:{raw_id}",
                        "museum": "aic",
                        "title": title,
                        "artist": met.clean_artist(item.get("artist_title"), fallback="Unknown Artisan", limit=120),
                        "date": met.clean_str(item.get("date_display"), fallback="Undated", limit=64),
                        "medium": met.clean_str(item.get("medium_display"), fallback="Mixed media", limit=140),
                        "culture": met.clean_str(item.get("place_of_origin"), fallback="Unknown", limit=80),
                        "department": bucket,
                        "era": met.derive_era(
                            str(item.get("date_start") or ""),
                            str(item.get("date_end") or ""),
                        ),
                        "image": f"https://www.artic.edu/iiif/2/{img_id}/full/600,/0/default.jpg",
                        "url": f"https://www.artic.edu/artworks/{raw_id}",
                        "isHighlight": is_hl,
                    }
                    tier = "highlight" if is_hl else "regular"
                    pools[bucket][tier].append(record)

                if len(items) < 100:
                    break

    return sample_balanced_candidates(pools, target_cand, seed)


def curate_cma(target_cand: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import httpx
    from tqdm import tqdm

    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        dept: {"highlight": [], "regular": []} for dept in CURATOR_DEPARTMENTS
    }
    seen_ids: set[str] = set()

    queries: list[tuple[str, dict[str, Any], int]] = [
        ("CMA general", {"cc0": 1, "has_image": 1, "limit": 1000}, 10),
        ("CMA photography", {"cc0": 1, "has_image": 1, "type": "Photograph", "limit": 1000}, 3),
        ("CMA sculpture", {"cc0": 1, "has_image": 1, "type": "Sculpture", "limit": 1000}, 3),
        ("CMA armor", {"cc0": 1, "has_image": 1, "type": "Arms and Armor", "limit": 1000}, 2),
        ("CMA ceramic", {"cc0": 1, "has_image": 1, "type": "Ceramic", "limit": 1000}, 2),
        ("CMA metalwork", {"cc0": 1, "has_image": 1, "type": "Metalwork", "limit": 1000}, 2),
        (
            "CMA ancient",
            {"cc0": 1, "has_image": 1, "department": "Egyptian and Ancient Near Eastern Art", "limit": 1000},
            2,
        ),
        (
            "CMA classical",
            {"cc0": 1, "has_image": 1, "department": "Greek and Roman Art", "limit": 1000},
            2,
        ),
    ]

    with httpx.Client(
        timeout=35.0,
        follow_redirects=True,
        headers={"User-Agent": met.BROWSER_USER_AGENT},
    ) as client:
        for label, base_params, max_pages in queries:
            for pg in tqdm(range(max_pages), desc=label, unit="pg", dynamic_ncols=True):
                params = {**base_params, "skip": pg * 1000}
                resp = None
                for attempt in range(3):
                    try:
                        resp = client.get(CMA_API_URL, params=params)
                        if resp.status_code == 200:
                            break
                    except Exception:
                        pass
                    import time

                    time.sleep(0.5 * (2**attempt))

                if resp is None or resp.status_code != 200:
                    break
                items = resp.json().get("data") or []
                if not items:
                    break

                for item in items:
                    raw_id = str(item.get("id") or "").strip()
                    img_url = str(((item.get("images") or {}).get("web") or {}).get("url") or "").strip()
                    if (
                        not raw_id.isdigit()
                        or raw_id in seen_ids
                        or not img_url.startswith("https://openaccess-cdn.clevelandart.org/")
                        or met.is_restricted_image_url(img_url)
                    ):
                        continue

                    title = met.clean_title(item.get("title"), fallback="")
                    if not title or GENERIC_TITLE_RE.search(title):
                        continue
                    haystack = " ".join([str(item.get("type") or ""), title])
                    if BLOAT_PATTERN.search(haystack):
                        continue

                    bucket = map_generic_department(
                        dept=str(item.get("department") or ""),
                        art_type=str(item.get("type") or ""),
                        medium=str(item.get("technique") or ""),
                        title=title,
                    )
                    if bucket is None:
                        continue

                    creators = item.get("creators") or []
                    artist_names: list[str] = []
                    for cr in creators:
                        if isinstance(cr, dict):
                            nm = str(cr.get("name") or "").strip()
                            if nm:
                                artist_names.append(nm)
                    artist_str = " | ".join(artist_names)
                    culture_raw = item.get("culture")
                    if isinstance(culture_raw, list):
                        culture_str = ", ".join(str(x).strip() for x in culture_raw if str(x).strip())
                    else:
                        culture_str = str(culture_raw or "")

                    seen_ids.add(raw_id)
                    is_hl = bool(artist_names) and bool(item.get("at_gallery"))
                    record = {
                        "id": f"cma:{raw_id}",
                        "museum": "cma",
                        "title": title,
                        "artist": met.clean_artist(artist_str, fallback="Unknown Artisan", limit=120),
                        "date": met.clean_str(item.get("creation_date"), fallback="Undated", limit=64),
                        "medium": met.clean_str(item.get("technique"), fallback="Mixed media", limit=140),
                        "culture": met.clean_str(culture_str, fallback="Unknown", limit=80),
                        "department": bucket,
                        "era": met.derive_era(
                            str(item.get("creation_date_earliest") or ""),
                            str(item.get("creation_date_latest") or ""),
                        ),
                        "image": img_url,
                        "url": met.clean_str(
                            item.get("url"),
                            fallback=f"https://www.clevelandart.org/art/{raw_id}",
                            limit=200,
                        ),
                        "isHighlight": is_hl,
                    }
                    tier = "highlight" if is_hl else "regular"
                    pools[bucket][tier].append(record)

                if len(items) < 1000:
                    break

    return sample_balanced_candidates(pools, target_cand, seed)


def _download_cached_file(url: str, dest: Path, label: str) -> Path:
    import httpx
    from tqdm import tqdm

    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[01_curate] Using cached {dest.name}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream(
        "GET",
        url,
        follow_redirects=True,
        timeout=120.0,
        headers={"User-Agent": met.BROWSER_USER_AGENT},
    ) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0) or None
        with tmp.open("wb") as fh, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=label,
            dynamic_ncols=True,
        ) as pbar:
            for chunk in resp.iter_bytes(chunk_size=512 * 1024):
                fh.write(chunk)
                pbar.update(len(chunk))
    tmp.replace(dest)
    return dest


def curate_nga(target_cand: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from tqdm import tqdm

    obj_csv = _download_cached_file(NGA_OBJECTS_URL, CURATE_OUT / "nga_objects.csv", "NGA objects")
    img_csv = _download_cached_file(NGA_IMAGES_URL, CURATE_OUT / "nga_published_images.csv", "NGA images")

    img_map: dict[str, str] = {}
    with img_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in tqdm(csv.DictReader(fh), desc="NGA images index", unit="row", dynamic_ncols=True):
            if (row.get("openaccess") or "").strip() != "1":
                continue
            if (row.get("viewtype") or "").strip().lower() != "primary":
                continue
            oid = (row.get("depictstmsobjectid") or "").strip()
            iiif = (row.get("iiifurl") or "").strip().rstrip("/")
            if oid.isdigit() and iiif.startswith("https://api.nga.gov/iiif/") and oid not in img_map:
                img_map[oid] = iiif

    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        dept: {"highlight": [], "regular": []} for dept in CURATOR_DEPARTMENTS
    }
    seen_ids: set[str] = set()

    with obj_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in tqdm(csv.DictReader(fh), desc="NGA curate", unit="row", dynamic_ncols=True):
            if (row.get("isvirtual") or "").strip() == "1":
                continue
            oid = (row.get("objectid") or "").strip()
            iiif = img_map.get(oid)
            if not oid or not iiif or oid in seen_ids:
                continue

            title = met.clean_title(row.get("title"), fallback="")
            if not title or GENERIC_TITLE_RE.search(title):
                continue

            cls = row.get("classification") or ""
            vcls = row.get("visualbrowserclassification") or ""
            subcls = row.get("subclassification") or ""
            medium = row.get("medium") or ""
            if BLOAT_PATTERN.search(f"{cls} {vcls} {subcls} {title}"):
                continue

            bucket = map_generic_department(
                dept=f"{cls} {subcls}",
                cls=f"{cls} {vcls}",
                medium=medium,
                title=title,
            )
            if bucket is None:
                continue

            seen_ids.add(oid)
            artist_raw = row.get("attribution") or row.get("attributioninverted") or ""
            is_hl = bool(artist_raw.strip()) and "anonymous" not in artist_raw.lower()
            record = {
                "id": f"nga:{oid}",
                "museum": "nga",
                "title": title,
                "artist": met.clean_artist(artist_raw, fallback="Unknown Artisan", limit=120),
                "date": met.clean_str(row.get("displaydate"), fallback="Undated", limit=64),
                "medium": met.clean_str(medium, fallback="Mixed media", limit=140),
                "culture": "Unknown",
                "department": bucket,
                "era": met.derive_era(row.get("beginyear") or "", row.get("endyear") or ""),
                "image": f"{iiif}/full/!600,600/0/default.jpg",
                "url": f"https://www.nga.gov/collection/art-object-page.{oid}.html",
                "isHighlight": is_hl,
            }
            tier = "highlight" if is_hl else "regular"
            pools[bucket][tier].append(record)

    return sample_balanced_candidates(pools, target_cand, seed)


def run_stage_curate(args: argparse.Namespace) -> None:
    CURATE_OUT.mkdir(parents=True, exist_ok=True)
    target_cand = math.ceil(args.per_museum * 1.45)

    adapters = {
        "aic": curate_aic,
        "cma": curate_cma,
        "nga": curate_nga,
    }
    selected_museums = [m for m in NEW_MUSEUMS if m in args.museums]

    summary_lines: list[str] = []
    for slug in selected_museums:
        records, counts = adapters[slug](target_cand, args.seed)
        out_path = CURATE_OUT / f"{slug}_manifest.jsonl"
        with out_path.open("w", encoding="utf-8", newline="\n") as out:
            for item in records:
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[01_curate] {slug}: wrote {len(records):,} candidates to {out_path.name} ({counts})")
        summary_lines.append(f"- {slug}: {len(records)} candidates ({counts})")
        if len(records) < min(args.per_museum, 50):
            raise RuntimeError(f"Curate produced too few candidates for {slug}: {len(records)}")

    met.write_check(
        CURATE_OUT / "museums_check.md",
        True,
        f"curated {', '.join(selected_museums)} candidates",
        summary_lines,
    )


# ============================================================================
# STAGE 02: ACQUIRE THUMBNAILS & WHITE-AWARE PALETTES
# ============================================================================
async def acquire_museum_async(
    slug: str,
    candidates: list[dict[str, Any]],
    target: int,
    concurrency: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    import httpx
    from tqdm import tqdm

    thumbs_dir = ACQUIRE_OUT / f"thumbs_{slug}"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter[str] = Counter()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for item in candidates:
        queue.put_nowait(item)

    results: list[dict[str, Any]] = []
    results_lock = asyncio.Lock()
    decode_pool = ThreadPoolExecutor(max_workers=8)
    stop_event = asyncio.Event()

    headers = {
        "User-Agent": met.BROWSER_USER_AGENT,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    async with httpx.AsyncClient(
        timeout=25.0,
        follow_redirects=True,
        headers=headers,
        limits=httpx.Limits(max_connections=max(concurrency * 2, 48), max_keepalive_connections=concurrency),
    ) as client:
        pbar = tqdm(total=target, desc=f"02_acquire ({slug})", unit="art", dynamic_ncols=True)

        async def worker() -> None:
            loop = asyncio.get_running_loop()
            while not stop_event.is_set():
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return

                try:
                    raw_id = str(item["id"]).split(":", 1)[-1]
                    image_url = str(item["image"])
                    thumb_path = thumbs_dir / f"{raw_id}.jpg"

                    if not thumb_path.is_file() or thumb_path.stat().st_size == 0:
                        req_headers: dict[str, str] = {}
                        if "artic.edu" in image_url:
                            req_headers["Referer"] = "https://www.artic.edu/"
                        downloaded = False
                        for attempt in range(3):
                            if stop_event.is_set():
                                break
                            try:
                                resp = await client.get(image_url, headers=req_headers)
                                if (
                                    resp.status_code == 200
                                    and resp.content
                                    and (resp.headers.get("Content-Type") or "").lower().startswith("image/")
                                ):
                                    thumb_path.write_bytes(resp.content)
                                    downloaded = True
                                    break
                                if resp.status_code in (403, 404):
                                    stats["skipped_http"] += 1
                                    break
                                await asyncio.sleep(0.35 * (2**attempt))
                            except Exception:
                                await asyncio.sleep(0.35 * (2**attempt))
                        else:
                            stats["skipped_err"] += 1

                        if not downloaded:
                            continue

                    try:
                        is_rest = await loop.run_in_executor(
                            decode_pool, met.is_restricted_placeholder_image, thumb_path
                        )
                        if is_rest:
                            thumb_path.unlink(missing_ok=True)
                            stats["skipped_restricted"] += 1
                            continue
                        aspect_ratio, palette = await loop.run_in_executor(
                            decode_pool, met.extract_palette_and_ratio, thumb_path
                        )
                    except Exception:
                        thumb_path.unlink(missing_ok=True)
                        stats["skipped_corrupt"] += 1
                        continue

                    async with results_lock:
                        if len(results) >= target:
                            stop_event.set()
                            continue
                        enriched = {
                            **item,
                            "aspectRatio": aspect_ratio,
                            "palette": palette,
                            "thumbPath": str(thumb_path.relative_to(ROOT).as_posix()),
                        }
                        results.append(enriched)
                        stats["acquired"] += 1
                        pbar.update(1)
                        if len(results) >= target:
                            stop_event.set()
                finally:
                    queue.task_done()

        try:
            workers = [asyncio.create_task(worker()) for _ in range(max(1, concurrency))]
            await asyncio.gather(*workers)
        finally:
            pbar.close()
            decode_pool.shutdown(wait=False)

    return results, dict(stats)


def run_stage_acquire(args: argparse.Namespace) -> None:
    met.ensure_passed(CURATE_OUT / "museums_check.md", "01_curate")
    ACQUIRE_OUT.mkdir(parents=True, exist_ok=True)
    selected_museums = [m for m in NEW_MUSEUMS if m in args.museums]

    details: list[str] = []
    for slug in selected_museums:
        manifest_path = CURATE_OUT / f"{slug}_manifest.jsonl"
        candidates = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        results, stats = asyncio.run(
            acquire_museum_async(
                slug=slug,
                candidates=candidates,
                target=args.per_museum,
                concurrency=args.concurrency,
            )
        )
        cat_path = ACQUIRE_OUT / f"{slug}_catalog.jsonl"
        with cat_path.open("w", encoding="utf-8", newline="\n") as out:
            for item in results:
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[02_acquire] {slug}: acquired {len(results):,} artworks ({stats})")
        details.append(f"- {slug}: {len(results)} works ({json.dumps(stats)})")
        if len(results) == 0:
            raise RuntimeError(f"Acquire returned 0 works for {slug}")

    met.write_check(
        ACQUIRE_OUT / "museums_check.md",
        True,
        f"acquired {', '.join(selected_museums)} images & palettes",
        details,
    )


# ============================================================================
# STAGE 03: UNIFIED EMBEDDING, INT4-ROW QUANTIZATION & SHARDING
# ============================================================================
def _load_or_recover_met_raw() -> tuple[Any, list[dict[str, Any]]]:
    import numpy as np

    raw_npy = EMBED_OUT / "raw_met.npy"
    raw_meta = EMBED_OUT / "raw_met_meta.json"
    if raw_npy.is_file() and raw_meta.is_file():
        arr = np.load(raw_npy)
        records = json.loads(raw_meta.read_text(encoding="utf-8"))
        if len(arr) == len(records) and len(records) > 0:
            print(f"[03_embed] Loaded cached raw Met unit vectors: {len(records):,}")
            return arr.astype(np.float32), records

    source_dir = (
        PUBLISH_DIR
        if (PUBLISH_DIR / "embeddings.bin").is_file() and (PUBLISH_DIR / "mean_vector.json").is_file()
        else EMBED_OUT
    )
    mean_payload = json.loads((source_dir / "mean_vector.json").read_text(encoding="utf-8"))
    metadata_in = decode_metadata_payload(
        json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    )
    q8 = np.frombuffer((source_dir / "embeddings.bin").read_bytes(), dtype=np.int8).reshape(
        -1, VECTOR_DIM
    )
    if len(q8) != len(metadata_in):
        raise RuntimeError(f"Met length mismatch: {len(q8)} vs {len(metadata_in)}")

    mu = np.array(mean_payload["mean"], dtype=np.float32)
    quant_scale = float(mean_payload["quantScale"])
    E = l2_normalize_np(q8.astype(np.float32) * (quant_scale / 127.0))

    # Exact algebraic inverse of u -> l2_normalize(u - mu): u = mu + s * e
    mu_norm_sq = float(np.dot(mu, mu))
    dot_me = E @ mu
    disc = np.maximum(0.0, dot_me * dot_me + (1.0 - mu_norm_sq))
    s = -dot_me + np.sqrt(disc)
    raw_met = l2_normalize_np(mu[None, :] + s[:, None] * E).astype(np.float32)

    records_out = [{**rec, "museum": "met"} for rec in metadata_in]
    EMBED_OUT.mkdir(parents=True, exist_ok=True)
    np.save(raw_npy, raw_met)
    raw_meta.write_text(json.dumps(records_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[03_embed] Recovered {len(records_out):,} raw Met vectors into raw_met.npy")
    return raw_met, records_out


def _embed_or_load_museum_raw(
    slug: str,
    processor: Any,
    model: Any,
    device: str,
    batch_size: int,
    force: bool = False,
) -> tuple[Any, list[dict[str, Any]]]:
    import numpy as np
    import torch
    from tqdm import tqdm

    cat_path = ACQUIRE_OUT / f"{slug}_catalog.jsonl"
    records = [
        json.loads(line)
        for line in cat_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_npy = EMBED_OUT / f"raw_{slug}.npy"
    raw_meta = EMBED_OUT / f"raw_{slug}_meta.json"

    if not force and raw_npy.is_file() and raw_meta.is_file():
        arr = np.load(raw_npy)
        cached_recs = json.loads(raw_meta.read_text(encoding="utf-8"))
        if len(arr) == len(cached_recs) == len(records) and len(records) > 0:
            print(f"[03_embed] Loaded cached raw {slug} vectors: {len(cached_recs):,}")
            return arr.astype(np.float32), cached_recs

    def open_item(item: dict[str, Any]) -> tuple[dict[str, Any], Any] | None:
        try:
            return item, met._load_rgb_image(ROOT / item["thumbPath"])
        except Exception:
            return None

    raw_embeddings: list[Any] = []
    valid_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as io_pool, torch.inference_mode(), tqdm(
        total=len(records), desc=f"03_embed ({slug})", unit="img", dynamic_ncols=True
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

    unit_matrix = l2_normalize_np(np.vstack(raw_embeddings)).astype(np.float32)
    EMBED_OUT.mkdir(parents=True, exist_ok=True)
    np.save(raw_npy, unit_matrix)
    raw_meta.write_text(json.dumps(valid_records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[03_embed] Embedded {len(valid_records):,} {slug} artworks")
    return unit_matrix, valid_records


def dedupe_museum_records(
    raw_unit: Any,
    records: list[dict[str, Any]],
    similarity_threshold: float = 0.93,
    max_title_repeats: int = 3,
) -> tuple[Any, list[dict[str, Any]]]:
    import numpy as np

    order = sorted(
        range(len(records)),
        key=lambda i: 0 if records[i].get("artist", "Unknown Artisan") != "Unknown Artisan" else 1,
    )
    title_counts: Counter[str] = Counter()
    step1: list[int] = []
    for i in order:
        t_norm = str(records[i].get("title") or "").strip().lower()
        if not t_norm or GENERIC_TITLE_RE.search(t_norm):
            continue
        if title_counts[t_norm] >= max_title_repeats:
            continue
        title_counts[t_norm] += 1
        step1.append(i)

    qu = raw_unit[step1]
    dup = np.zeros(len(step1), dtype=bool)
    kept_indices: list[int] = []
    for start in range(0, len(qu), 1000):
        end = min(len(qu), start + 1000)
        sims = qu[start:end] @ qu.T
        for local_i in range(end - start):
            gi = start + local_i
            if dup[gi]:
                continue
            kept_indices.append(step1[gi])
            later = np.where(sims[local_i, gi + 1 :] > similarity_threshold)[0] + (gi + 1)
            if len(later) > 0:
                dup[later] = True

    kept_indices.sort()
    return raw_unit[kept_indices], [records[i] for i in kept_indices]


def pack_int4_row(centered_unit: Any) -> tuple[bytes, Any]:
    import numpy as np

    row_scales = np.maximum(np.max(np.abs(centered_unit), axis=1), 1e-6).astype("<f4")
    q = np.clip(np.rint((centered_unit / row_scales[:, None]) * 7.0), -7, 7).astype(np.int8)
    packed = (((q[:, 0::2] + 8).astype(np.uint8) << 4) | (q[:, 1::2] + 8).astype(np.uint8))
    blob = row_scales.tobytes(order="C") + packed.tobytes(order="C")
    deq = q.astype(np.float32) * (row_scales[:, None] / 7.0)
    return blob, deq


def encode_compact_metadata_v3(slug: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    spec = MUSEUM_SPECS[slug]
    img_prefix = spec["imgPrefix"]
    img_suffix = spec["imgSuffix"]
    url_prefix = spec["urlPrefix"]
    url_suffix = spec["urlSuffix"]

    depts = list(dict.fromkeys([*CURATOR_DEPARTMENTS, *(r["department"] for r in records)]))
    dept_idx = {d: i for i, d in enumerate(depts)}
    eras = list(dict.fromkeys(r["era"] for r in records))
    era_idx = {e: i for i, e in enumerate(eras)}

    rows: list[list[Any]] = []
    for r in records:
        full_id = str(r["id"])
        raw_id = full_id.split(":", 1)[-1]
        img = str(r["image"])
        if img.startswith(img_prefix) and (not img_suffix or img.endswith(img_suffix)):
            img_rel = img[len(img_prefix) : len(img) - len(img_suffix) if img_suffix else None]
        else:
            img_rel = img

        palette_hex = "".join(
            (h.lstrip("#").upper() + "000000")[:6] for h in (r.get("palette") or [])[:5]
        ).ljust(30, "0")

        row: list[Any] = [
            full_id,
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
        default_url = f"{url_prefix}{raw_id}{url_suffix}"
        if r.get("url") and r["url"] != default_url:
            row.append(r["url"])
        rows.append(row)

    payload: dict[str, Any] = {
        "v": 3,
        "museum": slug,
        "museumName": spec["name"],
        "imgPrefix": img_prefix,
        "urlPrefix": url_prefix,
        "depts": depts,
        "eras": eras,
        "rows": rows,
    }
    if img_suffix:
        payload["imgSuffix"] = img_suffix
    if url_suffix:
        payload["urlSuffix"] = url_suffix
    return payload


def build_samples_bundle_sharded(
    deq_matrix: Any,
    all_records: list[dict[str, Any]],
    mean_vec: Any,
    processor: Any,
    model: Any,
    device: str,
) -> dict[str, Any]:
    import numpy as np
    import torch

    manifest = load_samples_manifest()
    sample_specs = manifest["samples"]
    vibe_presets_list: list[str] = manifest["vibePresets"]

    sample_pil = []
    sample_ratios: list[float] = []
    sample_palettes: list[list[str]] = []
    for spec in sample_specs:
        img_path = WEB_PUBLIC_DIR / spec["image"].lstrip("/")
        ratio, pal = met.extract_palette_and_ratio(img_path)
        sample_ratios.append(ratio)
        sample_palettes.append(pal)
        sample_pil.append(met._load_rgb_image(img_path))

    with torch.inference_mode():
        sample_img_inputs = processor(images=sample_pil, return_tensors="pt").to(device)
        sample_img_feats = extract_feature_tensor(model.get_image_features(**sample_img_inputs))
        sample_img_raw = sample_img_feats.detach().cpu().numpy().astype(np.float32)

        vibe_text_inputs = processor(
            text=vibe_presets_list, padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        vibe_text_feats = extract_feature_tensor(model.get_text_features(**vibe_text_inputs))
        vibe_text_raw = vibe_text_feats.detach().cpu().numpy().astype(np.float32)

    sample_centered = l2_normalize_np(l2_normalize_np(sample_img_raw) - mean_vec)
    vibe_unit = l2_normalize_np(vibe_text_raw)

    samples_out: list[dict[str, Any]] = []
    for s_idx, spec in enumerate(sample_specs):
        q = sample_centered[s_idx]
        scores = deq_matrix @ q
        top_40 = np.argsort(-scores)[:40]

        reranked: list[dict[str, Any]] = []
        for row_idx in top_40.tolist():
            rec = all_records[row_idx]
            clip_score = float(scores[row_idx])
            harmony = met.compute_palette_harmony(sample_palettes[s_idx], rec["palette"])
            aspect = met.compute_aspect_match(sample_ratios[s_idx], rec["aspectRatio"])
            final_score = 0.80 * clip_score + 0.15 * harmony + 0.05 * aspect
            reranked.append({
                **rec,
                "index": row_idx,
                "clipScore": round(clip_score, 6),
                "score": round(final_score, 6),
                "matchPercent": met.calibrate_match_percent(final_score, "photo"),
            })
        reranked.sort(key=lambda item: item["score"], reverse=True)
        samples_out.append({
            "id": spec["id"],
            "label": spec["label"],
            "image": spec["image"],
            "vibePrompt": spec["vibePrompt"],
            "palette": sample_palettes[s_idx],
            "aspectRatio": sample_ratios[s_idx],
            "queryVectorB64": met.encode_vec_f32_b64(q),
            "matches": reranked,
        })

    vibe_presets_out: dict[str, list[dict[str, Any]]] = {}
    vibe_preset_vectors_out: dict[str, str] = {}
    for v_idx, prompt in enumerate(vibe_presets_list):
        q = vibe_unit[v_idx]
        scores = deq_matrix @ q
        top_40 = np.argsort(-scores)[:40]
        clip_vals = [float(scores[i]) for i in top_40.tolist()]
        min_c, max_c = min(clip_vals), max(clip_vals)
        denom = max(max_c - min_c, 0.06)

        reranked = []
        for row_idx in top_40.tolist():
            rec = all_records[row_idx]
            clip_score = float(scores[row_idx])
            clip_norm = max(0.0, 1.0 - (max_c - clip_score) / denom)
            meta_boost = met.compute_vibe_metadata_boost(prompt, rec)
            final_score = 0.82 * clip_norm + 0.18 * meta_boost
            reranked.append({
                **rec,
                "index": row_idx,
                "clipScore": round(clip_score, 6),
                "score": round(final_score, 6),
                "matchPercent": met.calibrate_match_percent(final_score, "vibe"),
            })
        reranked.sort(key=lambda item: item["score"], reverse=True)
        norm_prompt = prompt.strip().lower()
        vibe_presets_out[norm_prompt] = reranked
        vibe_preset_vectors_out[norm_prompt] = met.encode_vec_f32_b64(q)

    return {
        "samples": samples_out,
        "vibePresets": vibe_presets_out,
        "vibePresetVectors": vibe_preset_vectors_out,
    }


def run_stage_embed(args: argparse.Namespace) -> None:
    import numpy as np
    from transformers import CLIPModel, CLIPProcessor

    selected_new = [m for m in NEW_MUSEUMS if m in args.museums]
    if selected_new:
        met.ensure_passed(ACQUIRE_OUT / "museums_check.md", "02_acquire")

    EMBED_OUT.mkdir(parents=True, exist_ok=True)
    raw_met, met_records = _load_or_recover_met_raw()

    device = resolve_torch_device(args.device)
    print(f"[03_embed] Loading {met.CLIP_MODEL_PY} on {device}...")
    processor = CLIPProcessor.from_pretrained(met.CLIP_MODEL_PY)
    model = CLIPModel.from_pretrained(met.CLIP_MODEL_PY).to(device)
    model.eval()

    museum_raw: dict[str, tuple[Any, list[dict[str, Any]]]] = {
        "met": (raw_met, met_records),
    }
    for slug in selected_new:
        raw_u, recs = _embed_or_load_museum_raw(
            slug=slug,
            processor=processor,
            model=model,
            device=device,
            batch_size=max(1, args.batch_size),
            force=args.force_embed,
        )
        dedup_u, dedup_recs = dedupe_museum_records(raw_u, recs)
        museum_raw[slug] = (dedup_u, dedup_recs)
        print(f"[03_embed] {slug}: polished {len(recs):,} -> {len(dedup_recs):,} works")

    active_slugs = ["met", *selected_new]
    all_raw_units = np.vstack([museum_raw[s][0] for s in active_slugs]).astype(np.float32)
    mean_vec = all_raw_units.mean(axis=0).astype(np.float32)

    all_centered_list: list[Any] = []
    all_deq_list: list[Any] = []
    all_records: list[dict[str, Any]] = []
    shard_descriptors: list[dict[str, Any]] = []
    emitted_files: list[str] = ["manifest.json", "samples.json"]
    offset = 0

    for slug in active_slugs:
        raw_u, recs = museum_raw[slug]
        centered = l2_normalize_np(raw_u - mean_vec).astype(np.float32)
        blob, deq = pack_int4_row(centered)
        spec = MUSEUM_SPECS[slug]

        clean_recs = [
            {
                "id": str(r["id"]),
                "museum": slug,
                "museumName": spec["name"],
                "title": met.clean_title(r.get("title"), fallback="Untitled"),
                "artist": met.clean_artist(r.get("artist"), fallback="Unknown Artisan", limit=120),
                "date": met.clean_str(r.get("date"), fallback="Undated", limit=64),
                "medium": met.clean_str(r.get("medium"), fallback="Mixed media", limit=140),
                "culture": met.clean_str(r.get("culture"), fallback="Unknown", limit=80),
                "department": r["department"],
                "era": r["era"],
                "image": r["image"],
                "url": r["url"],
                "aspectRatio": r["aspectRatio"],
                "palette": r["palette"],
            }
            for r in recs
        ]

        emb_name = f"embeddings-{slug}.bin"
        meta_name = f"metadata-{slug}.json"
        (EMBED_OUT / emb_name).write_bytes(blob)
        meta_payload = encode_compact_metadata_v3(slug, clean_recs)
        (EMBED_OUT / meta_name).write_text(
            json.dumps(meta_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        emitted_files.extend([emb_name, meta_name])

        emb_bytes = (EMBED_OUT / emb_name).stat().st_size
        meta_bytes = (EMBED_OUT / meta_name).stat().st_size
        if max(emb_bytes, meta_bytes) >= PAGES_MAX_FILE_BYTES:
            raise RuntimeError(f"Shard {slug} exceeds Cloudflare Pages 25 MiB limit")

        shard_descriptors.append({
            "slug": slug,
            "name": spec["name"],
            "shortName": spec["shortName"],
            "linkLabel": spec["linkLabel"],
            "count": len(clean_recs),
            "offset": offset,
            "embeddingsFile": emb_name,
            "metadataFile": meta_name,
            "embeddingsBytes": emb_bytes,
            "metadataBytes": meta_bytes,
        })
        offset += len(clean_recs)
        all_centered_list.append(centered)
        all_deq_list.append(deq)
        all_records.extend(clean_recs)

    all_centered = np.vstack(all_centered_list)
    all_deq = np.vstack(all_deq_list)
    total_count = len(all_records)

    rng = np.random.default_rng(args.seed)
    sample_n = min(400, total_count)
    idx_a = rng.integers(0, total_count, size=sample_n)
    idx_b = rng.integers(0, total_count, size=sample_n)
    exact_cos = np.sum(all_centered[idx_a] * all_centered[idx_b], axis=1)
    approx_cos = np.sum(all_centered[idx_a] * all_deq[idx_b], axis=1)
    mean_abs_err = float(np.mean(np.abs(exact_cos - approx_cos)))

    manifest_payload = {
        "v": 1,
        "model": met.CLIP_MODEL_WEB,
        "dimensions": VECTOR_DIM,
        "quantFormat": "int4-row",
        "totalCount": total_count,
        "mean": [round(float(x), 7) for x in mean_vec.tolist()],
        "museums": shard_descriptors,
    }
    (EMBED_OUT / "manifest.json").write_text(
        json.dumps(manifest_payload, separators=(",", ":")),
        encoding="utf-8",
    )

    samples_bundle = build_samples_bundle_sharded(
        deq_matrix=all_deq,
        all_records=all_records,
        mean_vec=mean_vec,
        processor=processor,
        model=model,
        device=device,
    )
    (EMBED_OUT / "samples.json").write_text(
        json.dumps(samples_bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    passed = (
        mean_abs_err < 0.015
        and total_count > 0
        and all(len(s["matches"]) > 0 for s in samples_bundle["samples"])
        and all(len(v) > 0 for v in samples_bundle["vibePresets"].values())
    )

    details = [
        f"- totalCount: {total_count}",
        f"- quantization MAE ({sample_n} pairs): {mean_abs_err:.6f}",
        *[
            f"- {d['slug']}: {d['count']} works, bin={d['embeddingsBytes'] / 1024:.1f}KB, meta={d['metadataBytes'] / 1024:.1f}KB"
            for d in shard_descriptors
        ],
    ]
    met.write_check(
        EMBED_OUT / "check.md",
        passed,
        f"embedded {total_count} works across {len(shard_descriptors)} museums (int4-row MAE={mean_abs_err:.5f})",
        details,
    )
    print(f"[03_embed] Wrote sharded bundle ({total_count:,} works, MAE={mean_abs_err:.5f})")
    if not passed:
        raise RuntimeError("Stage 03 sharded embed check failed; inspect stages/03_embed/output/check.md")

    if args.publish:
        PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
        for fname in emitted_files:
            shutil.copy2(EMBED_OUT / fname, PUBLISH_DIR / fname)
        for obsolete in ("embeddings.bin", "metadata.json", "mean_vector.json"):
            old_path = PUBLISH_DIR / obsolete
            if old_path.is_file():
                old_path.unlink()
        print(f"[03_embed] Published {len(emitted_files)} sharded assets to {PUBLISH_DIR}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Placard multi-museum open-access ingestion")
    parser.add_argument(
        "--stage",
        choices=("all", "curate", "acquire", "embed"),
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument(
        "--museums",
        nargs="+",
        choices=NEW_MUSEUMS,
        default=list(NEW_MUSEUMS),
        help="Additional open-access museums to include alongside The Met",
    )
    parser.add_argument(
        "--per-museum",
        type=int,
        default=2500,
        help="Target artworks per new museum (default: 2500)",
    )
    parser.add_argument("--concurrency", type=int, default=24, help="Async image workers (default: 24)")
    parser.add_argument("--batch-size", type=int, default=64, help="CLIP batch size (default: 64)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-embed", action="store_true", help="Recompute cached raw .npy vectors")
    parser.add_argument("--publish", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.stage in ("all", "curate"):
        run_stage_curate(args)
    if args.stage in ("all", "acquire"):
        run_stage_acquire(args)
    if args.stage in ("all", "embed"):
        run_stage_embed(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
