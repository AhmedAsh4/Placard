#!/usr/bin/env python3
"""Verify production dist/ bundle meets Cloudflare Pages limits & Placard invariants.

Run from workspace root:
    py -I _tools/verify_dist.py [DIST_DIR]
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_PAGES_FILE_BYTES = 25 * 1024 * 1024
VECTOR_DIM = 512
INT4_ROW_BYTES = 4 + VECTOR_DIM // 2


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    dist = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "dist"
    if not dist.is_dir():
        fail(f"dist directory not found: {dist}")

    # 1. File size limit (< 25 MiB per Cloudflare Pages file)
    files = [p for p in dist.rglob("*") if p.is_file()]
    if not files:
        fail(f"dist directory is empty: {dist}")

    oversized = [
        (p.relative_to(dist).as_posix(), p.stat().st_size)
        for p in files
        if p.stat().st_size >= MAX_PAGES_FILE_BYTES
    ]
    if oversized:
        fail(f"Cloudflare Pages 25 MiB limit exceeded: {oversized}")

    # 2. Required static files & routing isolation
    for rel in (
        "index.html",
        "privacy.html",
        "404.html",
        "og-image.png",
        "_routes.json",
        "_headers",
        "sw.js",
        "manifest.webmanifest",
        "icons/icon-192.png",
        "icons/icon-512.png",
        "data/manifest.json",
        "data/samples.json",
    ):
        if not (dist / rel).is_file():
            fail(f"Missing required dist asset: {rel}")

    index_html = (dist / "index.html").read_text(encoding="utf-8")
    if "og-image.png" not in index_html or 'property="og:image" content="https://placard.ahmedashraaff.dev/icons/icon-512.png"' in index_html:
        fail("dist/index.html missing og-image.png Open Graph metadata")

    sw_text = (dist / "sw.js").read_text(encoding="utf-8")
    if "__PLACARD_DATA_VERSION__" in sw_text:
        fail("dist/sw.js still contains unreplaced __PLACARD_DATA_VERSION__ placeholder")

    routes = json.loads((dist / "_routes.json").read_text(encoding="utf-8"))
    if routes.get("include") != ["/api/img"] or routes.get("exclude") != []:
        fail(f"Unexpected _routes.json routing: {routes}")

    headers_text = (dist / "_headers").read_text(encoding="utf-8")
    if (
        "Cross-Origin-Opener-Policy: same-origin" not in headers_text
        or "Cross-Origin-Embedder-Policy: credentialless" not in headers_text
    ):
        fail("dist/_headers missing COOP/COEP headers for multi-threaded SIMD WASM")

    # 3. Sharded int4-row index & metadata 1:1 parity
    manifest = json.loads((dist / "data/manifest.json").read_text(encoding="utf-8"))
    if manifest.get("v") != 1 or manifest.get("quantFormat") != "int4-row":
        fail(f"Unexpected manifest.json header: {manifest.get('v')} / {manifest.get('quantFormat')}")
    if len(manifest.get("mean", [])) != VECTOR_DIM:
        fail(f"manifest.json mean length != {VECTOR_DIM}")

    museums = manifest.get("museums", [])
    if not museums:
        fail("manifest.json has no museum shards")

    total_count = int(manifest.get("totalCount", -1))
    running_offset = 0
    for shard in museums:
        slug = shard.get("slug")
        shard_count = int(shard.get("count", -1))
        shard_offset = int(shard.get("offset", -1))
        emb_file = shard.get("embeddingsFile", "")
        meta_file = shard.get("metadataFile", "")

        if shard_offset != running_offset:
            fail(f"Shard {slug} offset ({shard_offset}) != expected ({running_offset})")
        if not (dist / "data" / emb_file).is_file() or not (dist / "data" / meta_file).is_file():
            fail(f"Missing shard files for {slug}: {emb_file}, {meta_file}")

        bin_bytes = (dist / "data" / emb_file).stat().st_size
        expected_bytes = shard_count * INT4_ROW_BYTES
        if bin_bytes != expected_bytes:
            fail(f"{emb_file} size ({bin_bytes}) != {shard_count} * {INT4_ROW_BYTES}")

        raw_meta = json.loads((dist / "data" / meta_file).read_text(encoding="utf-8"))
        if isinstance(raw_meta, dict) and raw_meta.get("v") in (2, 3):
            meta_rows = raw_meta.get("rows", [])
        elif isinstance(raw_meta, list):
            meta_rows = raw_meta
        else:
            fail(f"{meta_file} has unsupported format")

        if len(meta_rows) != shard_count:
            fail(f"{meta_file} row count ({len(meta_rows)}) != shard count ({shard_count})")

        running_offset += shard_count

    if total_count != running_offset:
        fail(f"manifest.json totalCount ({total_count}) != sum of shards ({running_offset})")

    # 4. Sample images referenced by samples.json exist in dist/
    samples_data = json.loads((dist / "data/samples.json").read_text(encoding="utf-8"))
    samples = samples_data if isinstance(samples_data, list) else samples_data.get("samples", [])
    if len(samples) < 4:
        fail(f"Expected at least 4 samples in dist/data/samples.json, found {len(samples)}")

    for s in samples:
        img_rel = str(s.get("image", "")).lstrip("/")
        if not img_rel or not (dist / img_rel).is_file():
            fail(f"Sample '{s.get('id')}' references missing file in dist/: {img_rel}")
        if total_count > 0 and not s.get("matches"):
            fail(f"Sample '{s.get('id')}' has empty matches while index count={total_count}")
        if total_count > 0:
            vec_b64 = s.get("queryVectorB64")
            if not isinstance(vec_b64, str) or len(base64.b64decode(vec_b64)) != VECTOR_DIM * 4:
                fail(f"Sample '{s.get('id')}' missing valid 512d queryVectorB64")

    if isinstance(samples_data, dict) and total_count > 0:
        vibe_presets = samples_data.get("vibePresets", {})
        if not vibe_presets or any(not v for v in vibe_presets.values()):
            fail("dist/data/samples.json vibePresets missing or empty while index is populated")

    max_file = max(files, key=lambda p: p.stat().st_size)
    print(
        f"PASS: {len(files)} dist files verified (<25 MiB max={max_file.relative_to(dist).as_posix()} "
        f"{max_file.stat().st_size} bytes), index={total_count} works across {len(museums)} museums, "
        f"{len(samples)} sample photos"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
