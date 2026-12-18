# 02_acquire - resolve Met CDN images and palettes

One job: resolve `primaryImageSmall` URLs from The Met's `metmuseum/openaccess` `source/metadata_just_images.csv.gz` dataset on HuggingFace (bypassing Met REST API WAF throttling), download thumbnails from `images.metmuseum.org`, and compute `aspectRatio` and 5-hex dominant palettes.

## Inputs
- Working (this run): `../01_curate/output/manifest.jsonl`
- Reference (every run): `../../_shared/collection-schema.md`

Do NOT load: `web/` source files or `03_embed` outputs.

## Process
1. Confirm `../01_curate/output/check.md` starts with `pass`.
2. Run `py -I scripts/ingest_met.py --stage acquire` from workspace root (indexes `objectID -> primaryImageSmall` to `output/hf_image_urls.json`, then streams CDN thumbnails via `asyncio.Queue`).
3. Skip 404s or corrupt images, extract `aspectRatio` and 5 dark-to-light `#RRGGBB` hex colors, and cap at `--target` balanced artworks.

## Outputs
- `hf_image_urls.json` -> `output/`
- `catalog.jsonl` -> `output/`
- `thumbs/` -> `output/` (local processing cache for Stage 03; gitignored before deploy)
- `acquire-report.md` -> `output/`
- `check.md` -> `output/`

## Check
Script writes `output/check.md` (`pass` / `fail: <why>`) verifying 0 corrupt thumbnails, valid `https://images.metmuseum.org/` URLs, positive `aspectRatio`, and valid 5-hex `palette` arrays.
