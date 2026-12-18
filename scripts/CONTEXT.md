# scripts - offline Met Open Access ingestion

One job: drive Stages `01_curate` -> `02_acquire` -> `03_embed` via `ingest_met.py` to produce the static `int8` bundle for Cloudflare Pages.

## Inputs
- Reference (every run): `../_shared/collection-schema.md`
- Reference (every run): `../_shared/model-contract.md`
- Reference (every run): `../_shared/samples-manifest.json`

Do NOT load: `web/src/` or `functions/` code.

## Process
1. Install Python dependencies from `scripts/requirements.txt`.
2. Run `py -I scripts/ingest_met.py --stage all --target 10000` (or run individual stages `curate`, `acquire`, `embed`).
3. Publish generated artifacts (`embeddings.bin`, `metadata.json`, `mean_vector.json`, `samples.json`) to `web/public/data/`.

## Outputs
- Stage artifacts in `../stages/01_curate/output/`, `../stages/02_acquire/output/`, and `../stages/03_embed/output/`
- Published static assets in `../web/public/data/`

## Check
Every stage's `output/check.md` starts with `pass`, `py -m py_compile scripts/ingest_met.py` exits `0`, and `npm run build` bundles `dist/data/`.
