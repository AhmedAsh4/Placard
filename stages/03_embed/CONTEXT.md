# 03_embed - compute mean-centered int8 bundle

One job: compute 512d CLIP embeddings, mean-center, quantize to `int8`, build `samples.json`, and publish static files to `web/public/data/`.

## Inputs
- Working (this run): `../02_acquire/output/catalog.jsonl`
- Reference (every run): `../../_shared/model-contract.md`
- Reference (every run): `../../_shared/collection-schema.md`
- Reference (every run): `../../_shared/samples-manifest.json`

Do NOT load: `functions/` or `web/src/` runtime files.

## Process
1. Confirm `../02_acquire/output/check.md` starts with `pass`.
2. Run `py -I scripts/ingest_met.py --stage embed` from workspace root using `openai/clip-vit-base-patch32` (1:1 parity with `Xenova/clip-vit-base-patch32`).
3. Mean-center and L2-normalize all vectors, quantize symmetrically to `Int8Array` (`embeddings.bin`), emit aligned `metadata.json`, `mean_vector.json`, and precomputed `samples.json`, then copy to `web/public/data/`.

## Outputs
- `embeddings.bin` -> `output/`
- `metadata.json` -> `output/`
- `mean_vector.json` -> `output/`
- `samples.json` -> `output/`
- `eval-report.md` -> `output/`
- `check.md` -> `output/`

## Check
Script writes `output/check.md` (`pass` / `fail: <why>`) verifying `embeddings.bin` byte size (`N * 512` bytes, `< 25 MiB`), quantization cosine fidelity (`mean_abs_error < 0.01`), 1:1 row alignment with `metadata.json`, and non-empty `samples.json` matches.
