# 01_curate - filter Met Open Access CSV

One job: filter The Met Open Access CSV to ~10,000 public-domain works balanced across the 5 Curator departments without coin or fragment bloat.

## Inputs
- Working (downloaded if absent): `output/MetObjects.csv`
- Reference (every run): `../../_shared/collection-schema.md`

Do NOT load: `02_acquire` or `03_embed` outputs, `web/` source files.

## Process
1. Run `py -I scripts/ingest_met.py --stage curate` from workspace root.
2. Filter strictly `Is Public Domain == True` and map into `Paintings`, `Sculpture`, `Photography`, `Ancient`, and `Armor & Objects`.
3. Exclude coins, medals, tokens, and fragments; sample balanced counts (with buffer for missing Met API images) and derive coarse `era`.

## Outputs
- `manifest.jsonl` -> `output/`
- `curation-report.md` -> `output/`
- `check.md` -> `output/`

## Check
Script writes `output/check.md` (`pass` / `fail: <why>`) confirming 100% `isPublicDomain`, 0 duplicate IDs, and balanced bucket quotas; a person inspects `curation-report.md` before Stage 02 downloads API records.
