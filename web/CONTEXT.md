# web - Vite + TypeScript client SPA

One job: render the zero-clutter archival gallery UI, run Transformers.js CLIP + `Int8Array` search in a Web Worker, rerank locally, and export 4:5 Canvas PNG placards.

## Inputs
- Reference (every run): `../_shared/design-system.md`
- Reference (every run): `../_shared/model-contract.md`
- Reference (every run): `../_shared/client-architecture.md`
- Reference (every run): `../_shared/samples-manifest.json`
- Reference (every run): `../_shared/reference/placard-mockup.html`

Do NOT load: `stages/` working outputs or `scripts/`.

## Process
1. Keep UI colors, typography, zero-clutter layout, and flows faithful to `_shared/design-system.md`.
2. Keep all CLIP inference, mean-centering, `Int8Array` scan, department filtering, and Walk the Gallery inside `src/workers/clip.worker.ts` and `src/lib/`.
3. Use `/api/img?url=...` for Art Institute images in the UI (their CDN requires a museum-origin Referer), and for museum images during PNG/contact-sheet export.

## Outputs
- Built static bundle in `../dist/` via `npm run build`

## Check
Run `npm run check` from workspace root (`typecheck`, `test`, `check:links`, `build`, `check:dist`); all checks must exit `0`.
