# Placard

100% client-side visual art twin & museum explorer matching user photos or mood queries against 14,751 CC0 works from four museums (The Met, Art Institute of Chicago, Cleveland Museum of Art, National Gallery of Art) via in-browser CLIP and a static per-row `int4` index (3.8 MB, one shard per museum) served by a Cloudflare Worker with static assets ($0, zero Vectorize/R2/AI quota).

## Where things live

| Folder | What it holds |
|---|---|
| `_shared/` | Factory: locked design tokens, collection schema, CLIP/`int4`/reranker contracts, client architecture, prototype |
| `stages/` | Repeatable 3-step offline index pipeline (`01_curate` -> `02_acquire` -> `03_embed`) |
| `scripts/` | Python offline CLIs: `ingest_met.py` (Met + shared math), `ingest_museums.py` (AIC, CMA, NGA + `int4` sharding), `eval_retrieval.py` (match-quality check) |
| `functions/` | Worker entry (`worker.ts`) and `api/img.ts` image proxy, used for exports and for Art Institute images over plain HTTP |
| `web/` | Vite + TypeScript client SPA (Transformers.js CLIP worker, CIELAB rerank, 4:5 Canvas export) |
| `_tools/` | ICM scripts (`links.py` checks links/inputs; `index.py` builds folder indexes) |

## Route by what just happened

| If | Go to | Then stop at |
|---|---|---|
| reading full pipeline & app overview | [CONTEXT.md](CONTEXT.md) | 1-screen orientation |
| changing frontend UI, CLIP worker, or export | [web/CONTEXT.md](web/CONTEXT.md) | `npm run typecheck` & `npm run build` |
| changing the museum image proxy | [functions/CONTEXT.md](functions/CONTEXT.md) | `npm run typecheck` & `npm test` |
| building or running offline ingestion | [scripts/CONTEXT.md](scripts/CONTEXT.md) | `stages/01_curate`..`03_embed` checks |
| running stage 01 / 02 / 03 manually | [01_curate](stages/01_curate/CONTEXT.md) | each stage's `output/check.md` |
| verifying workspace links & contracts | `py -I _tools/links.py` | `0 broken` |

## The one rule

Nothing moves to the next stage until the last one's check passes.
