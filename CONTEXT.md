# Placard: Static Cloudflare Workers Architecture & Pipeline

One-line flow: Curate CC0 works from four museums (The Met, Art Institute of Chicago, Cleveland Museum of Art, National Gallery of Art; 14,751 published) -> verify museum CDN images & extract 5-hex palettes -> mean-center against one shared mean & quantize 512d CLIP vectors to per-row `int4` (3.8 MB, one shard per museum) -> serve the static bundle from a Cloudflare Worker with static assets, with in-browser search + one `/api/img` image proxy.

## Offline Pipeline (`stages/` & `scripts/`)

| Stage | Job | Contract |
|---|---|---|
| `01_curate` | Build balanced CC0 candidate lists per museum (Met CSV, AIC, CMA and NGA open data) | [stages/01_curate/CONTEXT.md](stages/01_curate/CONTEXT.md) |
| `02_acquire` | Verify each museum's images + extract `aspectRatio` & 5-hex palettes | [stages/02_acquire/CONTEXT.md](stages/02_acquire/CONTEXT.md) |
| `03_embed` | Mean-center 512d CLIP embeddings, quantize per-row `int4`, emit per-museum shards | [stages/03_embed/CONTEXT.md](stages/03_embed/CONTEXT.md) |

## Runtime Surfaces (`web/` & `functions/`)

| Surface | Job | Contract |
|---|---|---|
| `web/` | Vite + TS gallery SPA, `int4` LUT cosine scan, CIELAB & vibe boost, Canvas export | [web/CONTEXT.md](web/CONTEXT.md) |
| `functions/` | Worker entry `worker.ts` + `api/img.ts` image proxy (exports, and Art Institute images over plain HTTP) | [functions/CONTEXT.md](functions/CONTEXT.md) |
| `scripts/` | Python CLIs: `ingest_met.py` (Met + shared math), `ingest_museums.py` (AIC, CMA, NGA + sharding) driving stages 01–03; `eval_retrieval.py` match-quality check | [scripts/CONTEXT.md](scripts/CONTEXT.md) |

## Shared Factory (`_shared/`)

- Design system & prototype: [_shared/design-system.md](_shared/design-system.md)
- Collection & static data schema: [_shared/collection-schema.md](_shared/collection-schema.md)
- Model, mean-centering, `int4` & rerank contracts: [_shared/model-contract.md](_shared/model-contract.md)
- Client inference, privacy & routing rules: [_shared/client-architecture.md](_shared/client-architecture.md)
