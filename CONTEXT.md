# Placard — Static Cloudflare Pages Architecture & Pipeline

One-line flow: Curate ~10,000 CC0 Met works -> verify Met `primaryImageSmall` CDN images & extract 5-hex palettes -> mean-center & quantize 512d CLIP vectors to `int8` -> serve static bundle on Cloudflare Pages with in-browser search + single export CORS proxy.

## Offline Pipeline (`stages/` & `scripts/`)

| Stage | Job | Contract |
|---|---|---|
| `01_curate` | Filter Met CC0 CSV to ~10,000 balanced works | [stages/01_curate/CONTEXT.md](stages/01_curate/CONTEXT.md) |
| `02_acquire` | Verify Met `primaryImageSmall` images + extract `aspectRatio` & 5-hex palettes | [stages/02_acquire/CONTEXT.md](stages/02_acquire/CONTEXT.md) |
| `03_embed` | Mean-center 512d CLIP embeddings, quantize `int8`, emit static bundle | [stages/03_embed/CONTEXT.md](stages/03_embed/CONTEXT.md) |

## Runtime Surfaces (`web/` & `functions/`)

| Surface | Job | Contract |
|---|---|---|
| `web/` | Vite + TS gallery SPA, `Int8Array` cosine scan, CIELAB & vibe boost, Canvas export | [web/CONTEXT.md](web/CONTEXT.md) |
| `functions/` | Minimal Pages Function `api/img.ts` (museum image proxy for Art Institute display and exports) | [functions/CONTEXT.md](functions/CONTEXT.md) |
| `scripts/` | Python ingestion CLI (`ingest_met.py`) driving stages 01–03 | [scripts/CONTEXT.md](scripts/CONTEXT.md) |

## Shared Factory (`_shared/`)

- Design system & prototype: [_shared/design-system.md](_shared/design-system.md)
- Met collection & static data schema: [_shared/collection-schema.md](_shared/collection-schema.md)
- Model, mean-centering, `int8` & rerank contracts: [_shared/model-contract.md](_shared/model-contract.md)
- Client inference, privacy & Pages routing rules: [_shared/client-architecture.md](_shared/client-architecture.md)
