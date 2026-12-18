# Model & Search Contract — CLIP, LUT Preprocessing, `int8` & Rerankers

Single home for embedding parity, preprocessing LUTs, mean-centering math, `int8` quantization, and client-side reranking formulas.

## Embedding Model & Direct LUT Preprocessing

- **Model:** `Xenova/clip-vit-base-patch32` (**512 dimensions**, cosine metric; Python ingestion uses `openai/clip-vit-base-patch32`).
- **Browser ONNX quantization:** WebGPU uses compact `q4f16` (`53.3 MB` vision / `72.5 MB` text); WASM fallback uses `uint8` (`88.7 MB` vision / `64.1 MB` text).
- **Direct CLIP Tensor LUT (`rgbaToClipPixelValues`):** Browser main thread downscales uploaded photos to `224 x 224` via `createImageBitmap`, normalizes RGBA directly into CHW `[1, 3, 224, 224]` `Float32Array` via precomputed 256-entry LUTs using exact `preprocessor_config.json` constants (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.26130258, 0.27577711]`), eliminating `AutoProcessor` download/overhead in the worker.
- **Canonical vector alignment (identical in Python `ingest_met.py` and `web/src/lib/vector-math.ts`):**
  - **Image queries (`meanCenterAndNormalize`):**
    1. `u = v / ||v||_2`
    2. `c = u - mu`
    3. `e = c / ||c||_2`
  - **Text / Vibe queries (`l2Normalize`):** L2-normalized directly (`e = v / ||v||_2`, without subtracting the image-modality `mu`), avoiding the CLIP text-image modality gap while remaining orthogonal to image cone bias.

## Per-Row Packed `int4` Quantization & Unrolled Scan

- Offline Stage 03 centers all 4 museums against a single unified `mean` vector, then quantizes each row independently with per-row `rowScale = max(abs(e_i))` (`float32`), storing `q = clamp(round((e_i / rowScale) * 7), -7, 7)` packed two nibbles per byte (`(q + 8)` in `[1, 15]`) inside `embeddings-{slug}.bin` (`count * (4 + 256)` bytes).
- Browser worker unpacks each loaded museum shard via precomputed 256-entry LUTs and evaluates an 8-way unrolled integer dot product scaled by `rowScales[i] / 7`.
- **Walk the Gallery & Collection Centroid rules:**
  - Single-work walk reads row `i` from its shard (`extractRowVectorScaled`), L2-normalizes `rowVec`, and scans active shards excluding `i` (**0ms inference**, NEVER subtracts `mu` again).
  - Collection walk averages dequantized unit vectors across saved works across shards, L2-normalizes the centroid, and scans excluding all source works.

## Client-Side Rerankers & Multimodal Steering (Zero Server Calls)

### Photo Upload Mode — Visual Reranker (`web/src/lib/rerank.ts`)
Over top 40 CLIP candidates:
`finalScore = 0.80 * clipScore + 0.15 * colorHarmony + 0.05 * aspectRatioMatch`
- `colorHarmony`: sRGB -> D65 XYZ -> CIELAB CIE76 bidirectional best-match palette distance mapped to `[0, 1]`. Both browser (`web/src/lib/palette.ts`) and ingestion (`scripts/ingest_met.py`) detect near-white studio/cutout borders and down-weight background whites (`0.04`) so subject pigments dominate.
- `aspectRatioMatch`: `min(rA, rB) / max(rA, rB)` in `[0, 1]`.

### Multimodal Vector Steering (`blendQueryVectors` + `rerankSteeredCandidates`)
- Blends active visual query vector `baseUnit` with L2-normalized CLIP text embedding `steerUnit`: `normalize((1 - α) * baseUnit + α * steerUnit)`.
- Smoothly tapers photo CIELAB/aspect weights by `(1 - α)` while introducing `0.10 * α` metadata token overlap.

### Describe a Vibe Mode — Metadata Boost (`web/src/lib/vibe-boost.ts`)
- Lazy-loads CLIP text encoder in the Web Worker (with 64-entry LRU cache on normalized vibe strings), L2-normalizes the text embedding without subtracting image `mu`, and scans `embeddings.bin` for top 40 candidates.
- Combines anchored CLIP similarity (`0.82`, span floored at `0.06`) with token overlap across `era`, `medium`, `culture`, `department`, `title`, and `artist` (`0.18`).

## Match Percentage Calibration (`calibrateMatchPercent`)
Mode-aware normalized logistic mapping onto `[58%, 99%]` (1:1 between Python `ingest_met.py` and `web/src/lib/vector-math.ts`):
- **Photo (`"photo"`):** Normalized logistic around `mid = 0.34`, `k = 7.0` over centered+reranked final score.
- **Walk the Gallery (`"walk"`):** Normalized logistic around `mid = 0.50`, `k = 5.5` over centered museum-to-museum cosine.
- **Vibe (`"vibe"`):** Linear mapping over the anchored normalized blend (`[0, 1] -> [58%, 99%]`).
