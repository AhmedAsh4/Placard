# Placard

**Find your visual art twin.** Upload a photo, or describe a mood, and Placard finds the closest match among **14,751 public-domain artworks** from four museums. The AI runs **entirely in your browser**, and the site is hosted on Cloudflare Workers (static assets) for **$0**.

**Live:** [placard.ahmedashraaff.dev](https://placard.ahmedashraaff.dev)

![Placard: a rainy street photo matched to a Marville street photograph, a vibe search for "moody rainy night", and a walk to the next nearest work](docs/demo.gif)

> [!NOTE]
> **First search downloads the model once.** The sample photos and vibe chips work instantly. Your own photo or text pulls the CLIP encoder the first time: about 53 MB for photos and 73 MB for text on WebGPU, or 89 MB and 64 MB on the WASM fallback. After that it is cached, and a progress bar shows the download.

- **Photo match:** your cat, your coffee, your rainy window, matched to a museum piece by subject, composition, and color.
- **Describe a vibe:** "moody rainy night", "quiet marble portrait".
- **Walk the Gallery:** jump from any artwork to its nearest neighbours, with zero inference.
- **Steer with words:** blend a photo with text ("…but as an etching").
- **Export a placard:** a 4:5 museum-label PNG of your match, or a contact sheet of your saved gallery.
- **Private by design:** photos never leave the device. There is no search server.

| Museum | Works |
|---|---:|
| The Metropolitan Museum of Art | 8,453 |
| National Gallery of Art | 2,210 |
| Art Institute of Chicago | 2,206 |
| Cleveland Museum of Art | 1,882 |
| **Total** | **14,751** |

---

## AI Architecture

Most "AI search" apps send your image to a GPU server, embed it there, and query a vector database. Placard does all three steps **on the client**:

1. Every artwork is embedded **once, offline**, with CLIP.
2. The vectors are compressed to a **3.8 MB static index**.
3. The browser runs the same CLIP model locally to embed your query, then scans the index in a Web Worker.

```mermaid
flowchart LR
  subgraph Offline["Offline pipeline (Python, once)"]
    A["Museum open-access APIs and CSVs"] --> B["01 Curate: balanced CC0 sample"]
    B --> C["02 Acquire: verify images, extract 5-color palettes"]
    C --> D["03 Embed: CLIP ViT-B/32 image vectors"]
    D --> E["Mean-center and L2-normalize"]
    E --> F["Per-row int4 quantization"]
  end

  F --> G[("Static shards on Cloudflare (Worker static assets): embeddings-*.bin and metadata-*.json")]

  subgraph Browser["Browser (Web Worker)"]
    H["Photo"] --> I["224x224 LUT preprocessing"]
    I --> J["CLIP vision encoder (ONNX)"]
    K["Mood text"] --> L["CLIP text encoder (ONNX)"]
    J --> M["Mean-center and normalize"]
    L --> N["L2-normalize"]
    M --> O["int4 cosine scan, top 40 per shard"]
    N --> O
    G --> O
    O --> P["Rerank: color, aspect ratio, metadata"]
    P --> Q["Calibrated match %"]
  end
```

### 1. The model: CLIP in the browser

Placard uses **CLIP ViT-B/32** (`openai/clip-vit-base-patch32` offline, and its ONNX port [`Xenova/clip-vit-base-patch32`](https://huggingface.co/Xenova/clip-vit-base-patch32) in the browser via [Transformers.js](https://huggingface.co/docs/transformers.js)). CLIP maps images and text into the **same 512-dimensional space**. That shared space is why one index can answer both "find art like this photo" and "find art that feels like *a moody rainy night*".

**Why ViT-B/32 and not something newer.** Everything has to download to a phone and run there, so size wins over the last few points of accuracy:

- It has a maintained ONNX port for Transformers.js with `q4f16` weights, so the photo encoder is 53 MB.
- Its 512-dim vectors keep the index at 260 bytes per artwork. ViT-L/14 and SigLIP base use 768 dims, which grows the index by half, and their weights are larger.
- ViT-B/16 has the same 512 dims and similar weights, but runs about 4× the image patches (196 vs 49), so it is slower on a phone.

A newer model may well match better. That has not been measured yet. The [match-quality check](#8-match-quality-check) is the way to compare them on the same works.

| Runtime | Backend | Weights | Vision / Text download |
|---|---|---|---|
| Modern browsers | WebGPU | `q4f16` | 53.3 MB / 72.5 MB |
| Fallback | Multi-threaded SIMD WASM | `uint8` | 88.7 MB / 64.1 MB |

- **Lazy loading:** each encoder downloads only when it's first needed. After that it is cached by the browser and the service worker.
- **Instant first load:** the sample photos and vibe chips ship with **precomputed results**, so the landing page works instantly without downloading any model.
- **Threaded WASM:** multi-threaded WASM needs `SharedArrayBuffer`. The site enables it by sending `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`.

### 2. Preprocessing without a processor

Transformers.js normally downloads and runs `AutoProcessor` to resize and normalize images. Placard skips it:

- On the **main thread**, `createImageBitmap` downscales the photo (full frame, or a user-chosen focus crop) to **224×224**.
- Each RGBA byte is mapped through precomputed **256-entry lookup tables** that bake in CLIP's exact `preprocessor_config.json` mean and std.
- The result is a `[1, 3, 224, 224]` `Float32Array` in CHW layout, **transferred zero-copy** to the worker.

The same pass also extracts a 5-color palette for the color reranker. Near-white studio backdrops are down-weighted so the subject's pigments dominate.

### 3. Fixing CLIP's "cone" with mean-centering

Raw CLIP image embeddings sit in a narrow cone. Almost every pair of artworks has a cosine similarity of 0.7–0.9, so rankings are noisy and scores are uninformative. Placard subtracts the collection's mean vector `μ`, computed once across all four museums, to spread the vectors out:

```text
image query:  u = v / ‖v‖   →   c = u − μ   →   e = c / ‖c‖
text query:   e = v / ‖v‖          (no μ: avoids the image–text modality gap)
```

The same math is used offline in Python ([`scripts/`](scripts/)) and online in TypeScript ([`web/src/lib/vector-math.ts`](web/src/lib/vector-math.ts)), so query vectors and index vectors live in exactly the same space.

### 4. A 3.8 MB vector index: per-row int4 quantization

A float32 index of 14,751 × 512 vectors would be about 30 MB. Instead, each centered vector is quantized **independently** to 4 bits:

```text
rowScale = max |eᵢ|                          (stored as float32)
q        = clamp(round(eᵢ / rowScale × 7), −7, 7)
packed   = two nibbles per byte, (q + 8) ∈ [1, 15]
```

That is **260 bytes per artwork** (256 bytes of nibbles plus a 4-byte scale), **~7.9× smaller than float32**. The index is split into one shard per museum, and shards download only when that museum is first searched.

In the worker, shards are unpacked through a 256-entry LUT and scanned with an **8-way unrolled dot product** scaled by `rowScale / 7`. A brute-force scan over 14,751 rows takes milliseconds, so there is no need for an ANN index, a vector database, or a server.

### 5. Reranking: CLIP finds candidates, your photo picks the winner

CLIP decides *what* is in the image. The rerankers decide *how it feels*. Each shard returns its top 40, the results are merged, and the top 40 overall are rescored locally:

| Mode | Final score |
|---|---|
| **Photo** | `0.80 · clip + 0.15 · colorHarmony + 0.05 · aspectRatioMatch` |
| **Vibe** | `0.82 · clip (anchored) + 0.18 · metadata token overlap` (era, medium, culture, department, title, artist) |
| **Photo + text steering** | the query is `normalize((1 − α) · photo + α · text)`. Color and aspect weights fade by `(1 − α)`, and metadata overlap is added at `0.10 · α` |

- **`colorHarmony`** is a bidirectional best-match palette distance in **CIELAB** space (sRGB → D65 XYZ → Lab, CIE76), mapped to `[0, 1]`.
- **`aspectRatioMatch`** is `min(rA, rB) / max(rA, rB)`, so a tall photo prefers tall paintings.

### 6. Walk the Gallery: zero-inference exploration

Every artwork's vector is already in the index. "Walk the Gallery" dequantizes row `i`, normalizes it, and scans for its neighbours, so no model runs at all. Walking from your **saved collection** averages the saved works' vectors into a centroid and searches from that. In effect, it finds "more of what you like".

### 7. Human-readable scores

Raw cosine values like `0.31` mean little to people. Each mode maps its final score onto a **58–99% match** with its own curve: a normalized logistic for photo and walk (tuned to each mode's score distribution), and a linear map for vibe. Python uses the same calibration, so precomputed samples and live results agree.

The percentage is a display scale, not a probability. A 90% match is not "90% likely to be right". It only ranks results within one mode, and each curve is tuned to spread out that mode's typical scores.

### 8. Match-quality check

Most matches have no right answer: there is no correct painting for your cat. One case does. If you photograph an artwork that is in the index, Placard should find it. [`scripts/eval_retrieval.py`](scripts/eval_retrieval.py) tests that:

1. It samples works from each museum (seeded) and downloads the museum image.
2. It turns each one into a phone-style photo: wall around the frame, loose crop, tilt and keystone, room lighting and white balance, blur, JPEG.
3. It embeds the photo with the same CLIP model and mean-centering, scans the published int4 index, and applies the photo reranker.
4. It reports Recall@1, @5 and @10, mean reciprocal rank, and the match % of the right work against the best wrong one. A clean copy of each image is run too, as a check on int4 quantization.

```bash
py -I scripts/eval_retrieval.py --per-museum 50 --device auto
py -I scripts/eval_retrieval.py --self-check     # index only, no model or downloads
```

The [Match quality](.github/workflows/match-quality.yml) workflow runs it on CPU when the script or the index changes, and puts the report in the run summary.

First run (December 2026, GitHub Actions, CPU, 50 works per museum, seed 7):

| Query | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|
| Clean museum image | 100% | 100% | 100% | 1.000 |
| Phone-style photo, CLIP only | 98.0% | 99.3% | 99.3% | 0.987 |
| Phone-style photo, with reranker | 98.0% | 99.3% | 99.3% | 0.987 |

- 150 works scored: 50 each from the Met, Cleveland and the National Gallery. The Art Institute's image server refused the runner, so its 50 were skipped.
- int4 quantization costs nothing here: every clean image finds itself first.
- The reranker neither helps nor hurts on this test. It is there for photos of things that are not artworks, which this test cannot score.
- The match % does not separate right from wrong at the top: the right work shows a median 98%, and in the 3 misses the wrong work on top showed 97%. Treat the number as a ranking aid, not a confidence.

---

## Runtime & Privacy

```mermaid
sequenceDiagram
  participant U as User
  participant M as Main thread
  participant W as CLIP Web Worker
  participant P as Cloudflare static assets
  participant F as /api/img Worker route

  U->>M: Drop a photo
  M->>M: Resize to 224x224, LUT tensor, palette
  M->>W: Transfer Float32Array (zero-copy)
  W->>P: Fetch ONNX weights and needed shards (first time only, then cached)
  W->>W: Embed, center, int4 scan, rerank
  W->>M: Top matches and match %
  M->>P: Load artwork thumbnails from museum CDNs
  U->>M: Download placard
  M->>F: Proxy museum image (CORS-safe canvas)
  F-->>M: Image (edge-cached)
```

- **No search server.** Inference, scanning, filtering, and reranking all run in [`web/src/workers/clip.worker.ts`](web/src/workers/clip.worker.ts).
- **One small Worker route.** [`functions/api/img.ts`](functions/api/img.ts) is an allowlisted, edge-cached image proxy. It is used for PNG exports, so the canvas isn't tainted by cross-origin images, and for Art Institute images when the page is served over plain HTTP (local dev). `run_worker_first = ["/api/img"]` in [`wrangler.toml`](wrangler.toml) sends only that path to the Worker, so static assets never invoke it.
- **Instant filters.** Department, era, and museum filters use precomputed `Uint8Array` masks inside the scan.
- **Offline-capable PWA.** The service worker precaches only the ~250 KB app shell and caches shards on demand.
- **Local gallery.** Saved works live in IndexedDB and can be shared as `?collection=` deep links.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Offline ML | Python, PyTorch, Transformers, NumPy, Pillow, httpx |
| Browser ML | Transformers.js 4 (ONNX Runtime Web: WebGPU / WASM) |
| Frontend | Vite 8, TypeScript, Web Workers, Canvas, IndexedDB, Service Worker |
| Hosting | Cloudflare Workers with Static Assets + `/api/img` CORS proxy |
| Tests | Vitest (vector math & scan, CLIP preprocessing, rerankers, calibration, metadata codec, proxy security) |

## Project Structure

```text
_shared/      Contracts: model & search math, data schema, client architecture, design tokens
stages/       Offline pipeline: 01_curate → 02_acquire → 03_embed (each has a pass/fail check)
scripts/      ingest_met.py (Met + shared math), ingest_museums.py (AIC, CMA, NGA + sharding), eval_retrieval.py (match-quality check)
web/          Vite SPA: src/workers/clip.worker.ts, src/lib/*, public/data/* (the static index)
functions/    worker.ts (Worker entry point) and api/img.ts (allowlisted museum image proxy)
tests/        Vitest suites
_tools/       Workspace link checker and dist verifier
```

## Getting Started

```bash
npm install
npm run dev          # Vite dev server
npm run dev:worker   # build + run Worker and static assets locally (wrangler)
npm run check        # typecheck, tests, link check, build, dist verification
```

> [!NOTE]
> The Art Institute of Chicago's CDN rejects `localhost` referers, so its images may not show up in local dev. They load normally in production and through the `/api/img` proxy.

### Rebuilding the index (optional)

The published index is already in `web/public/data/`. To regenerate it:

```bash
pip install -r scripts/requirements.txt
py -I scripts/ingest_museums.py --stage all --per-museum 2500 --device auto
```

The pipeline works in stages, and each writes `stages/<stage>/output/check.md`. The rule is that **nothing moves to the next stage until the previous check passes**.

## Deploy

```bash
npx wrangler login
npm run deploy       # vite build && wrangler deploy
```

For Git-connected **Cloudflare Workers Builds**, set Build command to `npm run build`, Deploy command to `npx wrangler deploy`, and Root directory to `/`. Attach a custom domain under the Worker's **Settings → Domains & Routes → Add → Custom domain**.

## License

The code is MIT licensed, see [LICENSE](LICENSE). Artwork images and metadata stay under each museum's open access terms (CC0).

## Credits

Artwork images and metadata are open access (CC0) from [The Metropolitan Museum of Art](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access), the [Art Institute of Chicago](https://www.artic.edu/open-access/open-access-images), the [Cleveland Museum of Art](https://www.clevelandart.org/open-access), and the [National Gallery of Art](https://www.nga.gov/open-access-images.html). Placard is not affiliated with these institutions. CLIP is by OpenAI. The browser port is by [Xenova](https://huggingface.co/Xenova) and the Transformers.js team.
