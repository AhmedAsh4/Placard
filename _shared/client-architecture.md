# Client Architecture — Zero-Quota Static Execution & Speed Rules

Single home for browser-side inference, multi-threaded WASM headers, static asset routing, Met CDN thumbnails, and export-only CORS proxying.

## Privacy & Speed Architecture

- **Zero server search calls:** User photos, vibe queries, sharded `int4-row` cosine scans, Curator filtering, reranking, and Walk the Gallery execute 100% inside `web/src/workers/clip.worker.ts`.
- **Multi-threaded SIMD WASM (`SharedArrayBuffer`):** Both `web/public/_headers` and `vite.config.ts` send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`.
- **Zero-deadlock lazy sharded loading:** `init` fetches ONLY `/data/manifest.json` (~6 KB). Museum shards (`embeddings-{slug}.bin` + `metadata-{slug}.json`) and CLIP ONNX weights download strictly on demand and only for enabled/requested museums.
- **Zero-copy image prep & focus crop (`web/src/lib/image-prep.ts`):** Uses `URL.createObjectURL` + `createImageBitmap` -> single `224 x 224` canvas (full-frame cover or user-selected normalized crop region) -> transparent PNG compositing on warm studio grey -> white-backdrop-aware 5-hex palette + LUT `[1, 3, 224, 224]` `Float32Array` transferred zero-copy to the worker.
- **Minimal-download Offline PWA Cache (`web/public/sw.js` & `web/public/manifest.webmanifest`):** Service worker precaches ONLY the lightweight app shell, `/samples/*`, `manifest.json`, and `samples.json` on install (`~250 KB`), and caches museum shards lazily on first search inside `placard-data-*` while preserving original COOP/COEP headers and leaving Transformers.js's `"transformers-cache"` untouched.
- **Local Saved Gallery (`web/src/lib/gallery-store.ts`):** Persists hearted museum works in IndexedDB (`placard-gallery-db`, with `localStorage` fallback), supports `?collection=` URL deep links, multi-work centroid walks, and client-side Contact Sheet PNG generation.

## UX & Zero-Quota Routing Rules

1. **0ms Samples & Vibe Chips:** Both the 4 real sample photographs (`/samples/*.jpg`) and the 4 landing vibe chips resolve instantaneously from `/data/samples.json` with zero ONNX or shard download wait.
2. **Instant Department, Era & Museum Filtering:** Switching Curator department pills, era dropdown, or museum dropdown filters top-40 results instantaneously; if `< 8` match, the worker fetches/scans the requested museum shard(s) in-memory with `Uint8Array` masks while preserving active text steering and walk exclusions.
3. **Keyboard Navigation & Preloading:** Top-8 runner-up images preload on reveal; `ArrowLeft`/`ArrowRight` step matches, `w` walks the gallery, `s` saves/unsaves to My Gallery, `c` opens Focus Area cropper, `d` exports PNG placard, `Escape` closes modals or returns home.
4. **Museum Image Proxy:** Met, Cleveland, and NGA `<img>` tags load directly from their open-access CDNs. Art Institute images use `GET /api/img?url=...` (`functions/api/img.ts`) because its CDN requires a museum-origin Referer; exports use the proxy for all museum images to avoid canvas tainting. `_routes.json` restricts Function invocation strictly to `["/api/img"]`.
