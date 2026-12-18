# functions - Cloudflare Worker & Image Proxy

One job: serve `GET /api/img?url=...` as a strict proxy for open-access museum image CDNs (`images.metmuseum.org`, `www.artic.edu`, `openaccess-cdn.clevelandart.org`, `api.nga.gov`), and route static assets via the Workers Static Assets `ASSETS` binding. Art Institute images use `/api/img` in the UI because their CDN requires a museum-origin Referer; PNG placard and contact sheet exports use it for all museum images.

## Inputs
- Reference (every run): `../_shared/client-architecture.md`
- Reference (every run): `../wrangler.toml`
- Reference (every run): `../web/public/_routes.json`

Do NOT load: `stages/` or `scripts/` files.

## Process
1. Edit [api/img.ts](api/img.ts) preserving strict allowlisted museum CDN hostname validation, AIC `Referer` header forwarding, and off-host redirect blocking.
2. Keep [worker.ts](worker.ts) routing `/api/img` to `handleImageProxy` and delegating all other requests to `env.ASSETS.fetch(request)`.
3. Keep `run_worker_first = ["/api/img"]` in `../wrangler.toml` (and `web/public/_routes.json` scoped to `["/api/img"]`) so static assets (`/*`) incur zero Worker invocations.

## Outputs
- `api/img.ts`, `worker.ts` -> `functions/`

## Check
Run `npm run typecheck` and `npm test` from workspace root; every test in `tests/img-proxy.test.ts` must pass.
