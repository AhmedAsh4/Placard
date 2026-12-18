# functions - Cloudflare Pages Functions

One job: serve `GET /api/img?url=...` as a strict proxy for open-access museum image CDNs (`images.metmuseum.org`, `www.artic.edu`, `openaccess-cdn.clevelandart.org`, `api.nga.gov`). Art Institute images use it in the UI because their CDN requires a museum-origin Referer; PNG placard and contact sheet exports use it for all museum images.

## Inputs
- Reference (every run): `../_shared/client-architecture.md`
- Reference (every run): `../web/public/_routes.json`

Do NOT load: `stages/` or `scripts/` files.

## Process
1. Edit [api/img.ts](api/img.ts) preserving strict allowlisted museum CDN hostname validation, AIC `Referer` header forwarding, and off-host redirect blocking.
2. Keep `web/public/_routes.json` scoped strictly to `["/api/img"]` so static assets (`/*`) incur zero Function invocations.

## Outputs
- `api/img.ts` -> `functions/`

## Check
Run `npm run typecheck` and `npm test` from workspace root; every test in `tests/img-proxy.test.ts` must pass.
