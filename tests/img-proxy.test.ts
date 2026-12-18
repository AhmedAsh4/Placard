import type { ExecutionContext, Fetcher } from "@cloudflare/workers-types";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { onRequest, validateMetImageUrl, validateMuseumImageUrl } from "../functions/api/img";
import worker, { type WorkerEnv } from "../functions/worker";

function createMockCache() {
  const store = new Map<string, Response>();
  const match = vi.fn(async (req: RequestInfo | URL) => {
    const key = typeof req === "string" ? req : req instanceof URL ? req.toString() : req.url;
    const hit = store.get(key);
    return hit ? hit.clone() : undefined;
  });
  const put = vi.fn(async (req: RequestInfo | URL, res: Response) => {
    const key = typeof req === "string" ? req : req instanceof URL ? req.toString() : req.url;
    store.set(key, res.clone());
  });
  return {
    cache: { match, put, delete: vi.fn() } as unknown as Cache,
    match,
    put,
  };
}

function makeContext(request: Request) {
  const waitUntilPromises: Promise<unknown>[] = [];
  const ctx = {
    request,
    functionPath: "/api/img",
    waitUntil: (p: Promise<unknown>) => {
      waitUntilPromises.push(p);
    },
    passThroughOnException: () => undefined,
    next: async () => new Response("next", { status: 200 }),
    env: {},
    params: {},
    data: {},
  } as unknown as Parameters<typeof onRequest>[0];

  return { ctx, flush: () => Promise.all(waitUntilPromises) };
}

describe("validateMuseumImageUrl", () => {
  it("allows official Met, AIC, CMA, and NGA https URLs", () => {
    expect(
      validateMetImageUrl("https://images.metmuseum.org/CRDImages/ep/web-large/DT1567.jpg")
        ?.hostname
    ).toBe("images.metmuseum.org");
    expect(
      validateMuseumImageUrl(
        "https://www.artic.edu/iiif/2/6644829f-f292-c5c4-a73c-0356a6fdbf0d/full/600,/0/default.jpg"
      )?.hostname
    ).toBe("www.artic.edu");
    expect(
      validateMuseumImageUrl(
        "https://openaccess-cdn.clevelandart.org/1915.534/1915.534_web.jpg"
      )?.hostname
    ).toBe("openaccess-cdn.clevelandart.org");
    expect(
      validateMuseumImageUrl(
        "https://api.nga.gov/iiif/00007f61-4922-417b-8f27-893ea328206c/full/!600,600/0/default.jpg"
      )?.hostname
    ).toBe("api.nga.gov");
  });

  it("rejects non-museum hosts, subdomain lookalikes, http, ports, and userinfo", () => {
    expect(validateMuseumImageUrl("https://evil.com/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("https://images.metmuseum.org.evil.com/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("https://www.artic.edu.evil.com/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("https://api.nga.gov.evil.com/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("http://images.metmuseum.org/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("https://images.metmuseum.org:8443/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("https://user@images.metmuseum.org/a.jpg")).toBeNull();
    expect(validateMuseumImageUrl("not-a-url")).toBeNull();
  });
});

describe("Pages Function /api/img", () => {
  const originalFetch = globalThis.fetch;
  const originalCaches = (globalThis as { caches?: unknown }).caches;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    (globalThis as { caches?: unknown }).caches = originalCaches;
  });

  it("proxies allowlisted Met image with CORS + immutable cache headers and caches hit", async () => {
    const mockCache = createMockCache();
    (globalThis as { caches?: unknown }).caches = { default: mockCache.cache };

    const fetchMock = vi.fn(async () => {
      return new Response(new Uint8Array([137, 80, 78, 71]), {
        status: 200,
        headers: { "Content-Type": "image/png" },
      });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const target = encodeURIComponent(
      "https://images.metmuseum.org/CRDImages/ep/web-large/DT1567.jpg"
    );
    const req1 = new Request(`https://placard.pages.dev/api/img?url=${target}`, { method: "GET" });
    const { ctx: ctx1, flush: flush1 } = makeContext(req1);

    const res1 = await onRequest(ctx1);
    await flush1();

    expect(res1.status).toBe(200);
    expect(res1.headers.get("Access-Control-Allow-Origin")).toBe("*");
    expect(res1.headers.get("Cross-Origin-Resource-Policy")).toBe("cross-origin");
    expect(res1.headers.get("Cache-Control")).toBe("public, max-age=31536000, immutable");
    expect(res1.headers.get("X-Content-Type-Options")).toBe("nosniff");
    expect(res1.headers.get("X-Placard-Cache")).toBe("MISS");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(mockCache.put).toHaveBeenCalledTimes(1);

    // Second request serves from Edge Cache with 0 upstream fetch
    const req2 = new Request(`https://placard.pages.dev/api/img?url=${target}`, { method: "GET" });
    const { ctx: ctx2 } = makeContext(req2);
    const res2 = await onRequest(ctx2);

    expect(res2.status).toBe(200);
    expect(res2.headers.get("X-Placard-Cache")).toBe("HIT");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("forwards Referer and User-Agent when proxying Art Institute of Chicago images", async () => {
    (globalThis as { caches?: unknown }).caches = undefined;
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const hdrs = init?.headers as Record<string, string> | undefined;
      expect(hdrs?.Referer).toBe("https://www.artic.edu/");
      expect(hdrs?.["User-Agent"]).toContain("Mozilla/5.0");
      return new Response(new Uint8Array([255, 216, 255]), {
        status: 200,
        headers: { "Content-Type": "image/jpeg" },
      });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const target = encodeURIComponent(
      "https://www.artic.edu/iiif/2/6644829f-f292-c5c4-a73c-0356a6fdbf0d/full/600,/0/default.jpg"
    );
    const req = new Request(`https://placard.pages.dev/api/img?url=${target}`, { method: "GET" });
    const res = await onRequest(makeContext(req).ctx);

    expect(res.status).toBe(200);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("blocks disallowed hosts with 403 without calling fetch", async () => {
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const urls = [
      "https://evil.com/a.jpg",
      "https://images.metmuseum.org.evil.com/a.jpg",
      "http://images.metmuseum.org/a.jpg",
    ];

    for (const u of urls) {
      const req = new Request(
        `https://placard.pages.dev/api/img?url=${encodeURIComponent(u)}`,
        { method: "GET" }
      );
      const { ctx } = makeContext(req);
      const res = await onRequest(ctx);
      expect(res.status).toBe(403);
    }

    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("blocks SSRF redirects to off-host URLs with 403", async () => {
    (globalThis as { caches?: unknown }).caches = undefined;
    const fetchMock = vi.fn(async () => {
      return new Response(null, {
        status: 302,
        headers: { Location: "https://169.254.169.254/latest/meta-data" },
      });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const target = encodeURIComponent("https://images.metmuseum.org/CRDImages/ep/test.jpg");
    const req = new Request(`https://placard.pages.dev/api/img?url=${target}`, { method: "GET" });
    const { ctx } = makeContext(req);
    const res = await onRequest(ctx);

    expect(res.status).toBe(403);
  });

  it("follows safe relative redirects on images.metmuseum.org", async () => {
    (globalThis as { caches?: unknown }).caches = undefined;
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(null, {
          status: 302,
          headers: { Location: "/CRDImages/ep/mobile-large/DT1567.jpg" },
        })
      )
      .mockResolvedValueOnce(
        new Response(new Uint8Array([255, 216, 255]), {
          status: 200,
          headers: { "Content-Type": "image/jpeg" },
        })
      );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const target = encodeURIComponent("https://images.metmuseum.org/old/path.jpg");
    const req = new Request(`https://placard.pages.dev/api/img?url=${target}`, { method: "GET" });
    const { ctx } = makeContext(req);
    const res = await onRequest(ctx);

    expect(res.status).toBe(200);
    expect(res.headers.get("Content-Type")).toBe("image/jpeg");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("rejects non-image Content-Type with 415", async () => {
    (globalThis as { caches?: unknown }).caches = undefined;
    globalThis.fetch = vi.fn(async () => {
      return new Response("<html>error</html>", {
        status: 200,
        headers: { "Content-Type": "text/html; charset=utf-8" },
      });
    }) as unknown as typeof fetch;

    const target = encodeURIComponent("https://images.metmuseum.org/not-image");
    const req = new Request(`https://placard.pages.dev/api/img?url=${target}`, { method: "GET" });
    const { ctx } = makeContext(req);
    const res = await onRequest(ctx);

    expect(res.status).toBe(415);
  });

  it("handles missing url (400), unsupported method (405), and OPTIONS (204)", async () => {
    const missingReq = new Request("https://placard.pages.dev/api/img", { method: "GET" });
    expect((await onRequest(makeContext(missingReq).ctx)).status).toBe(400);

    const postReq = new Request("https://placard.pages.dev/api/img", { method: "POST" });
    expect((await onRequest(makeContext(postReq).ctx)).status).toBe(405);

    const optReq = new Request("https://placard.pages.dev/api/img", { method: "OPTIONS" });
    const optRes = await onRequest(makeContext(optReq).ctx);
    expect(optRes.status).toBe(204);
    expect(optRes.headers.get("Access-Control-Allow-Origin")).toBe("*");
  });
});

function makeExecutionContext() {
  const waitUntilPromises: Promise<unknown>[] = [];
  const ctx = {
    waitUntil: (p: Promise<unknown>) => {
      waitUntilPromises.push(p);
    },
    passThroughOnException: () => undefined,
  } as unknown as ExecutionContext;
  return { ctx, flush: () => Promise.all(waitUntilPromises) };
}

describe("Worker entry point", () => {
  const originalFetch = globalThis.fetch;
  const originalCaches = (globalThis as { caches?: unknown }).caches;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    (globalThis as { caches?: unknown }).caches = originalCaches;
  });

  it("routes /api/img requests to the image proxy and registers cache put via waitUntil", async () => {
    const mockCache = createMockCache();
    (globalThis as { caches?: unknown }).caches = { default: mockCache.cache };

    const fetchMock = vi.fn(async () => {
      return new Response(new Uint8Array([137, 80, 78, 71]), {
        status: 200,
        headers: { "Content-Type": "image/png" },
      });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const target = encodeURIComponent(
      "https://images.metmuseum.org/CRDImages/ep/web-large/DT1567.jpg"
    );
    const req = new Request(`https://placard.ahmedashraaff.dev/api/img?url=${target}`, {
      method: "GET",
    });
    const assetsFetch = vi.fn(async () => new Response("asset", { status: 200 }));
    const env: WorkerEnv = { ASSETS: { fetch: assetsFetch } as unknown as Fetcher };
    const { ctx, flush } = makeExecutionContext();

    const res = await worker.fetch!(req as unknown as Parameters<NonNullable<typeof worker.fetch>>[0], env, ctx);
    await flush();

    expect(res.status).toBe(200);
    expect(res.headers.get("Access-Control-Allow-Origin")).toBe("*");
    expect(res.headers.get("Cache-Control")).toBe("public, max-age=31536000, immutable");
    expect(res.headers.get("X-Placard-Cache")).toBe("MISS");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(mockCache.put).toHaveBeenCalledTimes(1);
    expect(assetsFetch).not.toHaveBeenCalled();
  });

  it("delegates non-/api/img paths to env.ASSETS.fetch", async () => {
    const req = new Request("https://placard.ahmedashraaff.dev/data/manifest.json", {
      method: "GET",
    });
    const assetsFetch = vi.fn(async () => new Response("{}", { status: 200 }));
    const env: WorkerEnv = { ASSETS: { fetch: assetsFetch } as unknown as Fetcher };
    const { ctx } = makeExecutionContext();

    const res = await worker.fetch!(req as unknown as Parameters<NonNullable<typeof worker.fetch>>[0], env, ctx);

    expect(res.status).toBe(200);
    expect(await res.text()).toBe("{}");
    expect(assetsFetch).toHaveBeenCalledTimes(1);
    expect(assetsFetch).toHaveBeenCalledWith(req);
  });

  it("returns 404 for non-/api/img paths when env.ASSETS is absent", async () => {
    const req = new Request("https://placard.ahmedashraaff.dev/missing", { method: "GET" });
    const { ctx } = makeExecutionContext();

    const res = await worker.fetch!(
      req as unknown as Parameters<NonNullable<typeof worker.fetch>>[0],
      {},
      ctx
    );

    expect(res.status).toBe(404);
  });
});
