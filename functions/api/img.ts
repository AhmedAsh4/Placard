import type { PagesFunction } from "@cloudflare/workers-types";

const ALLOWED_HOSTS = new Set([
  "images.metmuseum.org",
  "www.artic.edu",
  "openaccess-cdn.clevelandart.org",
  "api.nga.gov",
]);
const AIC_HOST = "www.artic.edu";
const BROWSER_USER_AGENT =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const MAX_REDIRECTS = 2;
const CACHE_CONTROL_VALUE = "public, max-age=31536000, immutable";

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Max-Age": "86400",
};

export function validateMuseumImageUrl(raw: string): URL | null {
  if (!raw || raw.length > 2048) {
    return null;
  }

  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    return null;
  }

  if (parsed.protocol !== "https:") return null;
  if (!ALLOWED_HOSTS.has(parsed.hostname.toLowerCase())) return null;
  if (parsed.port !== "") return null;
  if (parsed.username !== "" || parsed.password !== "") return null;

  return parsed;
}

export const validateMetImageUrl = validateMuseumImageUrl;

function getEdgeCache(): Cache | null {
  try {
    const cacheStorage = (globalThis as { caches?: { default?: Cache } }).caches;
    return cacheStorage?.default ?? null;
  } catch {
    return null;
  }
}

function jsonError(message: string, status: number): Response {
  return new Response(JSON.stringify({ error: message }), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

function buildProxyHeaders(contentType: string, cacheStatus: "HIT" | "MISS" | "BYPASS"): Headers {
  const headers = new Headers();
  headers.set("Content-Type", contentType);
  headers.set("Access-Control-Allow-Origin", "*");
  headers.set("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
  headers.set("Cross-Origin-Resource-Policy", "cross-origin");
  headers.set("Cache-Control", CACHE_CONTROL_VALUE);
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Placard-Cache", cacheStatus);
  return headers;
}

async function fetchValidatedUpstream(
  initialUrl: URL,
  method: "GET" | "HEAD"
): Promise<{ response: Response } | { error: Response }> {
  let currentUrl = initialUrl;

  for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
    let upstream: Response;
    const reqHeaders: Record<string, string> = {
      Accept: "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    };
    if (currentUrl.hostname.toLowerCase() === AIC_HOST) {
      reqHeaders.Referer = "https://www.artic.edu/";
      reqHeaders["User-Agent"] = BROWSER_USER_AGENT;
    }

    try {
      upstream = await fetch(currentUrl.toString(), {
        method,
        redirect: "manual",
        headers: reqHeaders,
      });
    } catch {
      return { error: jsonError("Failed to fetch upstream museum image", 502) };
    }

    if (upstream.status >= 300 && upstream.status < 400) {
      if (hop === MAX_REDIRECTS) {
        return { error: jsonError("Too many upstream redirects", 502) };
      }
      const location = upstream.headers.get("Location");
      if (!location) {
        return { error: jsonError("Upstream redirect missing Location header", 502) };
      }
      let resolved: string;
      try {
        resolved = new URL(location, currentUrl.toString()).toString();
      } catch {
        return { error: jsonError("Invalid upstream redirect target", 403) };
      }
      const nextUrl = validateMuseumImageUrl(resolved);
      if (!nextUrl) {
        return { error: jsonError("Blocked redirect to disallowed host", 403) };
      }
      currentUrl = nextUrl;
      continue;
    }

    return { response: upstream };
  }

  return { error: jsonError("Too many upstream redirects", 502) };
}

export async function handleImageProxy(
  request: Pick<Request, "method" | "url">,
  waitUntil?: (promise: Promise<unknown>) => void
): Promise<Response> {
  const method = request.method.toUpperCase();

  if (method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }

  if (method !== "GET" && method !== "HEAD") {
    return jsonError("Method not allowed", 405);
  }

  const reqUrl = new URL(request.url);
  const rawTarget = reqUrl.searchParams.get("url");
  if (!rawTarget) {
    return jsonError("Missing required url query parameter", 400);
  }

  const targetUrl = validateMuseumImageUrl(rawTarget);
  if (!targetUrl) {
    return jsonError("Only official open-access museum image CDN URLs are permitted", 403);
  }

  const cache = getEdgeCache();
  const cacheKey = new Request(
    `https://placard-img-cache.internal/v1?url=${encodeURIComponent(targetUrl.toString())}`,
    { method: "GET" }
  );

  if (cache) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const headers = new Headers(cached.headers);
      headers.set("X-Placard-Cache", "HIT");
      return new Response(method === "HEAD" ? null : cached.body, {
        status: cached.status,
        headers,
      });
    }
  }

  const fetched = await fetchValidatedUpstream(targetUrl, method === "HEAD" ? "HEAD" : "GET");
  if ("error" in fetched) {
    return fetched.error;
  }

  const upstream = fetched.response;
  if (!upstream.ok) {
    const status = upstream.status === 404 ? 404 : 502;
    return jsonError(`Upstream museum image returned HTTP ${upstream.status}`, status);
  }

  const contentType = (upstream.headers.get("Content-Type") ?? "").split(";")[0].trim().toLowerCase();
  if (!contentType.startsWith("image/")) {
    return jsonError("Upstream resource is not an image", 415);
  }

  const responseHeaders = buildProxyHeaders(contentType, cache ? "MISS" : "BYPASS");
  const proxyResponse = new Response(method === "HEAD" ? null : upstream.body, {
    status: 200,
    headers: responseHeaders,
  });

  if (cache && method === "GET") {
    waitUntil?.(cache.put(cacheKey, proxyResponse.clone()));
  }

  return proxyResponse;
}

export const onRequest: PagesFunction = async (context) =>
  handleImageProxy(context.request, (promise) => context.waitUntil(promise));
