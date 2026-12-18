const DATA_VERSION = "__PLACARD_DATA_VERSION__";
const SHELL_CACHE = `placard-shell-${DATA_VERSION}`;
const DATA_CACHE = `placard-data-${DATA_VERSION}`;
const RUNTIME_CACHE = "placard-runtime-v1";
const ACTIVE_CACHES = new Set([SHELL_CACHE, DATA_CACHE, RUNTIME_CACHE]);

function versioned(path) {
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}v=${encodeURIComponent(DATA_VERSION)}`;
}

const SHELL_PRECACHE = [
  "/",
  "/privacy",
  "/manifest.webmanifest",
  "/icons/icon.svg",
  "/icons/icon-192.png",
  versioned("/samples/tabby-cat.jpg"),
  versioned("/samples/rainy-window.jpg"),
  versioned("/samples/morning-espresso.jpg"),
  versioned("/samples/portrait-study.jpg"),
];

const DATA_PRECACHE = [
  versioned("/data/manifest.json"),
  versioned("/data/samples.json"),
];

async function precacheUrls(cacheName, urls) {
  const cache = await caches.open(cacheName);
  await Promise.allSettled(
    urls.map(async (url) => {
      const existing = await cache.match(url);
      if (existing) return;
      const res = await fetch(url);
      if (res && res.ok && res.status === 200) {
        await cache.put(url, res);
      }
    })
  );
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    Promise.all([
      precacheUrls(SHELL_CACHE, SHELL_PRECACHE),
      precacheUrls(DATA_CACHE, DATA_PRECACHE),
    ]).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith("placard-") && !ACTIVE_CACHES.has(key))
            .map((key) => caches.delete(key))
        )
      )
      .then(() => self.clients.claim())
  );
});

async function cacheFirst(request, cacheName) {
  const cache = await caches.open(cacheName);
  const hit = await cache.match(request);
  if (hit) return hit;

  const res = await fetch(request);
  if (res && res.ok && res.status === 200) {
    await cache.put(request, res.clone());
  }
  return res;
}

function navigationCacheKey(pathname) {
  if (pathname === "/" || pathname === "/index.html") {
    return "/";
  }
  if (pathname === "/privacy" || pathname === "/privacy/" || pathname === "/privacy.html") {
    return "/privacy";
  }
  return null;
}

async function networkFirstNavigation(request) {
  const cache = await caches.open(SHELL_CACHE);
  const url = new URL(request.url);
  const cacheKey = navigationCacheKey(url.pathname);
  try {
    const res = await fetch(request);
    if (cacheKey !== null && res && res.ok && res.status === 200) {
      await cache.put(cacheKey, res.clone());
    }
    return res;
  } catch (err) {
    if (cacheKey !== null) {
      const cached = (await cache.match(cacheKey)) || (await cache.match(request));
      if (cached) return cached;
      if (cacheKey === "/privacy") {
        const homeFallback = await cache.match("/");
        if (homeFallback) return homeFallback;
      }
    } else {
      const cached = await cache.match(request);
      if (cached) return cached;
    }
    throw err;
  }
}

async function staleWhileRevalidate(request, cacheName) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);

  const networkPromise = fetch(request)
    .then(async (res) => {
      if (res && res.ok && res.status === 200) {
        await cache.put(request, res.clone());
      }
      return res;
    })
    .catch(() => null);

  if (cached) {
    return cached;
  }
  const networkRes = await networkPromise;
  if (networkRes) {
    return networkRes;
  }
  return fetch(request);
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;
  if (request.headers.has("range")) return;

  let url;
  try {
    url = new URL(request.url);
  } catch {
    return;
  }

  if (url.protocol !== "http:" && url.protocol !== "https:") return;

  const isSameOrigin = url.origin === self.location.origin;

  if (isSameOrigin) {
    if (url.pathname.startsWith("/api/")) {
      return;
    }
    if (url.pathname.startsWith("/data/")) {
      event.respondWith(cacheFirst(request, DATA_CACHE));
      return;
    }
    if (
      url.pathname.startsWith("/assets/") ||
      url.pathname.startsWith("/samples/") ||
      url.pathname.startsWith("/icons/") ||
      url.pathname === "/manifest.webmanifest"
    ) {
      event.respondWith(cacheFirst(request, SHELL_CACHE));
      return;
    }
    if (request.mode === "navigate") {
      event.respondWith(networkFirstNavigation(request));
      return;
    }
    return;
  }

  const host = url.hostname.toLowerCase();
  if (
    host === "cdn.jsdelivr.net" ||
    host === "huggingface.co" ||
    host === "hf.co" ||
    host.endsWith(".hf.co")
  ) {
    event.respondWith(cacheFirst(request, RUNTIME_CACHE));
    return;
  }

  if (host === "fonts.googleapis.com" || host === "fonts.gstatic.com") {
    event.respondWith(staleWhileRevalidate(request, RUNTIME_CACHE));
  }
});
