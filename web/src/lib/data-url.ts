declare const __PLACARD_DATA_VERSION__: string;

/**
 * Returns the build-time content version injected by Vite, falling back to "dev"
 * when running outside Vite (e.g., direct Vitest unit tests).
 */
export function getDataVersion(): string {
  return typeof __PLACARD_DATA_VERSION__ === "string" && __PLACARD_DATA_VERSION__.length > 0
    ? __PLACARD_DATA_VERSION__
    : "dev";
}

/**
 * Appends a cache-busting query parameter to local static asset paths while
 * leaving inline data/blob and absolute external URLs untouched.
 */
export function versionedAssetUrl(path: string, version: string = getDataVersion()): string {
  if (
    !path ||
    path.startsWith("data:") ||
    path.startsWith("blob:") ||
    path.startsWith("http://") ||
    path.startsWith("https://")
  ) {
    return path;
  }
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}v=${encodeURIComponent(version)}`;
}

export function buildArtworkImageSrc(rawUrl: string): string {
  try {
    const url = new URL(rawUrl);
    if (
      url.protocol === "https:" &&
      url.hostname.toLowerCase() === "www.artic.edu" &&
      url.port === "" &&
      url.username === "" &&
      url.password === ""
    ) {
      return `/api/img?url=${encodeURIComponent(rawUrl)}`;
    }
  } catch {
    return rawUrl;
  }
  return rawUrl;
}
