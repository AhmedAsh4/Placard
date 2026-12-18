import type { ArtworkRecord, MuseumSlug } from "../types";

export const MAX_SHARED_COLLECTION_IDS = 24;

const FALLBACK_PALETTE = ["#1C1B19", "#6E6A63", "#9E4735", "#C9B9A2", "#ECE6DA"];
const OBJECT_ID_RE = /^(?:(aic|cma|nga):)?\d+$/i;

export const MUSEUM_DISPLAY_INFO: Record<
  MuseumSlug,
  { name: string; shortName: string; linkLabel: string }
> = {
  met: { name: "The Metropolitan Museum of Art", shortName: "Met", linkLabel: "The Met" },
  aic: { name: "Art Institute of Chicago", shortName: "AIC", linkLabel: "Art Institute" },
  cma: { name: "Cleveland Museum of Art", shortName: "CMA", linkLabel: "Cleveland Museum" },
  nga: { name: "National Gallery of Art", shortName: "NGA", linkLabel: "National Gallery" },
};

export function museumSlugFromObjectId(id: string): MuseumSlug {
  const lower = id.trim().toLowerCase();
  if (lower.startsWith("aic:")) return "aic";
  if (lower.startsWith("cma:")) return "cma";
  if (lower.startsWith("nga:")) return "nga";
  return "met";
}

export function stripMuseumPrefix(id: string): string {
  const idx = id.indexOf(":");
  return idx === -1 ? id : id.slice(idx + 1);
}

function normalizeCollectionId(raw: string): string | null {
  const trimmed = raw.trim();
  if (!OBJECT_ID_RE.test(trimmed)) return null;
  const idx = trimmed.indexOf(":");
  if (idx === -1) return trimmed;
  return `${trimmed.slice(0, idx).toLowerCase()}:${trimmed.slice(idx + 1)}`;
}

function hexLuminance(hex: string): number {
  const clean = hex.replace(/^#/, "").trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return 128;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function encodeCollectionParam(ids: readonly string[]): string {
  const seen = new Set<string>();
  const valid: string[] = [];
  for (const raw of ids) {
    const id = normalizeCollectionId(raw);
    if (!id || seen.has(id)) continue;
    seen.add(id);
    valid.push(id);
    if (valid.length >= MAX_SHARED_COLLECTION_IDS) break;
  }
  return valid.join(",");
}

export function decodeCollectionParam(raw: string | null): string[] {
  if (!raw) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(",")) {
    const id = normalizeCollectionId(part);
    if (!id || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
    if (out.length >= MAX_SHARED_COLLECTION_IDS) break;
  }
  return out;
}

export function mergeCollectionPalettes(artworks: readonly ArtworkRecord[]): string[] {
  const pool: Array<{ hex: string; lum: number }> = [];
  const seen = new Set<string>();

  for (const art of artworks) {
    for (const rawHex of art.palette ?? []) {
      const upper = rawHex.trim().toUpperCase();
      if (!/^#[0-9A-F]{6}$/.test(upper) || seen.has(upper)) continue;
      seen.add(upper);
      pool.push({ hex: upper, lum: hexLuminance(upper) });
    }
  }

  if (pool.length === 0) {
    return [...FALLBACK_PALETTE];
  }

  pool.sort((a, b) => a.lum - b.lum);
  if (pool.length <= 5) {
    const out = pool.map((p) => p.hex);
    while (out.length < 5) out.push(out[out.length - 1]);
    return out;
  }

  const sampled: string[] = [];
  for (let i = 0; i < 5; i += 1) {
    const idx = Math.min(pool.length - 1, Math.floor(((i + 0.5) / 5) * pool.length));
    sampled.push(pool[idx].hex);
  }
  return sampled;
}
