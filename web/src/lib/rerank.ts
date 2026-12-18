import type { ArtworkRecord, RankedArtwork } from "../types";
import { calibrateMatchPercent } from "./vector-math";
import { computeMetadataBoost, tokenizeVibeQuery } from "./vibe-boost";

export interface LabColor {
  L: number;
  a: number;
  b: number;
}

export interface PhotoCandidateInput {
  index: number;
  clipScore: number;
  record: ArtworkRecord;
}

function srgbChannelToLinear(c255: number): number {
  const s = Math.max(0, Math.min(1, c255 / 255));
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace(/^#/, "").trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) {
    return [128, 120, 110];
  }
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

/**
 * Converts a #RRGGBB hex color to D65 CIELAB (L*, a*, b*).
 */
export function hexToLab(hex: string): LabColor {
  const [r8, g8, b8] = hexToRgb(hex);
  const r = srgbChannelToLinear(r8);
  const g = srgbChannelToLinear(g8);
  const b = srgbChannelToLinear(b8);

  // Linear sRGB -> XYZ (D65)
  const x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
  const y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.0;
  const z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;

  const f = (t: number): number =>
    t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;

  const fx = f(x);
  const fy = f(y);
  const fz = f(z);

  return {
    L: 116 * fy - 16,
    a: 500 * (fx - fy),
    b: 200 * (fy - fz),
  };
}

export function deltaE76(c1: LabColor, c2: LabColor): number {
  const dL = c1.L - c2.L;
  const da = c1.a - c2.a;
  const db = c1.b - c2.b;
  return Math.sqrt(dL * dL + da * da + db * db);
}

/**
 * Computes bidirectional best-match CIELAB Delta-E harmony in [0, 1].
 * Palettes do not need to share identical swatch ordering to score well.
 */
export function computePaletteHarmony(paletteA: string[], paletteB: string[]): number {
  if (paletteA.length === 0 || paletteB.length === 0) return 0.5;
  const labsA = paletteA.map(hexToLab);
  const labsB = paletteB.map(hexToLab);

  let total = 0;
  for (const a of labsA) {
    let best = Infinity;
    for (const b of labsB) {
      const d = deltaE76(a, b);
      if (d < best) best = d;
    }
    total += best;
  }
  for (const b of labsB) {
    let best = Infinity;
    for (const a of labsA) {
      const d = deltaE76(b, a);
      if (d < best) best = d;
    }
    total += best;
  }

  const meanDeltaE = total / (labsA.length + labsB.length);
  // Delta-E of 0 -> 1.0 harmony; Delta-E >= 85 -> ~0.0
  return Math.max(0, Math.min(1, 1 - meanDeltaE / 85));
}

export function computeAspectRatioMatch(ratioA: number, ratioB: number): number {
  if (!Number.isFinite(ratioA) || !Number.isFinite(ratioB) || ratioA <= 0 || ratioB <= 0) {
    return 0.5;
  }
  return Math.min(ratioA, ratioB) / Math.max(ratioA, ratioB);
}

/**
 * Reranker #2 (Photo Upload mode):
 *   finalScore = 0.80 * clipScore + 0.15 * colorHarmony + 0.05 * aspectRatioMatch
 */
export function rerankPhotoCandidates(
  candidates: PhotoCandidateInput[],
  photoPalette: string[],
  photoAspectRatio: number
): RankedArtwork[] {
  return candidates
    .map((c) => {
      const colorHarmony = computePaletteHarmony(photoPalette, c.record.palette);
      const aspectMatch = computeAspectRatioMatch(photoAspectRatio, c.record.aspectRatio);
      const score = 0.80 * c.clipScore + 0.15 * colorHarmony + 0.05 * aspectMatch;
      return {
        ...c.record,
        index: c.index,
        clipScore: c.clipScore,
        score,
        matchPercent: calibrateMatchPercent(score, "photo"),
      };
    })
    .sort((a, b) => b.score - a.score);
}

/**
 * Multimodal Steering reranker combining blended CLIP similarity with
 * tapered CIELAB/aspect cues (from the base photo) and metadata boost (from the steering text).
 */
export function rerankSteeredCandidates(
  candidates: PhotoCandidateInput[],
  steerText: string,
  steerWeight: number,
  photoPalette?: string[],
  photoAspectRatio?: number,
  baseMode: "photo" | "walk" = "photo"
): RankedArtwork[] {
  const trimmed = steerText.trim();
  const alpha = Number.isFinite(steerWeight) ? Math.max(0, Math.min(1, steerWeight)) : 0;

  if (!trimmed || alpha <= 0) {
    if (baseMode === "photo") {
      return rerankPhotoCandidates(candidates, photoPalette ?? [], photoAspectRatio ?? 1.0);
    }
    return candidates
      .map((c) => ({
        ...c.record,
        index: c.index,
        clipScore: c.clipScore,
        score: c.clipScore,
        matchPercent: calibrateMatchPercent(c.clipScore, "walk"),
      }))
      .sort((a, b) => b.score - a.score);
  }

  const tokens = tokenizeVibeQuery(trimmed);
  const useColor = baseMode === "photo" && Boolean(photoPalette && photoPalette.length > 0);
  const useAspect =
    baseMode === "photo" && typeof photoAspectRatio === "number" && photoAspectRatio > 0;

  const colorW = useColor ? 0.15 * (1 - alpha) : 0;
  const aspectW = useAspect ? 0.05 * (1 - alpha) : 0;
  const metaW = tokens.length > 0 ? 0.1 * alpha : 0;
  const clipW = 1 - colorW - aspectW - metaW;
  const calibrationMode = baseMode === "walk" ? "walk" : "photo";

  return candidates
    .map((c) => {
      const colorHarmony = useColor ? computePaletteHarmony(photoPalette!, c.record.palette) : 0;
      const aspectMatch = useAspect
        ? computeAspectRatioMatch(photoAspectRatio!, c.record.aspectRatio)
        : 0;
      const metaBoost = metaW > 0 ? computeMetadataBoost(tokens, c.record) : 0;
      const score =
        clipW * c.clipScore + colorW * colorHarmony + aspectW * aspectMatch + metaW * metaBoost;

      return {
        ...c.record,
        index: c.index,
        clipScore: c.clipScore,
        score,
        matchPercent: calibrateMatchPercent(score, calibrationMode),
      };
    })
    .sort((a, b) => b.score - a.score);
}
