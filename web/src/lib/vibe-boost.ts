import type { ArtworkRecord, RankedArtwork } from "../types";
import { calibrateMatchPercent } from "./vector-math";

export interface VibeCandidateInput {
  index: number;
  clipScore: number;
  record: ArtworkRecord;
}

const STOP_WORDS = new Set([
  "a",
  "an",
  "the",
  "of",
  "in",
  "on",
  "with",
  "by",
  "and",
  "or",
  "for",
  "to",
  "from",
]);

export function tokenizeVibeQuery(queryText: string): string[] {
  return Array.from(
    new Set(
      queryText
        .toLowerCase()
        .replace(/[^a-z0-9\s-]/g, " ")
        .split(/\s+/)
        .map((t) => t.trim())
        .filter((t) => t.length >= 3 && !STOP_WORDS.has(t))
    )
  );
}

export function computeMetadataBoost(queryTokens: string[], record: ArtworkRecord): number {
  if (queryTokens.length === 0) return 0;

  const primaryField = `${record.era} ${record.medium} ${record.culture} ${record.department}`.toLowerCase();
  const titleArtistField = `${record.title} ${record.artist}`.toLowerCase();

  let weightedHits = 0;
  for (const token of queryTokens) {
    if (primaryField.includes(token)) {
      weightedHits += 1.0;
    } else if (titleArtistField.includes(token)) {
      weightedHits += 0.7;
    }
  }

  return Math.min(1, weightedHits / queryTokens.length);
}

/**
 * Client-side Vibe reranker (0 Workers AI calls):
 * Combines min-max normalized CLIP text-image cosine (0.82)
 * with lightweight era/medium/culture/title token overlap (0.18).
 */
export function applyVibeMetadataBoost(
  candidates: VibeCandidateInput[],
  queryText: string
): RankedArtwork[] {
  if (candidates.length === 0) return [];

  const tokens = tokenizeVibeQuery(queryText);
  let minClip = Infinity;
  let maxClip = -Infinity;
  for (const c of candidates) {
    if (c.clipScore < minClip) minClip = c.clipScore;
    if (c.clipScore > maxClip) maxClip = c.clipScore;
  }
  const denom = Math.max(maxClip - minClip, 0.06);

  return candidates
    .map((c) => {
      const clipNorm = Math.max(0, 1 - (maxClip - c.clipScore) / denom);
      const metaBoost = computeMetadataBoost(tokens, c.record);
      const score = tokens.length > 0 ? 0.82 * clipNorm + 0.18 * metaBoost : clipNorm;
      return {
        ...c.record,
        index: c.index,
        clipScore: c.clipScore,
        score,
        matchPercent: calibrateMatchPercent(score, "vibe"),
      };
    })
    .sort((a, b) => b.score - a.score);
}
