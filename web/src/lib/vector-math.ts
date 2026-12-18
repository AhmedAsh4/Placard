import { VECTOR_DIMENSIONS } from "../types";

export interface TopKCandidate {
  index: number;
  clipScore: number;
}

export interface ScanOptions {
  topK: number;
  excludeIndex?: number;
  excludeIndices?: ReadonlySet<number> | null;
  filterMask?: Uint8Array | null;
}

// Exact normalization constants from Xenova/clip-vit-base-patch32/preprocessor_config.json
export const CLIP_IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073] as const;
export const CLIP_IMAGE_STD = [0.26862954, 0.26130258, 0.27577711] as const;

const LUT_R = new Float32Array(256);
const LUT_G = new Float32Array(256);
const LUT_B = new Float32Array(256);

for (let i = 0; i < 256; i += 1) {
  const unit = i / 255;
  LUT_R[i] = (unit - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0];
  LUT_G[i] = (unit - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1];
  LUT_B[i] = (unit - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2];
}

/**
 * Converts a 224x224 RGBA pixel buffer directly into a CLIP CHW [1, 3, H, W]
 * normalized Float32Array using precomputed 256-entry lookup tables (~0.2ms).
 */
export function rgbaToClipPixelValues(
  rgba: Uint8ClampedArray,
  width = 224,
  height = 224
): Float32Array {
  const pixelCount = width * height;
  if (rgba.length < pixelCount * 4) {
    throw new Error(
      `RGBA buffer too small: expected at least ${pixelCount * 4} bytes, got ${rgba.length}`
    );
  }

  const out = new Float32Array(pixelCount * 3);
  const gOffset = pixelCount;
  const bOffset = pixelCount * 2;

  for (let p = 0, rgbaIdx = 0; p < pixelCount; p += 1, rgbaIdx += 4) {
    out[p] = LUT_R[rgba[rgbaIdx]];
    out[gOffset + p] = LUT_G[rgba[rgbaIdx + 1]];
    out[bOffset + p] = LUT_B[rgba[rgbaIdx + 2]];
  }

  return out;
}

export function l2Normalize(vec: ArrayLike<number>): Float32Array {
  const out = new Float32Array(vec.length);
  let sumSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    const v = vec[i];
    if (!Number.isFinite(v)) {
      throw new Error(`Non-finite vector component at index ${i}`);
    }
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm < 1e-12) {
    throw new Error("Zero-norm vector cannot be normalized");
  }
  const invNorm = 1 / norm;
  for (let i = 0; i < vec.length; i += 1) {
    out[i] = vec[i] * invNorm;
  }
  return out;
}

/**
 * Canonical mean-centering transform matching scripts/ingest_met.py 1:1:
 *   1. L2-normalize raw CLIP vector
 *   2. Subtract dataset mean vector
 *   3. L2-normalize centered vector
 */
export function meanCenterAndNormalize(
  rawVec: ArrayLike<number>,
  meanVec: ArrayLike<number>
): Float32Array {
  if (rawVec.length !== meanVec.length) {
    throw new Error(
      `Dimension mismatch: vector length ${rawVec.length} !== mean length ${meanVec.length}`
    );
  }
  const unit = l2Normalize(rawVec);
  const centered = new Float32Array(unit.length);
  for (let i = 0; i < unit.length; i += 1) {
    centered[i] = unit[i] - meanVec[i];
  }
  return l2Normalize(centered);
}

/**
 * Dequantizes a single row from embeddings.bin and L2-normalizes it for
 * Walk the Gallery neighbor jumps (never subtract mean_vector again).
 */
export function extractRowVector(
  matrix: Int8Array,
  rowIndex: number,
  dims = VECTOR_DIMENSIONS,
  quantScale = 1.0
): Float32Array {
  const offset = rowIndex * dims;
  if (rowIndex < 0 || offset + dims > matrix.length) {
    throw new RangeError(
      `Row index ${rowIndex} out of bounds for matrix length ${matrix.length}`
    );
  }
  const scale = quantScale / 127;
  const raw = new Float32Array(dims);
  for (let j = 0; j < dims; j += 1) {
    raw[j] = matrix[offset + j] * scale;
  }
  return l2Normalize(raw);
}

/**
 * Combines a base unit query vector with a steering unit vector in shared CLIP space:
 *   normalize((1 - alpha) * base + alpha * steer)
 */
export function blendQueryVectors(
  baseUnit: ArrayLike<number>,
  steerUnit: ArrayLike<number>,
  steerWeight: number
): Float32Array {
  if (baseUnit.length !== steerUnit.length) {
    throw new Error(
      `Dimension mismatch: base length ${baseUnit.length} !== steer length ${steerUnit.length}`
    );
  }
  const alpha = Number.isFinite(steerWeight) ? Math.max(0, Math.min(1, steerWeight)) : 0;
  const baseWeight = 1 - alpha;
  const out = new Float32Array(baseUnit.length);
  for (let i = 0; i < baseUnit.length; i += 1) {
    out[i] = baseWeight * baseUnit[i] + alpha * steerUnit[i];
  }
  return l2Normalize(out);
}

/**
 * Averages multiple dequantized, L2-normalized rows from embeddings.bin into
 * a single unit centroid vector for collection-based gallery walks.
 */
export function averageRowVectors(
  matrix: Int8Array,
  rowIndices: readonly number[],
  dims = VECTOR_DIMENSIONS,
  quantScale = 1.0
): Float32Array {
  if (rowIndices.length === 0) {
    throw new Error("Cannot compute centroid of an empty row selection");
  }
  const acc = new Float32Array(dims);
  for (const rowIndex of rowIndices) {
    const rowVec = extractRowVector(matrix, rowIndex, dims, quantScale);
    for (let j = 0; j < dims; j += 1) {
      acc[j] += rowVec[j];
    }
  }
  return l2Normalize(acc);
}

/**
 * Unrolled 8-way exact linear scan over the row-major Int8Array matrix.
 */
export function scanInt8CosineTopK(
  queryUnit: Float32Array,
  matrix: Int8Array,
  count: number,
  dims: number,
  quantScale: number,
  options: ScanOptions
): TopKCandidate[] {
  const k = Math.max(1, Math.min(options.topK, count));
  if (count <= 0 || matrix.length < count * dims || queryUnit.length !== dims) {
    return [];
  }

  const excludeIndex = options.excludeIndex ?? -1;
  const excludeIndices = options.excludeIndices ?? null;
  const filterMask = options.filterMask ?? null;
  const scale = quantScale / 127;

  // Pre-scale query vector once instead of scaling every dot product
  const scaledQuery = new Float32Array(dims);
  for (let j = 0; j < dims; j += 1) {
    scaledQuery[j] = queryUnit[j] * scale;
  }

  const unrollLimit = dims - (dims % 8);
  const top: TopKCandidate[] = [];
  let minScore = -Infinity;

  for (let i = 0; i < count; i += 1) {
    if (i === excludeIndex) continue;
    if (excludeIndices?.has(i)) continue;
    if (filterMask && filterMask[i] === 0) continue;

    const offset = i * dims;
    let clipScore = 0;
    let j = 0;

    for (; j < unrollLimit; j += 8) {
      const base = offset + j;
      clipScore +=
        scaledQuery[j] * matrix[base] +
        scaledQuery[j + 1] * matrix[base + 1] +
        scaledQuery[j + 2] * matrix[base + 2] +
        scaledQuery[j + 3] * matrix[base + 3] +
        scaledQuery[j + 4] * matrix[base + 4] +
        scaledQuery[j + 5] * matrix[base + 5] +
        scaledQuery[j + 6] * matrix[base + 6] +
        scaledQuery[j + 7] * matrix[base + 7];
    }
    for (; j < dims; j += 1) {
      clipScore += scaledQuery[j] * matrix[offset + j];
    }

    if (top.length < k) {
      top.push({ index: i, clipScore });
      if (top.length === k) {
        top.sort((a, b) => b.clipScore - a.clipScore);
        minScore = top[top.length - 1].clipScore;
      }
    } else if (clipScore > minScore) {
      top[top.length - 1] = { index: i, clipScore };
      for (let p = top.length - 1; p > 0 && top[p].clipScore > top[p - 1].clipScore; p -= 1) {
        const tmp = top[p - 1];
        top[p - 1] = top[p];
        top[p] = tmp;
      }
      minScore = top[top.length - 1].clipScore;
    }
  }

  if (top.length < k) {
    top.sort((a, b) => b.clipScore - a.clipScore);
  }

  return top;
}

const NIBBLE_HI_LUT = new Int8Array(256);
const NIBBLE_LO_LUT = new Int8Array(256);
for (let b = 0; b < 256; b += 1) {
  NIBBLE_HI_LUT[b] = (b >> 4) - 8;
  NIBBLE_LO_LUT[b] = (b & 0x0f) - 8;
}

export interface UnpackedInt4Embeddings {
  matrix: Int8Array;
  rowScales: Float32Array;
}

/**
 * Unpacks per-row scaled packed int4 embeddings:
 *   [float32 rowScales[count]] + [uint8 packedNibbles[count * (dims / 2)]]
 * where each nibble stores (q + 8) for q in [-7, 7].
 */
export function unpackInt4RowEmbeddings(
  buffer: ArrayBuffer,
  count: number,
  dims = VECTOR_DIMENSIONS
): UnpackedInt4Embeddings {
  if (dims % 2 !== 0) {
    throw new Error(`Packed int4 dimensions must be even, got ${dims}`);
  }
  const halfDims = dims / 2;
  const scalesBytes = count * 4;
  const expectedBytes = scalesBytes + count * halfDims;
  if (count < 0 || buffer.byteLength < expectedBytes) {
    throw new Error(
      `Invalid int4 embedding buffer: expected >= ${expectedBytes} bytes, got ${buffer.byteLength}`
    );
  }

  const rowScales = new Float32Array(count);
  const view = new DataView(buffer);
  for (let i = 0; i < count; i += 1) {
    rowScales[i] = view.getFloat32(i * 4, true);
  }

  const packed = new Uint8Array(buffer, scalesBytes, count * halfDims);
  const matrix = new Int8Array(count * dims);
  for (let p = 0, outIdx = 0; p < packed.length; p += 1, outIdx += 2) {
    const byte = packed[p];
    matrix[outIdx] = NIBBLE_HI_LUT[byte];
    matrix[outIdx + 1] = NIBBLE_LO_LUT[byte];
  }

  return { matrix, rowScales };
}

/**
 * Dequantizes a single row from unpacked int4 matrix using its per-row scale
 * and L2-normalizes it for Walk the Gallery neighbor jumps.
 */
export function extractRowVectorScaled(
  matrix: Int8Array,
  rowIndex: number,
  rowScale: number,
  dims = VECTOR_DIMENSIONS,
  maxQuant = 7
): Float32Array {
  const offset = rowIndex * dims;
  if (rowIndex < 0 || offset + dims > matrix.length) {
    throw new RangeError(
      `Row index ${rowIndex} out of bounds for matrix length ${matrix.length}`
    );
  }
  const scale = rowScale / maxQuant;
  const raw = new Float32Array(dims);
  for (let j = 0; j < dims; j += 1) {
    raw[j] = matrix[offset + j] * scale;
  }
  return l2Normalize(raw);
}

/**
 * Averages multiple dequantized, L2-normalized rows from a per-row scaled matrix
 * into a single unit centroid vector for collection-based gallery walks.
 */
export function averageRowVectorsScaled(
  matrix: Int8Array,
  rowIndices: readonly number[],
  rowScales: Float32Array,
  dims = VECTOR_DIMENSIONS,
  maxQuant = 7
): Float32Array {
  if (rowIndices.length === 0) {
    throw new Error("Cannot compute centroid of an empty row selection");
  }
  const acc = new Float32Array(dims);
  for (const rowIndex of rowIndices) {
    const rowVec = extractRowVectorScaled(matrix, rowIndex, rowScales[rowIndex], dims, maxQuant);
    for (let j = 0; j < dims; j += 1) {
      acc[j] += rowVec[j];
    }
  }
  return l2Normalize(acc);
}

/**
 * Unrolled 8-way exact linear scan over unpacked int4 rows with per-row scales.
 */
export function scanInt4UnpackedCosineTopK(
  queryUnit: Float32Array,
  matrix: Int8Array,
  rowScales: Float32Array,
  count: number,
  dims: number,
  options: ScanOptions
): TopKCandidate[] {
  const k = Math.max(1, Math.min(options.topK, count));
  if (
    count <= 0 ||
    matrix.length < count * dims ||
    rowScales.length < count ||
    queryUnit.length !== dims
  ) {
    return [];
  }

  const excludeIndex = options.excludeIndex ?? -1;
  const excludeIndices = options.excludeIndices ?? null;
  const filterMask = options.filterMask ?? null;
  const invQuant = 1 / 7;

  const unrollLimit = dims - (dims % 8);
  const top: TopKCandidate[] = [];
  let minScore = -Infinity;

  for (let i = 0; i < count; i += 1) {
    if (i === excludeIndex) continue;
    if (excludeIndices?.has(i)) continue;
    if (filterMask && filterMask[i] === 0) continue;

    const offset = i * dims;
    let rawDot = 0;
    let j = 0;

    for (; j < unrollLimit; j += 8) {
      const base = offset + j;
      rawDot +=
        queryUnit[j] * matrix[base] +
        queryUnit[j + 1] * matrix[base + 1] +
        queryUnit[j + 2] * matrix[base + 2] +
        queryUnit[j + 3] * matrix[base + 3] +
        queryUnit[j + 4] * matrix[base + 4] +
        queryUnit[j + 5] * matrix[base + 5] +
        queryUnit[j + 6] * matrix[base + 6] +
        queryUnit[j + 7] * matrix[base + 7];
    }
    for (; j < dims; j += 1) {
      rawDot += queryUnit[j] * matrix[offset + j];
    }

    const clipScore = rawDot * (rowScales[i] * invQuant);

    if (top.length < k) {
      top.push({ index: i, clipScore });
      if (top.length === k) {
        top.sort((a, b) => b.clipScore - a.clipScore);
        minScore = top[top.length - 1].clipScore;
      }
    } else if (clipScore > minScore) {
      top[top.length - 1] = { index: i, clipScore };
      for (let p = top.length - 1; p > 0 && top[p].clipScore > top[p - 1].clipScore; p -= 1) {
        const tmp = top[p - 1];
        top[p - 1] = top[p];
        top[p] = tmp;
      }
      minScore = top[top.length - 1].clipScore;
    }
  }

  if (top.length < k) {
    top.sort((a, b) => b.clipScore - a.clipScore);
  }

  return top;
}

export type CalibrationMode = "photo" | "walk" | "vibe";

function normalizedLogistic(x: number, mid: number, k: number): number {
  const lo = 1 / (1 + Math.exp(k * mid));
  const hi = 1 / (1 + Math.exp(-k * (1 - mid)));
  return (1 / (1 + Math.exp(-k * (x - mid))) - lo) / (hi - lo);
}

/**
 * Calibrates raw similarity scores onto a gallery-friendly [58, 99]% scale
 * tailored to each search modality so strong CLIP matches land in 85%-96%.
 */
export function calibrateMatchPercent(
  score: number,
  mode: CalibrationMode = "photo"
): number {
  if (!Number.isFinite(score)) return 75;
  const clamped = Math.max(0, Math.min(1, score));
  let mapped: number;
  if (mode === "photo") {
    mapped = normalizedLogistic(clamped, 0.34, 7.0);
  } else if (mode === "walk") {
    mapped = normalizedLogistic(clamped, 0.5, 5.5);
  } else {
    mapped = clamped;
  }
  return Math.min(99, Math.max(58, Math.round(58 + mapped * 41)));
}
