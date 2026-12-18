import { describe, expect, it } from "vitest";
import { extractDominantPaletteFromRgba } from "../web/src/lib/palette";
import {
  computeAspectRatioMatch,
  computePaletteHarmony,
  rerankPhotoCandidates,
  rerankSteeredCandidates,
} from "../web/src/lib/rerank";
import {
  averageRowVectors,
  averageRowVectorsScaled,
  blendQueryVectors,
  calibrateMatchPercent,
  CLIP_IMAGE_MEAN,
  CLIP_IMAGE_STD,
  extractRowVector,
  extractRowVectorScaled,
  l2Normalize,
  meanCenterAndNormalize,
  rgbaToClipPixelValues,
  scanInt4UnpackedCosineTopK,
  scanInt8CosineTopK,
  unpackInt4RowEmbeddings,
} from "../web/src/lib/vector-math";
import { applyVibeMetadataBoost } from "../web/src/lib/vibe-boost";
import type { ArtworkRecord } from "../web/src/types";

function makeRecord(overrides: Partial<ArtworkRecord> & { id: string }): ArtworkRecord {
  return {
    title: "Untitled Study",
    artist: "Anonymous Master",
    date: "1880",
    medium: "Oil on canvas",
    culture: "French",
    department: "Paintings",
    era: "19th-20th c.",
    image: `https://images.metmuseum.org/CRDImages/ep/web-large/${overrides.id}.jpg`,
    url: `https://www.metmuseum.org/art/collection/search/${overrides.id}`,
    aspectRatio: 0.8,
    palette: ["#1F1916", "#463327", "#7A543E", "#C79E7B", "#EAE0CE"],
    ...overrides,
  };
}

function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) {
    s += a[i] * b[i];
  }
  return s;
}

describe("vector-math", () => {
  it("meanCenterAndNormalize is scale-invariant and produces unit length", () => {
    const raw = new Array(512).fill(0).map((_, i) => Math.sin(i + 1) + 0.3);
    const scaled = raw.map((x) => x * 7.5);
    const mean = new Array(512).fill(0).map((_, i) => Math.cos(i + 2) * 0.02);

    const out1 = meanCenterAndNormalize(raw, mean);
    const out2 = meanCenterAndNormalize(scaled, mean);

    const norm = Math.sqrt(dot(out1, out1));
    expect(norm).toBeCloseTo(1.0, 5);
    expect(dot(out1, out2)).toBeCloseTo(1.0, 5);
  });

  it("rejects zero-norm vectors", () => {
    expect(() => l2Normalize([0, 0, 0, 0])).toThrow();
  });

  it("scans Int8Array with high quantization fidelity, excludeIndex, and department filterMask", () => {
    const dims = 512;
    const count = 4;

    // Build 4 distinct unit vectors
    const rawVectors: Float32Array[] = [];
    for (let r = 0; r < count; r += 1) {
      const v = new Float32Array(dims);
      for (let j = 0; j < dims; j += 1) {
        v[j] = Math.sin((r + 1) * (j + 3) * 0.17);
      }
      rawVectors.push(l2Normalize(v));
    }

    let quantScale = 0;
    for (const v of rawVectors) {
      for (let j = 0; j < dims; j += 1) {
        quantScale = Math.max(quantScale, Math.abs(v[j]));
      }
    }

    const matrix = new Int8Array(count * dims);
    for (let r = 0; r < count; r += 1) {
      for (let j = 0; j < dims; j += 1) {
        matrix[r * dims + j] = Math.max(
          -127,
          Math.min(127, Math.round((rawVectors[r][j] / quantScale) * 127))
        );
      }
    }

    // Round-trip dequantization fidelity check (Walk the Gallery row extraction)
    const row2 = extractRowVector(matrix, 2, dims, quantScale);
    expect(dot(row2, rawVectors[2])).toBeGreaterThan(0.995);

    // Scan using row 2 as Walk the Gallery source, excluding index 2 itself
    const hits = scanInt8CosineTopK(row2, matrix, count, dims, quantScale, {
      topK: 4,
      excludeIndex: 2,
    });
    expect(hits.map((h) => h.index)).not.toContain(2);
    expect(hits).toHaveLength(3);

    // Filter mask allowing only rows 0 and 3
    const mask = new Uint8Array([1, 0, 0, 1]);
    const filteredHits = scanInt8CosineTopK(row2, matrix, count, dims, quantScale, {
      topK: 4,
      filterMask: mask,
    });
    expect(filteredHits.map((h) => h.index).sort()).toEqual([0, 3]);

    // Parity check: 8x-unrolled dot product matches scalar reference dot product
    for (const hit of hits) {
      let scalar = 0;
      const offset = hit.index * dims;
      for (let j = 0; j < dims; j += 1) {
        scalar += row2[j] * matrix[offset + j] * (quantScale / 127);
      }
      expect(hit.clipScore).toBeCloseTo(scalar, 6);
    }
  });

  it("rgbaToClipPixelValues writes exact CLIP normalized CHW channels", () => {
    const width = 2;
    const height = 2;
    // Pixels: [0,0,0], [255,255,255], [123,45,200], [64,128,192]
    const rgba = new Uint8ClampedArray([
      0, 0, 0, 255,
      255, 255, 255, 255,
      123, 45, 200, 255,
      64, 128, 192, 255,
    ]);
    const tensor = rgbaToClipPixelValues(rgba, width, height);
    expect(tensor).toHaveLength(width * height * 3);

    const plane = width * height;
    // Pixel 0 (black)
    expect(tensor[0]).toBeCloseTo((0 - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0], 5);
    expect(tensor[plane]).toBeCloseTo((0 - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1], 5);
    expect(tensor[plane * 2]).toBeCloseTo((0 - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2], 5);

    // Pixel 1 (white)
    expect(tensor[1]).toBeCloseTo((1 - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0], 5);
    expect(tensor[plane + 1]).toBeCloseTo((1 - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1], 5);
    expect(tensor[plane * 2 + 1]).toBeCloseTo((1 - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2], 5);

    // Pixel 2 (123, 45, 200)
    expect(tensor[2]).toBeCloseTo((123 / 255 - CLIP_IMAGE_MEAN[0]) / CLIP_IMAGE_STD[0], 5);
    expect(tensor[plane + 2]).toBeCloseTo((45 / 255 - CLIP_IMAGE_MEAN[1]) / CLIP_IMAGE_STD[1], 5);
    expect(tensor[plane * 2 + 2]).toBeCloseTo((200 / 255 - CLIP_IMAGE_MEAN[2]) / CLIP_IMAGE_STD[2], 5);
  });
});

describe("CIELAB visual reranker", () => {
  it("computes 1.0 palette harmony even when swatch order differs", () => {
    const palA = ["#1E242B", "#536270", "#D9A760"];
    const palB = ["#D9A760", "#1E242B", "#536270"];
    expect(computePaletteHarmony(palA, palB)).toBeCloseTo(1.0, 5);
  });

  it("computes aspect ratio match accurately", () => {
    expect(computeAspectRatioMatch(0.8, 0.8)).toBeCloseTo(1.0, 5);
    expect(computeAspectRatioMatch(1.0, 2.0)).toBeCloseTo(0.5, 5);
  });

  it("reranks close CLIP matches by CIELAB palette harmony + aspect ratio", () => {
    const photoPalette = ["#1C2229", "#313F4D", "#586978", "#B8AC96", "#DBA963"];
    const photoRatio = 0.75;

    const wrongPalette = makeRecord({
      id: "100",
      aspectRatio: 1.8,
      palette: ["#FF2222", "#FF8800", "#FFFF00", "#00FF00", "#FFFFFF"],
    });
    const matchingPalette = makeRecord({
      id: "101",
      aspectRatio: 0.75,
      palette: [...photoPalette],
    });

    const ranked = rerankPhotoCandidates(
      [
        { index: 0, clipScore: 0.52, record: wrongPalette },
        { index: 1, clipScore: 0.5, record: matchingPalette },
      ],
      photoPalette,
      photoRatio
    );

    expect(ranked[0].id).toBe("101");
    expect(ranked[0].score).toBeGreaterThan(ranked[1].score);
    expect(ranked[0].clipScore).toBeCloseTo(0.5, 5);
  });
});

describe("Client-side Vibe metadata boost", () => {
  it("boosts artworks whose era/medium/culture/title match the vibe query", () => {
    const generic = makeRecord({
      id: "200",
      title: "Landscape Sketch",
      medium: "Oil on canvas",
      culture: "Dutch",
      era: "17th-18th c.",
      department: "Paintings",
    });
    const exactVibe = makeRecord({
      id: "201",
      title: "Parade Burgonet with Etched Scrolls",
      medium: "Etched steel and gold",
      culture: "Italian, Milan",
      era: "Medieval & Renaissance",
      department: "Armor & Objects",
    });

    const ranked = applyVibeMetadataBoost(
      [
        { index: 0, clipScore: 0.41, record: generic },
        { index: 1, clipScore: 0.405, record: exactVibe },
      ],
      "ceremonial etched steel"
    );

    expect(ranked[0].id).toBe("201");
    expect(ranked[0].score).toBeGreaterThan(ranked[1].score);
  });
});

describe("calibrateMatchPercent", () => {
  it("calibrates realistic centered-CLIP photo scores above 80% monotonically in [58, 99]", () => {
    const samples = [0.0, 0.2, 0.35, 0.49, 0.55, 0.68, 0.95, 1.0];
    const pcts = samples.map((s) => calibrateMatchPercent(s, "photo"));
    for (let i = 1; i < pcts.length; i += 1) {
      expect(pcts[i]).toBeGreaterThanOrEqual(pcts[i - 1]);
    }
    expect(pcts[0]).toBe(58);
    expect(calibrateMatchPercent(0.2, "photo")).toBe(67);
    expect(calibrateMatchPercent(0.49, "photo")).toBe(88);
    expect(calibrateMatchPercent(0.55, "photo")).toBe(91);
    expect(calibrateMatchPercent(0.68, "photo")).toBe(96);
    expect(calibrateMatchPercent(0.95, "photo")).toBe(99);
    expect(pcts[pcts.length - 1]).toBe(99);
  });

  it("calibrates walk and vibe modes within [58, 99] monotonically", () => {
    expect(calibrateMatchPercent(0.0, "walk")).toBe(58);
    expect(calibrateMatchPercent(0.76, "walk")).toBe(93);
    expect(calibrateMatchPercent(0.98, "walk")).toBe(99);

    expect(calibrateMatchPercent(0.0, "vibe")).toBe(58);
    expect(calibrateMatchPercent(0.5, "vibe")).toBe(79);
    expect(calibrateMatchPercent(1.0, "vibe")).toBe(99);
    expect(calibrateMatchPercent(Number.NaN, "photo")).toBe(75);
  });
});

describe("extractDominantPaletteFromRgba", () => {
  it("recovers dominant tonal clusters while resisting isolated outlier pixels", () => {
    const w = 40;
    const h = 40;
    const data = new Uint8ClampedArray(w * h * 4);
    const bands: Array<[number, number, number]> = [
      [16, 20, 28],
      [60, 72, 92],
      [130, 88, 60],
      [188, 152, 110],
      [238, 228, 210],
    ];

    for (let y = 0; y < h; y += 1) {
      const band = bands[Math.min(4, Math.floor((y / h) * 5))];
      for (let x = 0; x < w; x += 1) {
        const idx = (y * w + x) * 4;
        data[idx] = band[0];
        data[idx + 1] = band[1];
        data[idx + 2] = band[2];
        data[idx + 3] = 255;
      }
    }
    // Single bright green outlier at [4, 4] should not hijack the 5-band palette
    const outlierIdx = (4 * w + 4) * 4;
    data[outlierIdx] = 0;
    data[outlierIdx + 1] = 255;
    data[outlierIdx + 2] = 0;

    const expected = ["#10141C", "#3C485C", "#82583C", "#BC986E", "#EEE4D2"];
    const palette = extractDominantPaletteFromRgba(data, w, h, 5);
    expect(palette).toHaveLength(5);
    expect(palette).not.toContain("#00FF00");
    expect(computePaletteHarmony(palette, expected)).toBeGreaterThan(0.99);
    expect(palette[0]).toBe("#10141C");
    expect(palette[4]).toBe("#EEE4D2");
  });

  it("down-weights pure/near-white studio cutout backdrops so subject pigments dominate", () => {
    const w = 40;
    const h = 40;
    const data = new Uint8ClampedArray(w * h * 4);
    const subjectColors: Array<[number, number, number]> = [
      [95, 58, 42],
      [196, 146, 48],
      [84, 38, 128],
    ];

    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = (y * w + x) * 4;
        const inSubject = x >= 11 && x < 29 && y >= 10 && y < 32;
        if (inSubject) {
          const band = subjectColors[(y - 10) % subjectColors.length];
          data[idx] = band[0];
          data[idx + 1] = band[1];
          data[idx + 2] = band[2];
        } else {
          const jitter = (x + y) % 2 === 0 ? 255 : 250;
          data[idx] = jitter;
          data[idx + 1] = jitter;
          data[idx + 2] = jitter;
        }
        data[idx + 3] = 255;
      }
    }

    const palette = extractDominantPaletteFromRgba(data, w, h, 5);
    expect(palette).toHaveLength(5);

    const nearWhiteSwatches = palette.filter((hex) => {
      const r = parseInt(hex.slice(1, 3), 16);
      const g = parseInt(hex.slice(3, 5), 16);
      const b = parseInt(hex.slice(5, 7), 16);
      return Math.min(r, g, b) >= 238 && Math.max(r, g, b) - Math.min(r, g, b) <= 15;
    });
    expect(nearWhiteSwatches.length).toBeLessThanOrEqual(1);
    expect(computePaletteHarmony(palette, ["#5F3A2A", "#C49230", "#542680"])).toBeGreaterThan(0.75);
  });
});

describe("multimodal steering & collection centroid math", () => {
  it("blendQueryVectors interpolates smoothly on the unit hypersphere", () => {
    const base = new Float32Array(512);
    const steer = new Float32Array(512);
    base[0] = 1;
    steer[1] = 1;

    const zero = blendQueryVectors(base, steer, 0);
    expect(dot(zero, base)).toBeCloseTo(1.0, 5);

    const full = blendQueryVectors(base, steer, 1);
    expect(dot(full, steer)).toBeCloseTo(1.0, 5);

    const half = blendQueryVectors(base, steer, 0.5);
    expect(Math.sqrt(dot(half, half))).toBeCloseTo(1.0, 5);
    expect(dot(half, base)).toBeCloseTo(dot(half, steer), 5);
  });

  it("averageRowVectors and scanInt8CosineTopK exclude Set indices cleanly", () => {
    const dims = 16;
    const count = 4;
    const rows = [
      l2Normalize([1, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      l2Normalize([0, 0, 1, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      l2Normalize([0.7, 0.1, 0.7, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      l2Normalize([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ];

    const quantScale = 1.0;
    const matrix = new Int8Array(count * dims);
    for (let r = 0; r < count; r += 1) {
      for (let j = 0; j < dims; j += 1) {
        matrix[r * dims + j] = Math.round(rows[r][j] * 127);
      }
    }

    const centroid = averageRowVectors(matrix, [0, 1], dims, quantScale);
    expect(Math.sqrt(dot(centroid, centroid))).toBeCloseTo(1.0, 5);

    const hits = scanInt8CosineTopK(centroid, matrix, count, dims, quantScale, {
      topK: 4,
      excludeIndices: new Set([0, 1]),
    });
    expect(hits.map((h) => h.index)).toEqual([2, 3]);
    expect(hits[0].clipScore).toBeGreaterThan(hits[1].clipScore);
  });

  it("rerankSteeredCandidates shifts preference toward steering metadata as weight increases", () => {
    const basePalette = ["#1C2229", "#313F4D", "#586978", "#B8AC96", "#DBA963"];
    const matchingPaletteWork = makeRecord({
      id: "300",
      title: "Calm Harbor",
      medium: "Oil on canvas",
      palette: [...basePalette],
      aspectRatio: 1.0,
    });
    const stormyMarbleWork = makeRecord({
      id: "301",
      title: "Stormy Sea Vessel",
      medium: "Watercolor on paper",
      era: "19th-20th c.",
      palette: ["#FF2222", "#FF8800", "#FFFF00", "#00FF00", "#FFFFFF"],
      aspectRatio: 1.8,
    });

    const unsteered = rerankSteeredCandidates(
      [
        { index: 0, clipScore: 0.5, record: matchingPaletteWork },
        { index: 1, clipScore: 0.51, record: stormyMarbleWork },
      ],
      "stormy watercolor",
      0,
      basePalette,
      1.0,
      "photo"
    );
    expect(unsteered[0].id).toBe("300");

    const steered = rerankSteeredCandidates(
      [
        { index: 0, clipScore: 0.5, record: matchingPaletteWork },
        { index: 1, clipScore: 0.51, record: stormyMarbleWork },
      ],
      "stormy watercolor",
      0.85,
      basePalette,
      1.0,
      "photo"
    );
    expect(steered[0].id).toBe("301");
  });
});

describe("packed int4-row sharded vector math", () => {
  it("unpacks int4-row buffers and preserves high cosine fidelity, scaling, and masks", () => {
    const dims = 512;
    const count = 4;
    const unitRows: Float32Array[] = [];
    for (let r = 0; r < count; r += 1) {
      const raw = new Float32Array(dims);
      for (let j = 0; j < dims; j += 1) {
        raw[j] = Math.sin((r + 2) * (j + 1) * 0.13) + (r === 1 && j === 0 ? 1.5 : 0);
      }
      unitRows.push(l2Normalize(raw));
    }

    const scales = new Float32Array(count);
    const packedBytes = new Uint8Array(count * (dims / 2));
    for (let r = 0; r < count; r += 1) {
      let maxAbs = 0;
      for (let j = 0; j < dims; j += 1) {
        maxAbs = Math.max(maxAbs, Math.abs(unitRows[r][j]));
      }
      scales[r] = maxAbs;
      for (let j = 0; j < dims; j += 2) {
        const qHi = Math.max(-7, Math.min(7, Math.round((unitRows[r][j] / maxAbs) * 7)));
        const qLo = Math.max(-7, Math.min(7, Math.round((unitRows[r][j + 1] / maxAbs) * 7)));
        packedBytes[r * (dims / 2) + j / 2] = ((qHi + 8) << 4) | (qLo + 8);
      }
    }

    const combined = new Uint8Array(count * 4 + packedBytes.length);
    combined.set(new Uint8Array(scales.buffer), 0);
    combined.set(packedBytes, count * 4);

    const { matrix, rowScales } = unpackInt4RowEmbeddings(combined.buffer, count, dims);
    expect(rowScales).toHaveLength(count);
    expect(matrix).toHaveLength(count * dims);

    const recoveredRow1 = extractRowVectorScaled(matrix, 1, rowScales[1], dims);
    expect(dot(recoveredRow1, unitRows[1])).toBeGreaterThan(0.985);

    const centroid = averageRowVectorsScaled(matrix, [0, 2], rowScales, dims);
    expect(Math.sqrt(dot(centroid, centroid))).toBeCloseTo(1.0, 5);

    const hits = scanInt4UnpackedCosineTopK(unitRows[1], matrix, rowScales, count, dims, {
      topK: 4,
      excludeIndices: new Set([1]),
      filterMask: new Uint8Array([1, 1, 0, 1]),
    });
    expect(hits.map((h) => h.index).sort()).toEqual([0, 3]);
    expect(hits[0].clipScore).toBeGreaterThanOrEqual(hits[1].clipScore);
  });
});
