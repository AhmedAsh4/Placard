import { describe, expect, it } from "vitest";
import {
  decodeCollectionParam,
  encodeCollectionParam,
  MAX_SHARED_COLLECTION_IDS,
  mergeCollectionPalettes,
  museumSlugFromObjectId,
  stripMuseumPrefix,
} from "../web/src/lib/collection-codec";
import {
  applyAspectLock,
  clampCropRect,
  cropRectToSourcePixels,
  isFullCrop,
  MIN_CROP_SPAN,
} from "../web/src/lib/crop-math";
import type { ArtworkRecord } from "../web/src/types";

function makeWork(id: string, palette: string[]): ArtworkRecord {
  return {
    id,
    title: `Work ${id}`,
    artist: "Master",
    date: "1880",
    medium: "Oil",
    culture: "French",
    department: "Paintings",
    era: "19th-20th c.",
    image: `https://images.metmuseum.org/CRDImages/ep/web-large/${id}.jpg`,
    url: `https://www.metmuseum.org/art/collection/search/${id}`,
    aspectRatio: 1.0,
    palette,
  };
}

describe("crop-math", () => {
  it("clamps crop boxes safely within [0, 1] and enforces minimum span", () => {
    expect(clampCropRect({ x: -0.2, y: 0.95, width: 0.02, height: 0.5 })).toEqual({
      x: 0,
      y: 0.5,
      width: MIN_CROP_SPAN,
      height: 0.5,
    });
    expect(clampCropRect({ x: Number.NaN, y: 0, width: 1, height: 1 })).toEqual({
      x: 0,
      y: 0,
      width: 1,
      height: 1,
    });
  });

  it("detects full-frame crops and maps sub-regions to exact source pixels", () => {
    expect(isFullCrop(null)).toBe(true);
    expect(isFullCrop({ x: 0, y: 0, width: 1, height: 1 })).toBe(true);
    expect(isFullCrop({ x: 0.1, y: 0.1, width: 0.5, height: 0.5 })).toBe(false);

    expect(cropRectToSourcePixels(1000, 800, null)).toEqual({
      sx: 0,
      sy: 0,
      sw: 1000,
      sh: 800,
      aspectRatio: 1.25,
    });

    expect(cropRectToSourcePixels(1000, 800, { x: 0.25, y: 0.25, width: 0.5, height: 0.5 })).toEqual({
      sx: 250,
      sy: 200,
      sw: 500,
      sh: 400,
      aspectRatio: 1.25,
    });
  });

  it("applies 1:1 and 4:5 aspect locks accurately in pixel space", () => {
    const imgW = 1600;
    const imgH = 800;
    const imgAspect = imgW / imgH; // 2.0

    const square = applyAspectLock({ x: 0.2, y: 0.2, width: 0.5, height: 0.5 }, 1, imgAspect);
    const squarePx = cropRectToSourcePixels(imgW, imgH, square);
    expect(squarePx.aspectRatio).toBeCloseTo(1.0, 2);

    const portrait = applyAspectLock({ x: 0.2, y: 0.2, width: 0.5, height: 0.5 }, 0.8, imgAspect);
    const portraitPx = cropRectToSourcePixels(imgW, imgH, portrait);
    expect(portraitPx.aspectRatio).toBeCloseTo(0.8, 2);

    const free = applyAspectLock({ x: 0.1, y: 0.2, width: 0.3, height: 0.4 }, null, imgAspect);
    expect(free).toEqual({ x: 0.1, y: 0.2, width: 0.3, height: 0.4 });
  });
});

describe("collection-codec", () => {
  it("encodes and decodes deduplicated multi-museum IDs capped at 24", () => {
    const ids = Array.from({ length: 30 }, (_, i) => String(1000 + i));
    const encoded = encodeCollectionParam([
      "436535",
      "AIC:28560",
      "cma:94979",
      "nga:17387",
      "bad-id",
      "aic:28560",
      ...ids,
    ]);
    const decoded = decodeCollectionParam(encoded);

    expect(decoded).toHaveLength(MAX_SHARED_COLLECTION_IDS);
    expect(decoded.slice(0, 4)).toEqual(["436535", "aic:28560", "cma:94979", "nga:17387"]);
    expect(decoded).not.toContain("bad-id");
    expect(decodeCollectionParam(null)).toEqual([]);
    expect(decodeCollectionParam("abc,12x,436535,cma:94979,436535")).toEqual([
      "436535",
      "cma:94979",
    ]);

    expect(museumSlugFromObjectId("436535")).toBe("met");
    expect(museumSlugFromObjectId("aic:28560")).toBe("aic");
    expect(museumSlugFromObjectId("cma:94979")).toBe("cma");
    expect(museumSlugFromObjectId("nga:17387")).toBe("nga");
    expect(stripMuseumPrefix("436535")).toBe("436535");
    expect(stripMuseumPrefix("aic:28560")).toBe("28560");
  });

  it("merges collection palettes dark-to-light into 5 swatches", () => {
    const works = [
      makeWork("1", ["#101010", "#303030", "#606060", "#A0A0A0", "#E0E0E0"]),
      makeWork("2", ["#201010", "#503020", "#9E4735", "#C9B9A2", "#ECE6DA"]),
    ];
    const merged = mergeCollectionPalettes(works);
    expect(merged).toHaveLength(5);
    expect(merged.every((hex) => /^#[0-9A-F]{6}$/.test(hex))).toBe(true);
  });
});
