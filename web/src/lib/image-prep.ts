import {
  cropRectToSourcePixels,
  isFullCrop,
  type NormalizedCropRect,
} from "./crop-math";
import { extractDominantPaletteFromRgba } from "./palette";
import { rgbaToClipPixelValues } from "./vector-math";

export { extractDominantPaletteFromRgba };

export interface PreparedPhoto {
  previewUrl: string;
  aspectRatio: number;
  palette: string[];
  pixelValues: Float32Array;
  naturalWidth: number;
  naturalHeight: number;
  crop: NormalizedCropRect | null;
}

const CLIP_INPUT_SIZE = 224;
const PREVIEW_MAX_EDGE = 1000;
const NEUTRAL_BG: readonly [number, number, number] = [184, 178, 168];

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (!url.startsWith("data:") && !url.startsWith("blob:") && !url.startsWith("/")) {
      img.crossOrigin = "anonymous";
    }
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Unsupported or corrupt image file"));
    img.src = url;
  });
}

function compositeTransparentRgba(rgba: Uint8ClampedArray): Uint8ClampedArray {
  let transparentCount = 0;
  const totalPixels = rgba.length / 4;
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] < 128) transparentCount += 1;
  }
  if (totalPixels === 0 || transparentCount <= totalPixels * 0.02) {
    return rgba;
  }

  const out = new Uint8ClampedArray(rgba.length);
  const [bgR, bgG, bgB] = NEUTRAL_BG;
  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3] / 255;
    if (a >= 0.996) {
      out[i] = rgba[i];
      out[i + 1] = rgba[i + 1];
      out[i + 2] = rgba[i + 2];
      out[i + 3] = 255;
    } else {
      const inv = 1 - a;
      out[i] = Math.round(rgba[i] * a + bgR * inv);
      out[i + 1] = Math.round(rgba[i + 1] * a + bgG * inv);
      out[i + 2] = Math.round(rgba[i + 2] * a + bgB * inv);
      out[i + 3] = 255;
    }
  }
  return out;
}

async function renderCroppedPreviewUrl(
  source: CanvasImageSource,
  sx: number,
  sy: number,
  sw: number,
  sh: number
): Promise<string> {
  const scale = Math.min(1, PREVIEW_MAX_EDGE / Math.max(1, sw, sh));
  const outW = Math.max(1, Math.round(sw * scale));
  const outH = Math.max(1, Math.round(sh * scale));

  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not acquire 2D canvas context for crop preview");
  }
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, outW, outH);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Could not encode cropped preview"))),
      "image/jpeg",
      0.92
    );
  });
  return URL.createObjectURL(blob);
}

/**
 * Decodes a File or image URL, optionally crops to a normalized sub-region,
 * prepares the 224x224 CLIP LUT tensor, and extracts a white-backdrop-aware palette.
 */
export async function preparePhotoRegion(
  sourceInput: File | string,
  crop: NormalizedCropRect | null = null
): Promise<PreparedPhoto> {
  const hasExplicitCrop = !isFullCrop(crop);
  let tempObjectUrl: string | null = null;
  let previewUrl: string | null = null;
  let bitmap: ImageBitmap | null = null;

  try {
    let source: CanvasImageSource;
    let srcW: number;
    let srcH: number;

    if (typeof sourceInput === "string") {
      const img = await loadImageElement(sourceInput);
      source = img;
      srcW = img.naturalWidth || img.width;
      srcH = img.naturalHeight || img.height;
      if (!hasExplicitCrop) {
        previewUrl = sourceInput;
      }
    } else if (typeof createImageBitmap === "function") {
      bitmap = await createImageBitmap(sourceInput);
      source = bitmap;
      srcW = bitmap.width;
      srcH = bitmap.height;
      if (!hasExplicitCrop) {
        previewUrl = URL.createObjectURL(sourceInput);
      }
    } else {
      tempObjectUrl = URL.createObjectURL(sourceInput);
      const img = await loadImageElement(tempObjectUrl);
      source = img;
      srcW = img.naturalWidth || img.width;
      srcH = img.naturalHeight || img.height;
      if (!hasExplicitCrop) {
        previewUrl = tempObjectUrl;
        tempObjectUrl = null;
      }
    }

    const { sx, sy, sw, sh, aspectRatio } = cropRectToSourcePixels(srcW, srcH, crop);

    const canvas = document.createElement("canvas");
    canvas.width = CLIP_INPUT_SIZE;
    canvas.height = CLIP_INPUT_SIZE;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Could not acquire 2D canvas context");
    }

    if (hasExplicitCrop) {
      // Preserve the entire user-selected focus box without clipping edges
      const fitScale = Math.min(
        CLIP_INPUT_SIZE / Math.max(1, sw),
        CLIP_INPUT_SIZE / Math.max(1, sh)
      );
      const drawW = sw * fitScale;
      const drawH = sh * fitScale;
      const offsetX = (CLIP_INPUT_SIZE - drawW) / 2;
      const offsetY = (CLIP_INPUT_SIZE - drawH) / 2;
      ctx.clearRect(0, 0, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE);
      ctx.drawImage(source, sx, sy, sw, sh, offsetX, offsetY, drawW, drawH);
      previewUrl = await renderCroppedPreviewUrl(source, sx, sy, sw, sh);
    } else {
      const coverScale = Math.max(
        CLIP_INPUT_SIZE / Math.max(1, sw),
        CLIP_INPUT_SIZE / Math.max(1, sh)
      );
      const drawW = sw * coverScale;
      const drawH = sh * coverScale;
      const offsetX = (CLIP_INPUT_SIZE - drawW) / 2;
      const offsetY = (CLIP_INPUT_SIZE - drawH) / 2;
      ctx.drawImage(source, sx, sy, sw, sh, offsetX, offsetY, drawW, drawH);
    }

    const imageData = ctx.getImageData(0, 0, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE);
    const palette = extractDominantPaletteFromRgba(
      imageData.data,
      CLIP_INPUT_SIZE,
      CLIP_INPUT_SIZE
    );
    const composited = compositeTransparentRgba(imageData.data);
    const pixelValues = rgbaToClipPixelValues(composited, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE);

    if (!previewUrl) {
      throw new Error("Could not prepare image preview URL");
    }

    return {
      previewUrl,
      aspectRatio,
      palette,
      pixelValues,
      naturalWidth: srcW,
      naturalHeight: srcH,
      crop: hasExplicitCrop ? crop : null,
    };
  } catch (err) {
    if (previewUrl && previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }
    throw err;
  } finally {
    bitmap?.close();
    if (tempObjectUrl) {
      URL.revokeObjectURL(tempObjectUrl);
    }
  }
}

/**
 * Decodes an uploaded File via createImageBitmap + zero-copy Object URL,
 * cover-crops (or crops to a selected sub-region) onto a 224x224 canvas,
 * and extracts a dominant k-means palette & CLIP LUT tensor.
 */
export function prepareUploadedPhoto(
  file: File,
  crop: NormalizedCropRect | null = null
): Promise<PreparedPhoto> {
  return preparePhotoRegion(file, crop);
}
