export interface NormalizedCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SourcePixelCrop {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
  aspectRatio: number;
}

export const MIN_CROP_SPAN = 0.08;

export function clampCropRect(rect: NormalizedCropRect): NormalizedCropRect {
  if (
    !Number.isFinite(rect.x) ||
    !Number.isFinite(rect.y) ||
    !Number.isFinite(rect.width) ||
    !Number.isFinite(rect.height)
  ) {
    return { x: 0, y: 0, width: 1, height: 1 };
  }

  const width = Math.max(MIN_CROP_SPAN, Math.min(1, rect.width));
  const height = Math.max(MIN_CROP_SPAN, Math.min(1, rect.height));
  const x = Math.max(0, Math.min(1 - width, rect.x));
  const y = Math.max(0, Math.min(1 - height, rect.y));

  return { x, y, width, height };
}

export function isFullCrop(rect: NormalizedCropRect | null): boolean {
  if (!rect) return true;
  return (
    rect.x <= 0.005 &&
    rect.y <= 0.005 &&
    rect.width >= 0.99 &&
    rect.height >= 0.99
  );
}

export function cropRectToSourcePixels(
  srcW: number,
  srcH: number,
  crop: NormalizedCropRect | null
): SourcePixelCrop {
  const safeW = Math.max(1, Math.round(srcW));
  const safeH = Math.max(1, Math.round(srcH));

  if (!crop || isFullCrop(crop)) {
    return {
      sx: 0,
      sy: 0,
      sw: safeW,
      sh: safeH,
      aspectRatio: Number((safeW / safeH).toFixed(3)),
    };
  }

  const clamped = clampCropRect(crop);
  const sx = Math.min(safeW - 1, Math.max(0, Math.round(clamped.x * safeW)));
  const sy = Math.min(safeH - 1, Math.max(0, Math.round(clamped.y * safeH)));
  const sw = Math.max(1, Math.min(safeW - sx, Math.round(clamped.width * safeW)));
  const sh = Math.max(1, Math.min(safeH - sy, Math.round(clamped.height * safeH)));

  return {
    sx,
    sy,
    sw,
    sh,
    aspectRatio: Number((sw / sh).toFixed(3)),
  };
}

export function applyAspectLock(
  rect: NormalizedCropRect,
  targetAspect: number | null,
  imgAspect: number
): NormalizedCropRect {
  const clamped = clampCropRect(rect);
  if (
    targetAspect === null ||
    !Number.isFinite(targetAspect) ||
    targetAspect <= 0 ||
    !Number.isFinite(imgAspect) ||
    imgAspect <= 0
  ) {
    return clamped;
  }

  const normRatio = targetAspect / imgAspect;
  const cx = clamped.x + clamped.width / 2;
  const cy = clamped.y + clamped.height / 2;

  const area = Math.max(MIN_CROP_SPAN * MIN_CROP_SPAN, clamped.width * clamped.height);
  let hn = Math.sqrt(area / normRatio);
  let wn = hn * normRatio;

  if (wn < MIN_CROP_SPAN) {
    wn = MIN_CROP_SPAN;
    hn = wn / normRatio;
  }
  if (hn < MIN_CROP_SPAN) {
    hn = MIN_CROP_SPAN;
    wn = hn * normRatio;
  }

  const fitScale = Math.min(1, 1 / wn, 1 / hn);
  wn *= fitScale;
  hn *= fitScale;

  return clampCropRect({
    x: cx - wn / 2,
    y: cy - hn / 2,
    width: wn,
    height: hn,
  });
}
