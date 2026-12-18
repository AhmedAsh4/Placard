import type { ArtworkRecord, RankedArtwork } from "../types";
import {
  MUSEUM_DISPLAY_INFO,
  museumSlugFromObjectId,
  stripMuseumPrefix,
} from "./collection-codec";
import { buildExportImageSrc, isArtInstituteImageUrl } from "./data-url";

export { buildExportImageSrc };

export interface PlacardExportOptions {
  artwork: RankedArtwork;
  queryType: "image" | "vibe" | "artwork" | "collection";
  queryImage: string | null;
  queryVibeText: string;
  queryCollectionImages?: string[];
  steerLabel?: string;
}

function loadImageWithCors(src: string | null): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    if (!src) {
      resolve(null);
      return;
    }
    const img = new Image();
    img.referrerPolicy = "strict-origin-when-cross-origin";
    if (!src.startsWith("data:") && !src.startsWith("blob:")) {
      img.crossOrigin = "anonymous";
    }
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

async function loadExportImage(rawUrl: string | null): Promise<HTMLImageElement | null> {
  if (!rawUrl) return null;
  const primarySrc = buildExportImageSrc(rawUrl);
  const loaded = await loadImageWithCors(primarySrc);
  if (loaded) return loaded;
  if (isArtInstituteImageUrl(rawUrl) && primarySrc === rawUrl) {
    return loadImageWithCors(`/api/img?url=${encodeURIComponent(rawUrl)}`);
  }
  return null;
}

function drawContainImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  dx: number,
  dy: number,
  dw: number,
  dh: number,
  pad = 12
): void {
  const sw = img.naturalWidth || img.width;
  const sh = img.naturalHeight || img.height;
  if (sw <= 0 || sh <= 0) return;

  ctx.fillStyle = "#F6F4EF";
  ctx.fillRect(dx, dy, dw, dh);

  const availW = Math.max(1, dw - pad * 2);
  const availH = Math.max(1, dh - pad * 2);
  const scale = Math.min(availW / sw, availH / sh);
  const renderW = sw * scale;
  const renderH = sh * scale;
  const renderX = dx + (dw - renderW) / 2;
  const renderY = dy + (dh - renderH) / 2;

  ctx.drawImage(img, 0, 0, sw, sh, renderX, renderY, renderW, renderH);
  ctx.strokeStyle = "#E5E0D8";
  ctx.lineWidth = 1;
  ctx.strokeRect(renderX, renderY, renderW, renderH);
}

function drawWrappedText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
  lineHeight: number,
  maxLines: number
): number {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let current = "";

  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      if (current) lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);

  const visible = lines.slice(0, maxLines);
  if (lines.length > maxLines && visible.length > 0) {
    const last = visible[visible.length - 1];
    visible[visible.length - 1] = last.length > 3 ? `${last.slice(0, -1)}…` : `${last}…`;
  }

  visible.forEach((line, idx) => {
    ctx.fillText(line, x, y + idx * lineHeight);
  });

  return visible.length;
}

async function emitPngCanvas(
  canvas: HTMLCanvasElement,
  filename: string,
  shareTitle: string
): Promise<void> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Could not encode PNG"))),
      "image/png"
    );
  });

  const nav = navigator as Navigator & {
    canShare?: (data?: ShareData) => boolean;
    share?: (data?: ShareData) => Promise<void>;
  };

  if (typeof File === "function" && nav.canShare && nav.share) {
    const pngFile = new File([blob], filename, { type: "image/png" });
    if (nav.canShare({ files: [pngFile] })) {
      try {
        await nav.share({ files: [pngFile], title: shareTitle });
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        // Fallback cleanly to file download if Web Share fails
      }
    }
  }

  const blobUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.download = filename;
    link.href = blobUrl;
    link.click();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(blobUrl), 4000);
  }
}

/**
 * Generates a 1200x1500 (4:5) archival museum placard PNG on HTML5 Canvas.
 * Uses /api/img?url=... ONLY here so Canvas export never taints.
 */
export async function exportPlacardPng(options: PlacardExportOptions): Promise<void> {
  const {
    artwork,
    queryType,
    queryImage,
    queryVibeText,
    queryCollectionImages,
    steerLabel,
  } = options;

  if (document.fonts?.ready) {
    await document.fonts.ready;
  }

  const W = 1200;
  const H = 1500;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not create Canvas 2D context for placard export");
  }

  const collectionUrls =
    queryType === "collection" && queryCollectionImages?.length
      ? queryCollectionImages.slice(0, 4)
      : [];

  const [qImg, mImg, ...collectionImgs] = await Promise.all([
    loadExportImage(queryImage),
    loadExportImage(artwork.image),
    ...collectionUrls.map((url) => loadExportImage(url)),
  ]);

  // Museum plaster background
  ctx.fillStyle = "#F6F4EF";
  ctx.fillRect(0, 0, W, H);

  // Outer hairline border
  ctx.strokeStyle = "#E5E0D8";
  ctx.lineWidth = 2;
  ctx.strokeRect(36, 36, W - 72, H - 72);

  const slug = artwork.museum ?? museumSlugFromObjectId(artwork.id);
  const museumInfo = MUSEUM_DISPLAY_INFO[slug];
  const museumHeader = (artwork.museumName ?? museumInfo.name).toUpperCase();
  const rawId = stripMuseumPrefix(artwork.id);

  // Top header
  ctx.fillStyle = "#1C1B19";
  ctx.font = '500 22px "IBM Plex Mono", monospace';
  ctx.fillText("PLACARD", 72, 92);

  ctx.fillStyle = "#9E4735";
  ctx.font = '500 19px "IBM Plex Mono", monospace';
  ctx.textAlign = "right";
  ctx.fillText(`${artwork.matchPercent}% MATCH · ${museumHeader}`, W - 72, 92);
  ctx.textAlign = "left";

  const frameY = 140;
  const frameW = 500;
  const frameH = 620;
  const leftX = 72;
  const rightX = W - 72 - frameW;

  for (const x of [leftX, rightX]) {
    ctx.fillStyle = "#FCFBF8";
    ctx.fillRect(x, frameY, frameW, frameH);
    ctx.strokeStyle = "#E5E0D8";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, frameY, frameW, frameH);
  }

  const innerX = leftX + 24;
  const innerY = frameY + 24;
  const innerW = frameW - 48;
  const innerH = frameH - 48;

  if (queryType === "collection") {
    const validImgs = collectionImgs.filter((im): im is HTMLImageElement => Boolean(im));
    ctx.fillStyle = "#F6F4EF";
    ctx.fillRect(innerX, innerY, innerW, innerH);
    if (validImgs.length === 1) {
      drawContainImage(ctx, validImgs[0], innerX, innerY, innerW, innerH);
    } else if (validImgs.length > 1) {
      const gap = 10;
      const cols = 2;
      const rows = validImgs.length > 2 ? 2 : 1;
      const cellW = (innerW - gap * (cols + 1)) / cols;
      const cellH = (innerH - gap * (rows + 1)) / rows;
      validImgs.forEach((im, idx) => {
        const col = idx % 2;
        const row = Math.floor(idx / 2);
        const cx = innerX + gap + col * (cellW + gap);
        const cy = innerY + gap + row * (cellH + gap);
        drawContainImage(ctx, im, cx, cy, cellW, cellH, 6);
      });
    } else {
      ctx.fillStyle = "#6E6A63";
      ctx.font = '400 18px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("SAVED COLLECTION", leftX + frameW / 2, frameY + frameH / 2);
      ctx.textAlign = "left";
    }
  } else if (qImg && queryType !== "vibe") {
    drawContainImage(ctx, qImg, innerX, innerY, innerW, innerH);
  } else {
    ctx.fillStyle = "#F6F4EF";
    ctx.fillRect(innerX, innerY, innerW, innerH);
    ctx.fillStyle = "#1C1B19";
    ctx.font = 'italic 36px "Instrument Serif", Georgia, serif';
    ctx.textAlign = "center";
    drawWrappedText(
      ctx,
      `"${queryVibeText}"`,
      leftX + frameW / 2,
      frameY + frameH / 2 - 20,
      frameW - 96,
      44,
      4
    );
    ctx.textAlign = "left";
  }

  if (mImg) {
    drawContainImage(ctx, mImg, rightX + 24, frameY + 24, innerW, innerH);
  } else {
    ctx.fillStyle = "#F6F4EF";
    ctx.fillRect(rightX + 24, frameY + 24, innerW, innerH);
    ctx.fillStyle = "#6E6A63";
    ctx.font = '400 18px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    ctx.fillText("IMAGE UNAVAILABLE", rightX + frameW / 2, frameY + frameH / 2);
    ctx.textAlign = "left";
  }

  // Color Harmony Strip
  const stripY = 810;
  const stripW = W - 144;
  const palette =
    artwork.palette.length > 0
      ? artwork.palette
      : ["#1C1B19", "#6E6A63", "#9E4735", "#C9B9A2", "#ECE6DA"];
  const swW = stripW / palette.length;
  palette.forEach((hex, i) => {
    ctx.fillStyle = hex;
    ctx.fillRect(72 + i * swW, stripY, swW, 38);
  });
  ctx.strokeStyle = "#E5E0D8";
  ctx.strokeRect(72, stripY, stripW, 38);

  // Museum Wall Placard Box
  const pY = 890;
  const pH = 490;
  ctx.fillStyle = "#FCFBF8";
  ctx.fillRect(72, pY, stripW, pH);
  ctx.strokeStyle = "#E5E0D8";
  ctx.strokeRect(72, pY, stripW, pH);

  ctx.fillStyle = "#1C1B19";
  ctx.font = 'italic 52px "Instrument Serif", Georgia, serif';
  const titleLines = drawWrappedText(ctx, artwork.title, 112, pY + 84, stripW - 80, 56, 2);

  const artistY = pY + 84 + titleLines * 56 + 6;
  ctx.font = '500 24px "IBM Plex Mono", monospace';
  drawWrappedText(ctx, artwork.artist, 112, artistY, stripW - 80, 32, 1);

  const ruleY = artistY + 32;
  ctx.strokeStyle = "#E5E0D8";
  ctx.beginPath();
  ctx.moveTo(112, ruleY);
  ctx.lineTo(W - 112, ruleY);
  ctx.stroke();

  ctx.font = '400 20px "IBM Plex Mono", monospace';
  const baseMetaRows: Array<[string, string]> = [
    ["DATE", artwork.date || "Undated"],
    ["CULTURE", artwork.culture || "—"],
    ["MEDIUM", artwork.medium || "—"],
  ];
  let rowY = ruleY + 46;
  for (const [k, v] of baseMetaRows) {
    ctx.fillStyle = "#6E6A63";
    ctx.fillText(k, 112, rowY);
    ctx.fillStyle = "#1C1B19";
    const maxLines = k === "MEDIUM" ? 2 : 1;
    const usedLines = drawWrappedText(ctx, v, 300, rowY, stripW - 240, 26, maxLines);
    rowY += usedLines * 26 + 16;
  }

  ctx.fillStyle = "#6E6A63";
  ctx.fillText("CATALOGUE", 112, rowY);
  ctx.fillStyle = "#1C1B19";
  drawWrappedText(
    ctx,
    `${museumInfo.shortName.toUpperCase()} NO. ${rawId}`,
    300,
    rowY,
    stripW - 240,
    26,
    1
  );

  ctx.fillStyle = "#6E6A63";
  ctx.font = '400 17px "IBM Plex Mono", monospace';
  ctx.fillText("GENERATED LOCALLY · PLACARD ARCHIVAL EDITION", 112, pY + 452);

  if (steerLabel && steerLabel.trim()) {
    const cleanSteer = steerLabel.trim().slice(0, 32);
    ctx.fillStyle = "#9E4735";
    ctx.textAlign = "right";
    ctx.fillText(`STEERED · "${cleanSteer}"`, W - 112, pY + 452);
    ctx.textAlign = "left";
  }

  await emitPngCanvas(canvas, `placard-${artwork.id}.png`, artwork.title);
}

/**
 * Exports up to 24 saved works as a multi-card archival museum contact sheet PNG.
 */
export async function exportContactSheetPng(
  artworks: ArtworkRecord[],
  subtitle?: string
): Promise<void> {
  if (artworks.length === 0) {
    throw new Error("No artworks selected for contact sheet export");
  }

  if (document.fonts?.ready) {
    await document.fonts.ready;
  }

  const visible = artworks.slice(0, 24);
  const cols = visible.length <= 2 ? visible.length : 3;
  const rows = Math.ceil(visible.length / cols);

  const W = 1600;
  const margin = 64;
  const gap = 28;
  const headerH = 130;
  const footerH = 74;
  const cellH = 540;
  const H = headerH + rows * cellH + Math.max(0, rows - 1) * gap + footerH;
  const cellW = (W - margin * 2 - gap * (cols - 1)) / cols;

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not create Canvas 2D context for contact sheet");
  }

  const loadedImgs = await Promise.all(
    visible.map((art) => loadExportImage(art.image))
  );

  // Warm museum plaster background & hairline frame
  ctx.fillStyle = "#F6F4EF";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "#E5E0D8";
  ctx.lineWidth = 2;
  ctx.strokeRect(32, 32, W - 64, H - 64);

  // Header
  ctx.fillStyle = "#1C1B19";
  ctx.font = '500 22px "IBM Plex Mono", monospace';
  ctx.fillText("PLACARD", margin, 88);

  const rightHeader = subtitle?.trim() || `CURATED GALLERY · ${visible.length} WORKS`;
  ctx.fillStyle = "#9E4735";
  ctx.textAlign = "right";
  ctx.fillText(rightHeader.toUpperCase(), W - margin, 88);
  ctx.textAlign = "left";

  visible.forEach((art, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const x = margin + col * (cellW + gap);
    const y = headerH + row * (cellH + gap);

    ctx.fillStyle = "#FCFBF8";
    ctx.fillRect(x, y, cellW, cellH);
    ctx.strokeStyle = "#E5E0D8";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, cellW, cellH);

    const thumbPad = 18;
    const thumbX = x + thumbPad;
    const thumbY = y + thumbPad;
    const thumbW = cellW - thumbPad * 2;
    const thumbH = 336;
    const img = loadedImgs[idx];
    if (img) {
      drawContainImage(ctx, img, thumbX, thumbY, thumbW, thumbH, 10);
    } else {
      ctx.fillStyle = "#F6F4EF";
      ctx.fillRect(thumbX, thumbY, thumbW, thumbH);
      ctx.fillStyle = "#6E6A63";
      ctx.font = '400 15px "IBM Plex Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("IMAGE UNAVAILABLE", thumbX + thumbW / 2, thumbY + thumbH / 2);
      ctx.textAlign = "left";
    }

    // Mini 5-swatch palette strip
    const palY = thumbY + thumbH + 14;
    const palH = 14;
    const pal =
      art.palette.length > 0
        ? art.palette
        : ["#1C1B19", "#6E6A63", "#9E4735", "#C9B9A2", "#ECE6DA"];
    const swW = thumbW / pal.length;
    pal.forEach((hex, sIdx) => {
      ctx.fillStyle = hex;
      ctx.fillRect(thumbX + sIdx * swW, palY, swW, palH);
    });
    ctx.strokeStyle = "#E5E0D8";
    ctx.lineWidth = 1;
    ctx.strokeRect(thumbX, palY, thumbW, palH);

    // Title + Artist/Date + Met No.
    ctx.fillStyle = "#1C1B19";
    ctx.font = 'italic 28px "Instrument Serif", Georgia, serif';
    const titleLines = drawWrappedText(ctx, art.title, thumbX, palY + 52, thumbW, 32, 2);

    const metaY = palY + 52 + titleLines * 32 + 4;
    const dateSuffix = art.date && art.date !== "Undated" ? ` · ${art.date}` : "";
    ctx.fillStyle = "#6E6A63";
    ctx.font = '400 15px "IBM Plex Mono", monospace';
    drawWrappedText(ctx, `${art.artist}${dateSuffix}`, thumbX, metaY, thumbW, 20, 1);

    const cardSlug = art.museum ?? museumSlugFromObjectId(art.id);
    const cardMuseumShort = MUSEUM_DISPLAY_INFO[cardSlug].shortName.toUpperCase();
    const cardRawId = stripMuseumPrefix(art.id);
    ctx.fillStyle = "#9E4735";
    ctx.font = '500 14px "IBM Plex Mono", monospace';
    ctx.fillText(
      `${art.department.toUpperCase()} · ${cardMuseumShort} NO. ${cardRawId}`,
      thumbX,
      y + cellH - 20
    );
  });

  // Footer
  ctx.fillStyle = "#6E6A63";
  ctx.font = '400 15px "IBM Plex Mono", monospace';
  ctx.fillText("OPEN ACCESS MUSEUM ARCHIVE · GENERATED LOCALLY", margin, H - 46);

  await emitPngCanvas(canvas, "placard-collection.png", "Placard Curated Gallery");
}
