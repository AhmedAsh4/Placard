import {
  applyAspectLock,
  clampCropRect,
  isFullCrop,
  MIN_CROP_SPAN,
  type NormalizedCropRect,
} from "./crop-math";

export interface CropModalControls {
  open: (
    source: File | string,
    initialCrop: NormalizedCropRect | null,
    trigger: HTMLElement | null
  ) => void;
  close: () => void;
}

export interface CropModalConfig {
  backdrop: HTMLElement;
  stage: HTMLElement;
  img: HTMLImageElement;
  cropBox: HTMLElement;
  presetButtons: HTMLButtonElement[];
  fullBtn: HTMLButtonElement;
  cancelBtn: HTMLButtonElement;
  applyBtn: HTMLButtonElement;
  openDialogFn: (backdrop: HTMLElement, focusTarget: HTMLElement, trigger: HTMLElement | null) => void;
  closeDialogFn: (backdrop: HTMLElement) => void;
  onApply: (crop: NormalizedCropRect | null) => void;
}

type DragMode =
  | { kind: "move"; startNx: number; startNy: number; origin: NormalizedCropRect }
  | { kind: "resize"; anchorX: number; anchorY: number }
  | { kind: "draw"; anchorX: number; anchorY: number; previous: NormalizedCropRect };

const DEFAULT_CROP: NormalizedCropRect = { x: 0, y: 0, width: 1, height: 1 };

export function createCropModalController(config: CropModalConfig): CropModalControls {
  const {
    backdrop,
    stage,
    img,
    cropBox,
    presetButtons,
    fullBtn,
    cancelBtn,
    applyBtn,
    openDialogFn,
    closeDialogFn,
    onApply,
  } = config;

  let currentRect: NormalizedCropRect = { ...DEFAULT_CROP };
  let aspectLock: number | null = null;
  let drag: DragMode | null = null;
  let activePointerId: number | null = null;
  let ownedObjectUrl: string | null = null;

  function revokeOwnedUrl(): void {
    if (ownedObjectUrl) {
      URL.revokeObjectURL(ownedObjectUrl);
      ownedObjectUrl = null;
    }
  }

  function getImageBounds() {
    const stageRect = stage.getBoundingClientRect();
    const natW = Math.max(1, img.naturalWidth || 1);
    const natH = Math.max(1, img.naturalHeight || 1);
    const scale = Math.min(stageRect.width / natW, stageRect.height / natH);
    const drawW = Math.max(1, natW * scale);
    const drawH = Math.max(1, natH * scale);
    const offsetX = (stageRect.width - drawW) / 2;
    const offsetY = (stageRect.height - drawH) / 2;
    return {
      stageRect,
      natW,
      natH,
      imgAspect: natW / natH,
      drawW,
      drawH,
      offsetX,
      offsetY,
    };
  }

  function renderBox(): void {
    if (!img.complete || img.naturalWidth === 0) return;
    const { drawW, drawH, offsetX, offsetY } = getImageBounds();
    const r = clampCropRect(currentRect);
    currentRect = r;
    cropBox.style.left = `${offsetX + r.x * drawW}px`;
    cropBox.style.top = `${offsetY + r.y * drawH}px`;
    cropBox.style.width = `${r.width * drawW}px`;
    cropBox.style.height = `${r.height * drawH}px`;
  }

  function updatePresetButtons(): void {
    for (const btn of presetButtons) {
      const raw = btn.getAttribute("data-aspect") ?? "free";
      const val = raw === "free" ? null : Number(raw);
      const isActive =
        (val === null && aspectLock === null) ||
        (val !== null && aspectLock !== null && Math.abs(val - aspectLock) < 0.01);
      btn.classList.toggle("active", isActive);
    }
  }

  function pointerToNorm(clientX: number, clientY: number): { nx: number; ny: number } {
    const { stageRect, offsetX, offsetY, drawW, drawH } = getImageBounds();
    const nx = Math.max(0, Math.min(1, (clientX - stageRect.left - offsetX) / drawW));
    const ny = Math.max(0, Math.min(1, (clientY - stageRect.top - offsetY) / drawH));
    return { nx, ny };
  }

  function computeAnchoredRect(
    anchorX: number,
    anchorY: number,
    curX: number,
    curY: number
  ): NormalizedCropRect {
    const signX = curX >= anchorX ? 1 : -1;
    const signY = curY >= anchorY ? 1 : -1;
    const maxW = signX > 0 ? 1 - anchorX : anchorX;
    const maxH = signY > 0 ? 1 - anchorY : anchorY;

    let width = Math.min(maxW, Math.max(MIN_CROP_SPAN, Math.abs(curX - anchorX)));
    let height = Math.min(maxH, Math.max(MIN_CROP_SPAN, Math.abs(curY - anchorY)));

    if (aspectLock !== null) {
      const { imgAspect } = getImageBounds();
      const normRatio = aspectLock / imgAspect;
      // Fit within [maxW, maxH] while respecting MIN_CROP_SPAN
      if (width / Math.max(1e-6, height) > normRatio) {
        height = width / normRatio;
        if (height > maxH) {
          height = maxH;
          width = height * normRatio;
        }
      } else {
        width = height * normRatio;
        if (width > maxW) {
          width = maxW;
          height = width / normRatio;
        }
      }
      if (width < MIN_CROP_SPAN) {
        width = Math.min(maxW, MIN_CROP_SPAN);
        height = Math.min(maxH, width / normRatio);
      }
      if (height < MIN_CROP_SPAN) {
        height = Math.min(maxH, MIN_CROP_SPAN);
        width = Math.min(maxW, height * normRatio);
      }
    }

    const x = signX > 0 ? anchorX : anchorX - width;
    const y = signY > 0 ? anchorY : anchorY - height;
    return clampCropRect({ x, y, width, height });
  }

  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const target = e.target as HTMLElement | null;
    const { nx, ny } = pointerToNorm(e.clientX, e.clientY);

    const handle = target?.getAttribute("data-handle");
    if (handle === "nw" || handle === "ne" || handle === "sw" || handle === "se") {
      const anchorX = handle.includes("w") ? currentRect.x + currentRect.width : currentRect.x;
      const anchorY = handle.includes("n") ? currentRect.y + currentRect.height : currentRect.y;
      drag = { kind: "resize", anchorX, anchorY };
    } else if (target === cropBox || (target && cropBox.contains(target))) {
      drag = { kind: "move", startNx: nx, startNy: ny, origin: { ...currentRect } };
    } else {
      drag = { kind: "draw", anchorX: nx, anchorY: ny, previous: { ...currentRect } };
    }

    activePointerId = e.pointerId;
    stage.setPointerCapture?.(e.pointerId);
    e.preventDefault();
  });

  stage.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== activePointerId) return;
    const { nx, ny } = pointerToNorm(e.clientX, e.clientY);

    if (drag.kind === "move") {
      const dx = nx - drag.startNx;
      const dy = ny - drag.startNy;
      currentRect = clampCropRect({
        x: drag.origin.x + dx,
        y: drag.origin.y + dy,
        width: drag.origin.width,
        height: drag.origin.height,
      });
    } else {
      currentRect = computeAnchoredRect(drag.anchorX, drag.anchorY, nx, ny);
    }
    renderBox();
  });

  function endDrag(e: PointerEvent): void {
    if (!drag || e.pointerId !== activePointerId) return;
    if (drag.kind === "draw") {
      const { nx, ny } = pointerToNorm(e.clientX, e.clientY);
      if (Math.abs(nx - drag.anchorX) < 0.03 && Math.abs(ny - drag.anchorY) < 0.03) {
        currentRect = drag.previous;
        renderBox();
      }
    }
    drag = null;
    activePointerId = null;
    if (stage.hasPointerCapture?.(e.pointerId)) {
      stage.releasePointerCapture(e.pointerId);
    }
  }

  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);

  presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const raw = btn.getAttribute("data-aspect") ?? "free";
      aspectLock = raw === "free" ? null : Number(raw);
      const { imgAspect } = getImageBounds();
      currentRect = applyAspectLock(currentRect, aspectLock, imgAspect);
      updatePresetButtons();
      renderBox();
    });
  });

  fullBtn.addEventListener("click", () => {
    aspectLock = null;
    currentRect = { ...DEFAULT_CROP };
    updatePresetButtons();
    renderBox();
  });

  function close(): void {
    drag = null;
    activePointerId = null;
    closeDialogFn(backdrop);
    revokeOwnedUrl();
  }

  cancelBtn.addEventListener("click", close);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) close();
  });

  applyBtn.addEventListener("click", () => {
    const selected = isFullCrop(currentRect) ? null : clampCropRect(currentRect);
    close();
    onApply(selected);
  });

  img.addEventListener("load", () => {
    renderBox();
  });

  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => {
      if (backdrop.classList.contains("open")) {
        renderBox();
      }
    });
    ro.observe(stage);
  }

  return {
    open(source, initialCrop, trigger) {
      revokeOwnedUrl();
      aspectLock = null;
      currentRect = initialCrop ? clampCropRect(initialCrop) : { ...DEFAULT_CROP };
      updatePresetButtons();

      if (typeof source === "string") {
        img.src = source;
      } else {
        ownedObjectUrl = URL.createObjectURL(source);
        img.src = ownedObjectUrl;
      }

      openDialogFn(backdrop, applyBtn, trigger);
      window.requestAnimationFrame(() => renderBox());
    },
    close,
  };
}
