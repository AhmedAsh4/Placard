import "./styles/tokens.css";
import "./styles/main.css";

import {
  decodeCollectionParam,
  encodeCollectionParam,
  mergeCollectionPalettes,
  MUSEUM_DISPLAY_INFO,
  museumSlugFromObjectId,
  stripMuseumPrefix,
} from "./lib/collection-codec";
import { isFullCrop, type NormalizedCropRect } from "./lib/crop-math";
import { createCropModalController } from "./lib/crop-modal";
import { buildArtworkImageSrc, versionedAssetUrl } from "./lib/data-url";
import {
  clearSavedArtworks,
  listSavedArtworks,
  removeSavedArtwork,
  saveArtwork,
  saveArtworksBulk,
  type SavedArtwork,
} from "./lib/gallery-store";
import { preparePhotoRegion, prepareUploadedPhoto } from "./lib/image-prep";
import { exportContactSheetPng, exportPlacardPng } from "./lib/placard-export";
import { initPwa, promptPwaInstall, type PwaState } from "./lib/pwa";
import {
  CURATOR_DEPARTMENTS,
  CURATOR_ERAS,
  MUSEUM_SLUGS,
  type ArtworkRecord,
  type DepartmentFilter,
  type EraFilter,
  type MuseumFilter,
  type MuseumShardDescriptor,
  type MuseumSlug,
  type RankedArtwork,
  type SamplePolaroid,
  type SamplesBundle,
  type WorkerRequestPayload,
  type WorkerResponse,
} from "./types";

const CATEGORIES: readonly DepartmentFilter[] = ["All", ...CURATOR_DEPARTMENTS];
const ENABLED_MUSEUMS_STORAGE_KEY = "placard.museums.v1";

function loadEnabledMuseumsFromStorage(): MuseumSlug[] {
  try {
    const raw = window.localStorage.getItem(ENABLED_MUSEUMS_STORAGE_KEY);
    if (!raw) return [...MUSEUM_SLUGS];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [...MUSEUM_SLUGS];
    const valid = parsed.filter((s): s is MuseumSlug =>
      typeof s === "string" && (MUSEUM_SLUGS as readonly string[]).includes(s)
    );
    return valid.length > 0 ? valid : [...MUSEUM_SLUGS];
  } catch {
    return [...MUSEUM_SLUGS];
  }
}

function saveEnabledMuseumsToStorage(slugs: readonly MuseumSlug[]): void {
  try {
    window.localStorage.setItem(ENABLED_MUSEUMS_STORAGE_KEY, JSON.stringify(slugs));
  } catch {
    // Ignore storage quota errors
  }
}

interface WalkSnapshot {
  label: string;
  queryType: "image" | "vibe" | "artwork" | "collection";
  queryImage: string | null;
  queryAlt: string;
  queryVibeText: string;
  queryPalette: string[];
  queryAspectRatio: number;
  queryCollectionArtworks: ArtworkRecord[];
  steerText: string;
  steerWeight: number;
  activeCrop: NormalizedCropRect | null;
  activeCategory: DepartmentFilter;
  activeEra: EraFilter;
  activeMuseum: MuseumFilter;
  allMatches: RankedArtwork[];
  filteredMatches: RankedArtwork[];
  activeMatch: RankedArtwork | null;
  walkSourceIndex: number | undefined;
  hasWorkerQuery: boolean;
  pendingQueryVectorB64: string | null;
}

interface AppState {
  mode: "upload" | "vibe";
  currentView: "landing" | "scanning" | "reveal";
  queryType: "image" | "vibe" | "artwork" | "collection";
  queryImage: string | null;
  queryAlt: string;
  queryVibeText: string;
  queryPalette: string[];
  queryAspectRatio: number;
  queryCollectionArtworks: ArtworkRecord[];
  originalUploadFile: File | null;
  originalQueryUrl: string | null;
  activeCrop: NormalizedCropRect | null;
  steerText: string;
  steerWeight: number;
  activeCategory: DepartmentFilter;
  activeEra: EraFilter;
  activeMuseum: MuseumFilter;
  enabledMuseums: MuseumSlug[];
  availableMuseums: MuseumShardDescriptor[];
  allMatches: RankedArtwork[];
  filteredMatches: RankedArtwork[];
  activeMatch: RankedArtwork | null;
  walkSourceIndex: number | undefined;
  hasWorkerQuery: boolean;
  pendingQueryVectorB64: string | null;
  walkTrail: WalkSnapshot[];
  indexCount: number;
  vibePresets: Record<string, RankedArtwork[]>;
  vibePresetVectors: Record<string, string>;
  savedArtworks: SavedArtwork[];
  savedIds: Set<string>;
  sharedCollectionPreview: ArtworkRecord[] | null;
}

const state: AppState = {
  mode: "upload",
  currentView: "landing",
  queryType: "image",
  queryImage: null,
  queryAlt: "Uploaded photograph",
  queryVibeText: "",
  queryPalette: [],
  queryAspectRatio: 1.0,
  queryCollectionArtworks: [],
  originalUploadFile: null,
  originalQueryUrl: null,
  activeCrop: null,
  steerText: "",
  steerWeight: 0.5,
  activeCategory: "All",
  activeEra: "All",
  activeMuseum: "All",
  enabledMuseums: loadEnabledMuseumsFromStorage(),
  availableMuseums: [],
  allMatches: [],
  filteredMatches: [],
  activeMatch: null,
  walkSourceIndex: undefined,
  hasWorkerQuery: false,
  pendingQueryVectorB64: null,
  walkTrail: [],
  indexCount: 0,
  vibePresets: {},
  vibePresetVectors: {},
  savedArtworks: [],
  savedIds: new Set<string>(),
  sharedCollectionPreview: null,
};

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required DOM element #${id}`);
  return el as T;
}

const views = {
  landing: byId<HTMLElement>("landingView"),
  scanning: byId<HTMLElement>("scanningView"),
  reveal: byId<HTMLElement>("revealView"),
};

const logoBtn = byId<HTMLButtonElement>("logoBtn");
const galleryBtn = byId<HTMLButtonElement>("galleryBtn");
const galleryCount = byId<HTMLElement>("galleryCount");
const aboutBtn = byId<HTMLButtonElement>("aboutBtn");
const aboutModal = byId<HTMLElement>("aboutModal");
const aboutModalTitle = byId<HTMLElement>("aboutModalTitle");
const aboutTabBtn = byId<HTMLButtonElement>("aboutTabBtn");
const privacyTabBtn = byId<HTMLButtonElement>("privacyTabBtn");
const aboutTabPanel = byId<HTMLElement>("aboutTabPanel");
const privacyTabPanel = byId<HTMLElement>("privacyTabPanel");
const closeModalBtn = byId<HTMLButtonElement>("closeModalBtn");
const offlineStatusText = byId<HTMLElement>("offlineStatusText");
const museumToggleList = byId<HTMLElement>("museumToggleList");
const installAppBtn = byId<HTMLButtonElement>("installAppBtn");

const cropModal = byId<HTMLElement>("cropModal");
const cropStage = byId<HTMLElement>("cropStage");
const cropImg = byId<HTMLImageElement>("cropImg");
const cropBox = byId<HTMLElement>("cropBox");
const cropFullBtn = byId<HTMLButtonElement>("cropFullBtn");
const cropCancelBtn = byId<HTMLButtonElement>("cropCancelBtn");
const cropApplyBtn = byId<HTMLButtonElement>("cropApplyBtn");
const cropPresetBtns = Array.from(
  document.querySelectorAll<HTMLButtonElement>(".crop-presets [data-aspect]")
);

const galleryModal = byId<HTMLElement>("galleryModal");
const galleryModalTitle = byId<HTMLElement>("galleryModalTitle");
const gallerySubtitle = byId<HTMLElement>("gallerySubtitle");
const closeGalleryBtn = byId<HTMLButtonElement>("closeGalleryBtn");
const galleryWalkBtn = byId<HTMLButtonElement>("galleryWalkBtn");
const gallerySaveAllBtn = byId<HTMLButtonElement>("gallerySaveAllBtn");
const galleryExportSheetBtn = byId<HTMLButtonElement>("galleryExportSheetBtn");
const galleryShareBtn = byId<HTMLButtonElement>("galleryShareBtn");
const galleryClearBtn = byId<HTMLButtonElement>("galleryClearBtn");
const galleryEmpty = byId<HTMLElement>("galleryEmpty");
const galleryGrid = byId<HTMLElement>("galleryGrid");

const lightboxModal = byId<HTMLElement>("lightboxModal");
const lightboxImg = byId<HTMLImageElement>("lightboxImg");
const lightboxCaption = byId<HTMLElement>("lightboxCaption");
const closeLightboxBtn = byId<HTMLButtonElement>("closeLightboxBtn");
const dropOverlay = byId<HTMLElement>("dropOverlay");

const dropFrame = byId<HTMLElement>("dropFrame");
const dropZone = byId<HTMLElement>("dropZone");
const fileInput = byId<HTMLInputElement>("fileInput");
const vibePanel = byId<HTMLElement>("vibePanel");
const vibeForm = byId<HTMLFormElement>("vibeForm");
const vibeInput = byId<HTMLInputElement>("vibeInput");
const modeUploadBtn = byId<HTMLButtonElement>("modeUploadBtn");
const modeVibeBtn = byId<HTMLButtonElement>("modeVibeBtn");
const sampleGrid = byId<HTMLElement>("sampleGrid");
const scanStatusLabel = byId<HTMLElement>("scanStatusLabel");
const scanPercentLabel = byId<HTMLElement>("scanPercentLabel");
const scanProgressBar = byId<HTMLElement>("scanProgressBar");
const scanBarFill = byId<HTMLElement>("scanBarFill");
const scanDetailLabel = byId<HTMLElement>("scanDetailLabel");

const walkTrailNav = byId<HTMLElement>("walkTrail");
const queryFrameContent = byId<HTMLElement>("queryFrameContent");
const queryFrameTools = byId<HTMLElement>("queryFrameTools");
const cropPhotoBtn = byId<HTMLButtonElement>("cropPhotoBtn");
const resetCropBtn = byId<HTMLButtonElement>("resetCropBtn");
const matchScoreLabel = byId<HTMLElement>("matchScoreLabel");
const saveArtworkBtn = byId<HTMLButtonElement>("saveArtworkBtn");
const matchedFrameTrigger = byId<HTMLElement>("matchedFrameTrigger");
const matchedArtImg = byId<HTMLImageElement>("matchedArtImg");
const matchedArtFallback = byId<HTMLElement>("matchedArtFallback");
const placardTitle = byId<HTMLElement>("placardTitle");
const placardByline = byId<HTMLElement>("placardByline");
const placardDetails = byId<HTMLElement>("placardDetails");
const placardAccession = byId<HTMLElement>("placardAccession");
const placardMetLink = byId<HTMLAnchorElement>("placardMetLink");
const harmonyQueryStrip = byId<HTMLElement>("harmonyQueryStrip");
const harmonyStrip = byId<HTMLElement>("harmonyStrip");
const harmonyCodes = byId<HTMLElement>("harmonyCodes");
const steerBox = byId<HTMLElement>("steerBox");
const steerForm = byId<HTMLFormElement>("steerForm");
const steerInput = byId<HTMLInputElement>("steerInput");
const steerApplyBtn = byId<HTMLButtonElement>("steerApplyBtn");
const steerClearBtn = byId<HTMLButtonElement>("steerClearBtn");
const steerSlider = byId<HTMLInputElement>("steerSlider");
const steerValue = byId<HTMLElement>("steerValue");
const filterPills = byId<HTMLElement>("filterPills");
const museumSelect = byId<HTMLSelectElement>("museumSelect");
const eraSelect = byId<HTMLSelectElement>("eraSelect");
const filmstripGrid = byId<HTMLElement>("filmstripGrid");

const downloadPlacardBtn = byId<HTMLButtonElement>("downloadPlacardBtn");
const walkGalleryBtn = byId<HTMLButtonElement>("walkGalleryBtn");
const shareLinkBtn = byId<HTMLButtonElement>("shareLinkBtn");
const newPhotoBtn = byId<HTMLButtonElement>("newPhotoBtn");
const statusToast = byId<HTMLElement>("statusToast");

let toastTimer: number | undefined;
let steerDebounceTimer: number | undefined;
let clearConfirmTimer: number | undefined;
let clearConfirmArmed = false;
let activeUploadObjectUrl: string | null = null;
let activeCropPreviewUrl: string | null = null;
let visionPrewarmed = false;
let textPrewarmed = false;
let activeDialog: HTMLElement | null = null;
let lastDialogTrigger: HTMLElement | null = null;
let windowDragDepth = 0;
let maxScanPercent = 0;

function showToast(msg: string): void {
  statusToast.textContent = msg;
  statusToast.classList.add("show");
  if (toastTimer !== undefined) {
    window.clearTimeout(toastTimer);
  }
  toastTimer = window.setTimeout(() => {
    statusToast.classList.remove("show");
  }, 2400);
}

function setScanProgress(percent: number, label?: string, detail?: string): void {
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  const next = Math.max(maxScanPercent, clamped);
  maxScanPercent = next;

  if (label !== undefined) {
    scanStatusLabel.textContent = label;
  }
  if (detail !== undefined) {
    scanDetailLabel.textContent = detail;
  }

  scanBarFill.style.width = `${next}%`;
  scanProgressBar.setAttribute("aria-valuenow", String(next));
  scanPercentLabel.textContent = `${next}%`;
}

function resetScanProgress(percent: number, label: string, detail = ""): void {
  maxScanPercent = 0;
  setScanProgress(percent, label, detail);
}

function setView(name: keyof typeof views): void {
  state.currentView = name;
  (Object.keys(views) as Array<keyof typeof views>).forEach((k) => {
    views[k].classList.toggle("active", k === name);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function isUrlInWalkTrail(url: string): boolean {
  return state.walkTrail.some((step) => step.queryImage === url);
}

function safeRevokeBlobUrl(url: string | null): void {
  if (url && url.startsWith("blob:") && url !== state.queryImage && !isUrlInWalkTrail(url)) {
    URL.revokeObjectURL(url);
  }
}

function revokeAllSessionBlobUrls(): void {
  if (activeUploadObjectUrl) {
    URL.revokeObjectURL(activeUploadObjectUrl);
    activeUploadObjectUrl = null;
  }
  if (activeCropPreviewUrl) {
    URL.revokeObjectURL(activeCropPreviewUrl);
    activeCropPreviewUrl = null;
  }
}

// ============================================================================
// URL History & Share Links
// ============================================================================
function syncUrlState(mode: "push" | "replace"): void {
  const basePath = window.location.pathname;
  let nextUrl = basePath;

  if (state.currentView === "reveal" && state.activeMatch) {
    const params = new URLSearchParams();
    if (state.queryType === "vibe" && state.queryVibeText) {
      params.set("vibe", state.queryVibeText);
    }
    params.set("work", state.activeMatch.id);
    nextUrl = `${basePath}?${params.toString()}`;
  }

  const currentUrl = `${window.location.pathname}${window.location.search}`;
  if (nextUrl === currentUrl) return;

  try {
    if (mode === "push") {
      window.history.pushState(null, "", nextUrl);
    } else {
      window.history.replaceState(null, "", nextUrl);
    }
  } catch {
    // Ignore history API restrictions in embedded contexts
  }
}

// ============================================================================
// Accessible Dialog Focus Trap & Lightbox
// ============================================================================
function getFocusableInside(container: HTMLElement): HTMLElement[] {
  return Array.from(
    container.querySelectorAll<HTMLElement>(
      'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
    )
  ).filter((el) => el.offsetParent !== null);
}

function openDialog(
  backdrop: HTMLElement,
  focusTarget: HTMLElement,
  trigger: HTMLElement | null
): void {
  if (activeDialog && activeDialog !== backdrop) {
    activeDialog.classList.remove("open");
  }
  activeDialog = backdrop;
  lastDialogTrigger = trigger ?? (document.activeElement as HTMLElement | null);
  backdrop.classList.add("open");
  window.requestAnimationFrame(() => {
    focusTarget.focus();
  });
}

function closeDialog(backdrop: HTMLElement): void {
  backdrop.classList.remove("open");
  if (activeDialog === backdrop) {
    activeDialog = null;
  }
  const trigger = lastDialogTrigger;
  lastDialogTrigger = null;
  if (trigger && document.contains(trigger)) {
    trigger.focus();
  }
}

function openArtworkLightbox(trigger: HTMLElement): void {
  const art = state.activeMatch;
  if (!art || matchedArtImg.classList.contains("is-error")) return;
  lightboxImg.src = buildArtworkImageSrc(art.image);
  lightboxImg.alt = `${art.title} by ${art.artist}`;
  const dateSuffix = art.date && art.date !== "Undated" ? `, ${art.date}` : "";
  lightboxCaption.textContent = `${art.title} — ${art.artist}${dateSuffix}`;
  openDialog(lightboxModal, closeLightboxBtn, trigger);
}

// ============================================================================
// CLIP Web Worker RPC
// ============================================================================
const clipWorker = new Worker(new URL("./workers/clip.worker.ts", import.meta.url), {
  type: "module",
});

type PendingRequest = {
  resolve: (msg: WorkerResponse) => void;
  reject: (err: Error) => void;
};
const pendingWorkerCalls = new Map<number, PendingRequest>();
let nextRequestId = 1;

clipWorker.addEventListener("message", (event: MessageEvent<WorkerResponse>) => {
  const msg = event.data;
  if (msg.type === "status") {
    setScanProgress(maxScanPercent, msg.message);
    return;
  }
  if (msg.type === "progress") {
    setScanProgress(msg.percent, msg.label, msg.detail ?? "");
    if (state.currentView === "reveal" && steerApplyBtn.disabled) {
      steerApplyBtn.textContent = `${msg.percent}%`;
    }
    return;
  }
  const pending = pendingWorkerCalls.get(msg.id);
  if (!pending) return;
  pendingWorkerCalls.delete(msg.id);

  if (msg.type === "error") {
    pending.reject(new Error(msg.message));
  } else {
    pending.resolve(msg);
  }
});

clipWorker.addEventListener("error", (err) => {
  const message = err.message || "Web Worker crashed";
  for (const [, pending] of pendingWorkerCalls) {
    pending.reject(new Error(message));
  }
  pendingWorkerCalls.clear();
});

function callWorker(
  payload: WorkerRequestPayload,
  transfer: Transferable[] = []
): Promise<WorkerResponse> {
  const id = nextRequestId++;
  return new Promise((resolve, reject) => {
    pendingWorkerCalls.set(id, { resolve, reject });
    clipWorker.postMessage({ ...payload, id }, transfer);
  });
}

function prewarmVisionOnce(): void {
  if (visionPrewarmed || state.indexCount === 0) return;
  visionPrewarmed = true;
  clipWorker.postMessage({ id: nextRequestId++, type: "prewarm-vision" });
}

function prewarmTextOnce(): void {
  if (textPrewarmed || state.indexCount === 0) return;
  textPrewarmed = true;
  clipWorker.postMessage({ id: nextRequestId++, type: "prewarm-text" });
}

// ============================================================================
// PWA Status & Install Wiring
// ============================================================================
function renderPwaUi(pwa: PwaState): void {
  if (!pwa.supported) {
    offlineStatusText.textContent = "Browser unsupported";
  } else if (pwa.offline) {
    offlineStatusText.textContent = pwa.cachedDataReady
      ? "Offline · Index Cached"
      : "Offline · Online Needed";
  } else if (pwa.cachedDataReady) {
    offlineStatusText.textContent = "Ready · Index Cached Locally";
  } else {
    offlineStatusText.textContent = "Caching Archive…";
  }
  installAppBtn.hidden = !pwa.canInstall;
}

// ============================================================================
// Saved Gallery ("My Gallery") Helpers
// ============================================================================
function syncSavedState(items: SavedArtwork[]): void {
  state.savedArtworks = items;
  state.savedIds = new Set(items.map((item) => item.id));

  if (items.length > 0) {
    galleryCount.textContent = String(items.length);
    galleryCount.hidden = false;
  } else {
    galleryCount.hidden = true;
  }

  renderSaveButtonState();
  if (galleryModal.classList.contains("open") && !state.sharedCollectionPreview) {
    renderGalleryModalContent();
  }
}

function renderSaveButtonState(): void {
  const active = state.activeMatch;
  const isSaved = Boolean(active && state.savedIds.has(active.id));
  saveArtworkBtn.classList.toggle("is-saved", isSaved);
  saveArtworkBtn.setAttribute("aria-pressed", String(isSaved));
  saveArtworkBtn.title = isSaved
    ? "Remove from My Gallery (S)"
    : "Save to My Gallery (S)";
}

async function refreshSavedGallery(): Promise<void> {
  const items = await listSavedArtworks();
  syncSavedState(items);
}

async function toggleSaveArtwork(art: ArtworkRecord | null): Promise<void> {
  if (!art) return;
  if (state.savedIds.has(art.id)) {
    const next = await removeSavedArtwork(art.id);
    syncSavedState(next);
    showToast("Removed from My Gallery");
  } else {
    const next = await saveArtwork(art);
    syncSavedState(next);
    showToast("Saved to My Gallery");
  }
}

function resetClearConfirm(): void {
  clearConfirmArmed = false;
  galleryClearBtn.textContent = "Clear";
  if (clearConfirmTimer !== undefined) {
    window.clearTimeout(clearConfirmTimer);
    clearConfirmTimer = undefined;
  }
}

function getDisplayedGalleryItems(): ArtworkRecord[] {
  return state.sharedCollectionPreview ?? state.savedArtworks;
}

function renderGalleryModalContent(): void {
  const isShared = Boolean(state.sharedCollectionPreview);
  const items = getDisplayedGalleryItems();

  galleryModalTitle.textContent = isShared ? "Shared Collection" : "My Gallery";
  gallerySubtitle.textContent = isShared
    ? `${items.length} curated ${items.length === 1 ? "work" : "works"} from The Met`
    : `${items.length} saved ${items.length === 1 ? "work" : "works"} stored locally in this browser`;

  gallerySaveAllBtn.hidden = !isShared || items.length === 0;
  galleryClearBtn.hidden = isShared || items.length === 0;
  galleryWalkBtn.disabled = items.length === 0 || state.indexCount === 0;
  galleryExportSheetBtn.disabled = items.length === 0;
  galleryShareBtn.disabled = items.length === 0;

  galleryGrid.innerHTML = "";
  if (items.length === 0) {
    galleryEmpty.hidden = false;
    return;
  }
  galleryEmpty.hidden = true;

  for (const art of items) {
    const card = document.createElement("div");
    card.className = "gallery-card";

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "gallery-card-open";
    openBtn.title = `Open ${art.title}`;

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "gallery-thumb-wrap";
    const img = document.createElement("img");
    img.className = "gallery-thumb";
    img.src = buildArtworkImageSrc(art.image);
    img.alt = art.title;
    img.loading = "lazy";
    img.decoding = "async";
    thumbWrap.appendChild(img);

    const title = document.createElement("div");
    title.className = "gallery-card-title";
    title.textContent = art.title;

    const sub = document.createElement("div");
    sub.className = "gallery-card-sub";
    sub.textContent = `${art.artist}${art.date && art.date !== "Undated" ? `, ${art.date}` : ""}`;

    openBtn.append(thumbWrap, title, sub);
    openBtn.addEventListener("click", () => {
      closeDialog(galleryModal);
      void handleLookupArtwork(art.id, "push");
    });

    card.appendChild(openBtn);

    if (!isShared) {
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "gallery-remove-btn";
      removeBtn.textContent = "×";
      removeBtn.setAttribute("aria-label", `Remove ${art.title} from My Gallery`);
      removeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        void removeSavedArtwork(art.id).then((next) => {
          syncSavedState(next);
          showToast("Removed from My Gallery");
        });
      });
      card.appendChild(removeBtn);
    }

    galleryGrid.appendChild(card);
  }
}

function openGalleryModal(trigger: HTMLElement | null, sharedWorks?: ArtworkRecord[]): void {
  resetClearConfirm();
  state.sharedCollectionPreview = sharedWorks ?? null;
  renderGalleryModalContent();
  openDialog(galleryModal, closeGalleryBtn, trigger);
}

// ============================================================================
// Rendering Helpers
// ============================================================================
function captureWalkSnapshot(label: string): WalkSnapshot {
  return {
    label,
    queryType: state.queryType,
    queryImage: state.queryImage,
    queryAlt: state.queryAlt,
    queryVibeText: state.queryVibeText,
    queryPalette: [...state.queryPalette],
    queryAspectRatio: state.queryAspectRatio,
    queryCollectionArtworks: [...state.queryCollectionArtworks],
    steerText: state.steerText,
    steerWeight: state.steerWeight,
    activeCrop: state.activeCrop ? { ...state.activeCrop } : null,
    activeCategory: state.activeCategory,
    activeEra: state.activeEra,
    activeMuseum: state.activeMuseum,
    allMatches: state.allMatches,
    filteredMatches: state.filteredMatches,
    activeMatch: state.activeMatch,
    walkSourceIndex: state.walkSourceIndex,
    hasWorkerQuery: state.hasWorkerQuery,
    pendingQueryVectorB64: state.pendingQueryVectorB64,
  };
}

function restoreWalkStep(index: number): void {
  const target = state.walkTrail[index];
  if (!target) return;

  state.walkTrail = state.walkTrail.slice(0, index);
  state.queryType = target.queryType;
  state.queryImage = target.queryImage;
  state.queryAlt = target.queryAlt;
  state.queryVibeText = target.queryVibeText;
  state.queryPalette = [...target.queryPalette];
  state.queryAspectRatio = target.queryAspectRatio;
  state.queryCollectionArtworks = [...target.queryCollectionArtworks];
  state.steerText = target.steerText;
  state.steerWeight = target.steerWeight;
  state.activeCrop = target.activeCrop ? { ...target.activeCrop } : null;
  state.activeCategory = target.activeCategory;
  state.activeEra = target.activeEra;
  state.activeMuseum = target.activeMuseum;
  state.allMatches = target.allMatches;
  state.filteredMatches = target.filteredMatches;
  state.activeMatch = target.activeMatch;
  state.walkSourceIndex = target.walkSourceIndex;
  state.hasWorkerQuery = target.hasWorkerQuery;
  state.pendingQueryVectorB64 = target.pendingQueryVectorB64;
  eraSelect.value = state.activeEra;
  museumSelect.value = state.activeMuseum;

  renderWalkTrail();
  renderQueryFrame();
  renderSteerControls();
  renderFilterPills();
  renderActiveMatch();
  renderFilmstrip(state.filteredMatches);
  syncUrlState("replace");
}

function renderWalkTrail(): void {
  walkTrailNav.innerHTML = "";
  if (state.walkTrail.length === 0) {
    walkTrailNav.hidden = true;
    return;
  }

  walkTrailNav.hidden = false;
  const backBtn = document.createElement("button");
  backBtn.type = "button";
  backBtn.className = "trail-back-btn";
  backBtn.textContent = "← Back";
  backBtn.addEventListener("click", () => restoreWalkStep(state.walkTrail.length - 1));
  walkTrailNav.appendChild(backBtn);

  state.walkTrail.forEach((step, idx) => {
    const stepBtn = document.createElement("button");
    stepBtn.type = "button";
    stepBtn.className = "trail-step";
    stepBtn.textContent = step.label;
    stepBtn.title = step.label;
    stepBtn.addEventListener("click", () => restoreWalkStep(idx));
    walkTrailNav.appendChild(stepBtn);

    const sep = document.createElement("span");
    sep.className = "trail-sep";
    sep.textContent = "→";
    sep.setAttribute("aria-hidden", "true");
    walkTrailNav.appendChild(sep);
  });

  const currentSpan = document.createElement("span");
  currentSpan.className = "trail-step current";
  currentSpan.textContent = state.activeMatch?.title ?? state.queryAlt;
  walkTrailNav.appendChild(currentSpan);
}

function renderQueryFrame(): void {
  queryFrameContent.innerHTML = "";
  const canCrop =
    state.queryType === "image" &&
    Boolean(state.originalUploadFile || state.originalQueryUrl);

  queryFrameContent.classList.toggle("is-croppable", canCrop);
  queryFrameTools.hidden = !canCrop;
  resetCropBtn.hidden = !canCrop || isFullCrop(state.activeCrop);

  if (state.queryType === "vibe") {
    const div = document.createElement("div");
    div.className = "vibe-query-card";
    const quote = document.createElement("p");
    quote.className = "vibe-query-quote";
    quote.textContent = `“${state.queryVibeText}”`;
    div.appendChild(quote);
    queryFrameContent.appendChild(div);
  } else if (state.queryType === "collection" && state.queryCollectionArtworks.length > 0) {
    const mosaic = document.createElement("div");
    const thumbs = state.queryCollectionArtworks.slice(0, 4);
    mosaic.className =
      "collection-query-mosaic" + (thumbs.length === 1 ? " single" : "");
    for (const item of thumbs) {
      const cell = document.createElement("div");
      cell.className = "collection-mosaic-cell";
      const img = document.createElement("img");
      img.src = buildArtworkImageSrc(item.image);
      img.alt = item.title;
      cell.appendChild(img);
      mosaic.appendChild(cell);
    }
    queryFrameContent.appendChild(mosaic);
  } else if (state.queryImage) {
    const img = document.createElement("img");
    img.src = buildArtworkImageSrc(state.queryImage);
    img.alt = state.queryAlt;
    queryFrameContent.appendChild(img);
  }
}

function renderSteerControls(): void {
  const showSteer =
    state.queryType !== "vibe" && state.hasWorkerQuery && state.indexCount > 0;
  steerBox.hidden = !showSteer;
  if (!showSteer) return;

  steerInput.value = state.steerText;
  const pct = Math.round(state.steerWeight * 100);
  steerSlider.value = String(pct);
  steerValue.textContent = `${pct}%`;
  steerClearBtn.hidden = !state.steerText.trim();
}

function renderActiveMatch(): void {
  const art = state.activeMatch;
  if (!art) return;

  matchScoreLabel.textContent = `${art.matchPercent}%`;
  renderSaveButtonState();

  matchedArtFallback.hidden = true;
  matchedArtImg.classList.remove("is-error");
  const imageSrc = buildArtworkImageSrc(art.image);
  if (matchedArtImg.getAttribute("src") !== imageSrc) {
    matchedArtImg.classList.add("is-loading");
    matchedArtImg.src = imageSrc;
  } else if (matchedArtImg.complete && matchedArtImg.naturalWidth > 0) {
    matchedArtImg.classList.remove("is-loading");
  }
  matchedArtImg.alt = `${art.title} by ${art.artist}`;

  placardTitle.textContent = art.title;
  const datePart = art.date && art.date !== "Undated" ? `, ${art.date}` : "";
  placardByline.textContent = `${art.artist}${datePart}`;
  const detailParts = [
    art.medium,
    art.culture && art.culture !== "Unknown" ? art.culture : "",
    art.era && art.era !== "Undated" ? art.era : "",
  ].filter(Boolean);
  placardDetails.textContent = detailParts.join(" · ") || art.department;
  const artSlug = art.museum ?? museumSlugFromObjectId(art.id);
  const museumInfo = MUSEUM_DISPLAY_INFO[artSlug];
  const rawId = stripMuseumPrefix(art.id);
  placardAccession.textContent =
    artSlug === "met"
      ? `${art.department} · No. ${rawId}`
      : `${art.department} · ${museumInfo.shortName} No. ${rawId}`;
  placardMetLink.href =
    art.url || `https://www.metmuseum.org/art/collection/search/${rawId}`;
  placardMetLink.textContent = `${museumInfo.linkLabel} \u2192`;

  harmonyQueryStrip.innerHTML = "";
  if (state.queryType !== "vibe" && state.queryPalette.length > 0) {
    harmonyQueryStrip.hidden = false;
    for (const hex of state.queryPalette.slice(0, 5)) {
      const sw = document.createElement("span");
      sw.className = "harmony-query-swatch";
      sw.style.backgroundColor = hex;
      sw.title = `Query ${hex}`;
      harmonyQueryStrip.appendChild(sw);
    }
  } else {
    harmonyQueryStrip.hidden = true;
  }

  harmonyStrip.innerHTML = "";
  harmonyCodes.innerHTML = "";
  const swatches =
    art.palette.length > 0
      ? art.palette
      : ["#1C1B19", "#6E6A63", "#9E4735", "#C9B9A2", "#ECE6DA"];

  for (const hex of swatches) {
    const swatch = document.createElement("button");
    swatch.type = "button";
    swatch.className = "harmony-swatch";
    swatch.style.backgroundColor = hex;
    swatch.title = `Copy ${hex}`;
    swatch.setAttribute("aria-label", `Copy color ${hex}`);
    swatch.addEventListener("click", () => {
      void navigator.clipboard?.writeText(hex);
      showToast(`Copied ${hex}`);
    });
    harmonyStrip.appendChild(swatch);

    const code = document.createElement("span");
    code.textContent = hex;
    harmonyCodes.appendChild(code);
  }

  if (state.walkTrail.length > 0) {
    renderWalkTrail();
  }
}

function renderFilmstrip(matches: RankedArtwork[], scrollActive = false): void {
  filmstripGrid.innerHTML = "";
  const candidates = matches.slice(0, 8);

  if (candidates.length === 0) {
    const empty = document.createElement("div");
    empty.className = "filmstrip-empty";
    empty.textContent = "No matching works under this filter";
    filmstripGrid.appendChild(empty);
    return;
  }

  let activeCardEl: HTMLButtonElement | null = null;

  for (const art of candidates) {
    const isActive = Boolean(state.activeMatch && state.activeMatch.id === art.id);
    const card = document.createElement("button");
    card.type = "button";
    card.className = "runner-card" + (isActive ? " active" : "");
    if (isActive) activeCardEl = card;

    const imgWrap = document.createElement("div");
    imgWrap.className = "runner-img-wrap";

    const img = document.createElement("img");
    img.className = "runner-img is-loading";
    img.loading = "eager";
    img.decoding = "async";
    img.alt = art.title;
    img.addEventListener("load", () => img.classList.remove("is-loading"));
    img.addEventListener("error", () => {
      img.classList.remove("is-loading");
      img.classList.add("is-error");
    });
    img.src = buildArtworkImageSrc(art.image);
    if (img.complete && img.naturalWidth > 0) {
      img.classList.remove("is-loading");
    }
    imgWrap.appendChild(img);

    const metaRow = document.createElement("div");
    metaRow.className = "runner-meta-row";

    const titleDiv = document.createElement("div");
    titleDiv.className = "runner-title";
    titleDiv.textContent = art.title;

    const scoreSpan = document.createElement("span");
    scoreSpan.className = "runner-score";
    scoreSpan.textContent = `${art.matchPercent}%`;

    metaRow.append(titleDiv, scoreSpan);
    card.append(imgWrap, metaRow);
    card.addEventListener("click", () => {
      state.activeMatch = art;
      renderActiveMatch();
      renderFilmstrip(matches, true);
      syncUrlState("replace");
    });
    filmstripGrid.appendChild(card);
  }

  if (scrollActive && activeCardEl) {
    activeCardEl.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "nearest" });
  }
}

function preloadMatchImages(matches: RankedArtwork[]): void {
  matches.slice(0, 8).forEach((art) => {
    const img = new Image();
    img.decoding = "async";
    img.src = buildArtworkImageSrc(art.image);
  });
}

function getLocalFilteredMatches(
  dept: DepartmentFilter,
  era: EraFilter,
  museum: MuseumFilter
): RankedArtwork[] {
  return state.allMatches.filter((m) => {
    if (dept !== "All" && m.department !== dept) return false;
    if (era !== "All" && m.era !== era) return false;
    if (museum !== "All" && (m.museum ?? museumSlugFromObjectId(m.id)) !== museum) {
      return false;
    }
    return true;
  });
}

function renderFilterPills(): void {
  filterPills.innerHTML = "";
  for (const cat of CATEGORIES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "filter-pill" + (state.activeCategory === cat ? " active" : "");
    btn.textContent = cat;
    btn.addEventListener("click", () => {
      void handleFilterChange(cat, state.activeEra, state.activeMuseum);
    });
    filterPills.appendChild(btn);
  }
}

async function ensureWorkerQuerySynced(): Promise<void> {
  if (state.pendingQueryVectorB64) {
    await callWorker({
      type: "set-query-vector",
      vectorB64: state.pendingQueryVectorB64,
    });
    state.pendingQueryVectorB64 = null;
  }
}

async function handleFilterChange(
  dept: DepartmentFilter,
  era: EraFilter,
  museum: MuseumFilter
): Promise<void> {
  state.activeCategory = dept;
  state.activeEra = era;
  state.activeMuseum = museum;
  eraSelect.value = era;
  museumSelect.value = museum;
  renderFilterPills();

  let filtered = getLocalFilteredMatches(dept, era, museum);
  if (
    (dept !== "All" || era !== "All" || museum !== "All") &&
    filtered.length < 8 &&
    state.hasWorkerQuery
  ) {
    try {
      await ensureWorkerQuerySynced();
      const resp = await callWorker({
        type: "filter-department",
        department: dept,
        era,
        museum,
        enabledMuseums: state.enabledMuseums,
        queryMode:
          state.queryType === "artwork" || state.queryType === "collection"
            ? "walk"
            : state.queryType === "vibe"
              ? "vibe"
              : "photo",
        queryText: state.queryVibeText,
        palette: state.queryPalette,
        aspectRatio: state.queryAspectRatio,
        artworkIndex: state.walkSourceIndex,
      });
      if (resp.type === "results") {
        filtered = resp.results;
      }
    } catch {
      // Keep local filtered results on fallback error
    }
  }

  state.filteredMatches = filtered;
  if (filtered.length > 0) {
    state.activeMatch = filtered[0];
    renderActiveMatch();
    syncUrlState("replace");
  }
  renderFilmstrip(filtered);
}

function presentReveal(
  matches: RankedArtwork[],
  options: { historyMode?: "push" | "replace" | "none" } = {}
): void {
  if (matches.length === 0) {
    showToast("No matching artworks found in index");
    setView("landing");
    return;
  }

  state.allMatches = matches;
  state.filteredMatches = matches;
  state.activeCategory = "All";
  state.activeEra = "All";
  state.activeMuseum = "All";
  eraSelect.value = "All";
  museumSelect.value = "All";
  state.activeMatch = matches[0];

  preloadMatchImages(matches);
  renderWalkTrail();
  renderQueryFrame();
  renderSteerControls();
  renderFilterPills();
  renderActiveMatch();
  renderFilmstrip(matches);
  setView("reveal");

  const mode = options.historyMode ?? "push";
  if (mode !== "none") {
    syncUrlState(mode);
  }
}

// ============================================================================
// Multimodal Steering & Interactive Crop Flows
// ============================================================================
async function runSteeredQuery(): Promise<void> {
  if (state.queryType === "vibe" || !state.hasWorkerQuery) return;

  steerApplyBtn.disabled = true;
  steerApplyBtn.textContent = "Blending…";
  try {
    await ensureWorkerQuerySynced();
    const resp = await callWorker({
      type: "steer-query",
      steerText: state.steerText,
      steerWeight: state.steerWeight,
      queryMode: state.queryType === "image" ? "photo" : "walk",
      department: state.activeCategory,
      era: state.activeEra,
      museum: state.activeMuseum,
      enabledMuseums: state.enabledMuseums,
      palette: state.queryPalette,
      aspectRatio: state.queryAspectRatio,
    });

    if (resp.type === "results") {
      if (
        state.activeCategory === "All" &&
        state.activeEra === "All" &&
        state.activeMuseum === "All"
      ) {
        state.allMatches = resp.results;
      }
      state.filteredMatches = resp.results;
      if (resp.results.length > 0) {
        state.activeMatch = resp.results[0];
        preloadMatchImages(resp.results);
        renderActiveMatch();
        syncUrlState("replace");
      }
      renderFilmstrip(resp.results);
      renderSteerControls();
    }
  } catch (err) {
    showToast(err instanceof Error ? err.message : "Failed to steer match");
  } finally {
    steerApplyBtn.disabled = false;
    steerApplyBtn.textContent = "Steer";
  }
}

function clearSteering(): void {
  state.steerText = "";
  steerInput.value = "";
  void runSteeredQuery();
}

async function reapplyCropAndSearch(crop: NormalizedCropRect | null): Promise<void> {
  const source = state.originalUploadFile ?? state.originalQueryUrl;
  if (!source || state.queryType !== "image") return;

  const prevCropUrl = activeCropPreviewUrl;
  const prevSteerText = state.steerText.trim();
  const prevSteerWeight = state.steerWeight;

  try {
    resetScanProgress(
      6,
      crop ? "Focusing selection" : "Preparing full photograph",
      "Sampling crop & palette"
    );
    setView("scanning");

    const prepared = await preparePhotoRegion(source, crop);
    setScanProgress(10, "Preparing CLIP search", "Sending image tensor to worker");
    if (prepared.previewUrl.startsWith("blob:") && prepared.previewUrl !== activeUploadObjectUrl) {
      activeCropPreviewUrl = prepared.previewUrl;
    } else {
      activeCropPreviewUrl = null;
    }

    state.activeCrop = prepared.crop;
    state.queryImage = prepared.previewUrl;
    state.queryPalette = prepared.palette;
    state.queryAspectRatio = prepared.aspectRatio;
    state.walkSourceIndex = undefined;
    state.hasWorkerQuery = true;
    state.pendingQueryVectorB64 = null;

    if (prevCropUrl && prevCropUrl !== activeCropPreviewUrl) {
      safeRevokeBlobUrl(prevCropUrl);
    }

    const resp = await callWorker(
      {
        type: "search-photo",
        pixelValues: prepared.pixelValues,
        palette: prepared.palette,
        aspectRatio: prepared.aspectRatio,
        department: "All",
        era: "All",
        museum: "All",
        enabledMuseums: state.enabledMuseums,
      },
      [prepared.pixelValues.buffer]
    );

    if (resp.type === "results") {
      setScanProgress(100, "Match ready", "");
      presentReveal(resp.results, { historyMode: "replace" });
      if (prevSteerText) {
        state.steerText = prevSteerText;
        state.steerWeight = prevSteerWeight;
        renderSteerControls();
        await runSteeredQuery();
      }
    }
  } catch (err) {
    setView("reveal");
    showToast(err instanceof Error ? err.message : "Failed to re-crop photograph");
  }
}

const cropModalCtrl = createCropModalController({
  backdrop: cropModal,
  stage: cropStage,
  img: cropImg,
  cropBox,
  presetButtons: cropPresetBtns,
  fullBtn: cropFullBtn,
  cancelBtn: cropCancelBtn,
  applyBtn: cropApplyBtn,
  openDialogFn: openDialog,
  closeDialogFn: closeDialog,
  onApply: (crop) => {
    void reapplyCropAndSearch(crop);
  },
});

function openCropForActivePhoto(trigger: HTMLElement | null): void {
  const source = state.originalUploadFile ?? state.originalQueryUrl;
  if (state.queryType !== "image" || !source) return;
  cropModalCtrl.open(source, state.activeCrop, trigger);
}

// ============================================================================
// Search & Deep-Link Flows
// ============================================================================
async function handleFileUpload(file: File): Promise<void> {
  if (!file || !file.type.startsWith("image/")) {
    showToast("Please select an image file");
    return;
  }

  try {
    resetScanProgress(4, "Preparing photograph", "Sampling palette & pixels locally");
    setView("scanning");

    const prepared = await prepareUploadedPhoto(file);
    setScanProgress(10, "Preparing CLIP search", "Sending image tensor to worker");
    revokeAllSessionBlobUrls();
    activeUploadObjectUrl = prepared.previewUrl;

    state.walkTrail = [];
    state.queryType = "image";
    state.queryImage = prepared.previewUrl;
    state.queryAlt = file.name || "Uploaded photograph";
    state.queryVibeText = "";
    state.queryPalette = prepared.palette;
    state.queryAspectRatio = prepared.aspectRatio;
    state.queryCollectionArtworks = [];
    state.originalUploadFile = file;
    state.originalQueryUrl = prepared.previewUrl;
    state.activeCrop = null;
    state.steerText = "";
    state.steerWeight = 0.5;
    state.walkSourceIndex = undefined;
    state.hasWorkerQuery = true;
    state.pendingQueryVectorB64 = null;

    const resp = await callWorker(
      {
        type: "search-photo",
        pixelValues: prepared.pixelValues,
        palette: prepared.palette,
        aspectRatio: prepared.aspectRatio,
        department: "All",
        era: "All",
        museum: "All",
        enabledMuseums: state.enabledMuseums,
      },
      [prepared.pixelValues.buffer]
    );

    if (resp.type === "results") {
      setScanProgress(100, "Match ready", "");
      presentReveal(resp.results);
    }
  } catch (err) {
    setView("landing");
    showToast(err instanceof Error ? err.message : "Failed to analyze photograph");
  }
}

async function handleVibeSearch(
  rawText: string,
  historyMode: "push" | "replace" | "none" = "push"
): Promise<void> {
  const text = rawText.trim();
  if (!text) {
    showToast("Enter a mood or scene to search");
    return;
  }

  const normalizedKey = text.toLowerCase().replace(/\s+/g, " ");
  const presetMatches = state.vibePresets[normalizedKey];
  const presetVectorB64 = state.vibePresetVectors[normalizedKey] ?? null;

  state.walkTrail = [];
  state.queryType = "vibe";
  state.queryImage = null;
  state.queryAlt = text;
  state.queryVibeText = text;
  state.queryPalette = [];
  state.queryAspectRatio = 1.0;
  state.queryCollectionArtworks = [];
  state.originalUploadFile = null;
  state.originalQueryUrl = null;
  state.activeCrop = null;
  state.steerText = "";
  state.steerWeight = 0.5;
  state.walkSourceIndex = undefined;

  if (presetMatches && presetMatches.length > 0) {
    state.pendingQueryVectorB64 = presetVectorB64;
    state.hasWorkerQuery = Boolean(presetVectorB64);
    if (presetVectorB64 && state.indexCount > 0) {
      void callWorker({ type: "set-query-vector", vectorB64: presetVectorB64 })
        .then(() => {
          state.pendingQueryVectorB64 = null;
        })
        .catch(() => undefined);
    }
    presentReveal(presetMatches, { historyMode });
    return;
  }

  try {
    resetScanProgress(6, "Consulting the archives", `“${text}”`);
    setView("scanning");
    state.hasWorkerQuery = true;
    state.pendingQueryVectorB64 = null;

    const resp = await callWorker({
      type: "search-vibe",
      queryText: text,
      department: "All",
      era: "All",
      museum: "All",
      enabledMuseums: state.enabledMuseums,
    });

    if (resp.type === "results") {
      setScanProgress(100, "Match ready", "");
      presentReveal(resp.results, { historyMode });
    }
  } catch (err) {
    setView("landing");
    showToast(err instanceof Error ? err.message : "Failed to search vibe query");
  }
}

async function handleWalkGallery(): Promise<void> {
  const current = state.activeMatch;
  if (!current) return;

  if (current.index < 0 || state.indexCount === 0) {
    showToast("Index not loaded yet");
    return;
  }

  const snapshotLabel =
    state.queryType === "vibe"
      ? `“${state.queryVibeText}”`
      : state.walkTrail.length === 0
        ? state.queryAlt
        : current.title;
  const previousSnapshot = captureWalkSnapshot(snapshotLabel);

  try {
    resetScanProgress(8, "Walking neighboring galleries", current.title);
    setView("scanning");

    state.walkTrail.push(previousSnapshot);
    state.queryType = "artwork";
    state.queryImage = current.image;
    state.queryAlt = current.title;
    state.queryVibeText = "";
    state.queryPalette = current.palette;
    state.queryAspectRatio = current.aspectRatio;
    state.queryCollectionArtworks = [];
    state.activeCrop = null;
    state.steerText = "";
    state.steerWeight = 0.5;
    state.walkSourceIndex = current.index;
    state.hasWorkerQuery = true;
    state.pendingQueryVectorB64 = null;

    const resp = await callWorker({
      type: "walk-gallery",
      artworkIndex: current.index,
      department: "All",
      era: "All",
      museum: "All",
      enabledMuseums: state.enabledMuseums,
    });

    if (resp.type === "results") {
      setScanProgress(100, "Match ready", "");
      presentReveal(resp.results);
    }
  } catch (err) {
    state.walkTrail.pop();
    setView("reveal");
    showToast(err instanceof Error ? err.message : "Gallery walk failed");
  }
}

async function handleWalkCollection(works: ArtworkRecord[]): Promise<void> {
  if (works.length === 0) return;
  if (state.indexCount === 0) {
    showToast("Index not loaded yet");
    return;
  }

  const hadReveal = state.currentView === "reveal" && Boolean(state.activeMatch);
  const previousSnapshot = hadReveal ? captureWalkSnapshot(state.queryAlt) : null;

  try {
    resetScanProgress(
      8,
      "Finding works matching your collection",
      `${works.length} saved ${works.length === 1 ? "work" : "works"}`
    );
    setView("scanning");

    if (previousSnapshot) {
      state.walkTrail.push(previousSnapshot);
    } else {
      state.walkTrail = [];
    }

    state.queryType = "collection";
    state.queryCollectionArtworks = works.slice(0, 12);
    state.queryImage = works[0].image;
    state.queryAlt = `Collection (${works.length})`;
    state.queryVibeText = "";
    state.queryPalette = mergeCollectionPalettes(works);
    state.queryAspectRatio = 1.0;
    state.activeCrop = null;
    state.steerText = "";
    state.steerWeight = 0.5;
    state.walkSourceIndex = undefined;
    state.hasWorkerQuery = true;
    state.pendingQueryVectorB64 = null;

    const resp = await callWorker({
      type: "walk-collection",
      objectIds: works.map((w) => w.id),
      department: "All",
      era: "All",
      museum: "All",
      enabledMuseums: state.enabledMuseums,
    });

    if (resp.type === "results") {
      setScanProgress(100, "Match ready", "");
      presentReveal(resp.results);
    }
  } catch (err) {
    if (previousSnapshot) {
      state.walkTrail.pop();
      setView("reveal");
    } else {
      setView("landing");
    }
    showToast(err instanceof Error ? err.message : "Collection walk failed");
  }
}

async function handleLookupArtwork(
  objectId: string,
  historyMode: "push" | "replace" | "none" = "replace"
): Promise<void> {
  try {
    resetScanProgress(8, "Opening catalogue work", `Catalogue No. ${stripMuseumPrefix(objectId)}`);
    setView("scanning");

    state.walkTrail = [];
    state.queryType = "artwork";
    state.queryVibeText = "";
    state.queryCollectionArtworks = [];
    state.originalUploadFile = null;
    state.originalQueryUrl = null;
    state.activeCrop = null;
    state.steerText = "";
    state.steerWeight = 0.5;
    state.hasWorkerQuery = true;
    state.pendingQueryVectorB64 = null;

    const resp = await callWorker({
      type: "lookup-artwork",
      objectId,
      department: "All",
      era: "All",
      museum: "All",
      enabledMuseums: state.enabledMuseums,
    });

    if (resp.type === "results" && resp.results.length > 0) {
      setScanProgress(100, "Match ready", "");
      const source = resp.source ?? resp.results[0];
      state.queryImage = source.image;
      state.queryAlt = source.title;
      state.queryPalette = source.palette;
      state.queryAspectRatio = source.aspectRatio;
      state.walkSourceIndex = source.index;
      presentReveal(resp.results, { historyMode });
    }
  } catch (err) {
    setView("landing");
    showToast(err instanceof Error ? err.message : "Artwork lookup failed");
  }
}

async function handleSharedCollectionLink(objectIds: string[]): Promise<void> {
  if (objectIds.length === 0 || state.indexCount === 0) return;
  try {
    const resp = await callWorker({
      type: "lookup-batch",
      objectIds,
    });
    if (resp.type === "batch" && resp.artworks.length > 0) {
      openGalleryModal(galleryBtn, resp.artworks);
      if (resp.missingIds.length > 0) {
        showToast(`${resp.missingIds.length} link work(s) not in index`);
      }
    } else {
      showToast("None of the shared works were found");
    }
  } catch (err) {
    showToast(err instanceof Error ? err.message : "Failed to load shared collection");
  }
}

async function renderSampleStrip(): Promise<void> {
  let samples: SamplePolaroid[] = [];
  try {
    const res = await fetch(versionedAssetUrl("/data/samples.json"));
    if (res.ok) {
      const data = (await res.json()) as SamplesBundle | unknown;
      if (
        data &&
        typeof data === "object" &&
        !Array.isArray(data) &&
        Array.isArray((data as SamplesBundle).samples)
      ) {
        const bundle = data as SamplesBundle;
        samples = bundle.samples.filter(
          (s): s is SamplePolaroid => typeof s?.image === "string" && s.image.trim().length > 0
        );
        state.vibePresets = bundle.vibePresets ?? {};
        state.vibePresetVectors = bundle.vibePresetVectors ?? {};
      }
    }
  } catch {
    samples = [];
  }

  sampleGrid.innerHTML = "";
  for (const sample of samples) {
    const sampleImageUrl = versionedAssetUrl(sample.image);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "polaroid-card";

    const img = document.createElement("img");
    img.className = "polaroid-img";
    img.src = sampleImageUrl;
    img.alt = sample.label;
    img.loading = "eager";
    img.decoding = "async";

    const label = document.createElement("span");
    label.className = "polaroid-label";
    label.textContent = sample.label;

    btn.append(img, label);
    btn.addEventListener("click", () => {
      if (sample.matches && sample.matches.length > 0) {
        revokeAllSessionBlobUrls();
        state.walkTrail = [];
        state.queryType = "image";
        state.queryImage = sampleImageUrl;
        state.queryAlt = sample.label;
        state.queryVibeText = "";
        state.queryPalette = sample.palette;
        state.queryAspectRatio = sample.aspectRatio;
        state.queryCollectionArtworks = [];
        state.originalUploadFile = null;
        state.originalQueryUrl = sampleImageUrl;
        state.activeCrop = null;
        state.steerText = "";
        state.steerWeight = 0.5;
        state.walkSourceIndex = undefined;
        state.pendingQueryVectorB64 = sample.queryVectorB64 ?? null;
        state.hasWorkerQuery = Boolean(sample.queryVectorB64);

        if (sample.queryVectorB64 && state.indexCount > 0) {
          void callWorker({ type: "set-query-vector", vectorB64: sample.queryVectorB64 })
            .then(() => {
              state.pendingQueryVectorB64 = null;
            })
            .catch(() => undefined);
        }

        presentReveal(sample.matches);
        return;
      }

      if (state.indexCount > 0) {
        void handleVibeSearch(sample.vibePrompt);
      } else {
        showToast("Index empty — run py -I scripts/ingest_met.py");
      }
    });

    sampleGrid.appendChild(btn);
  }
}

function stepActiveRunner(delta: -1 | 1): void {
  const list = state.filteredMatches;
  const visible = list.slice(0, 8);
  if (visible.length <= 1 || !state.activeMatch) return;
  const currentIdx = visible.findIndex((item) => item.id === state.activeMatch?.id);
  const start = currentIdx === -1 ? 0 : currentIdx;
  const nextIdx = (start + delta + visible.length) % visible.length;
  state.activeMatch = visible[nextIdx];
  renderActiveMatch();
  renderFilmstrip(list, true);
  syncUrlState("replace");
}

function switchLandingMode(nextMode: "upload" | "vibe", focusInput = false): void {
  state.mode = nextMode;
  const isUpload = nextMode === "upload";
  modeUploadBtn.classList.toggle("active", isUpload);
  modeUploadBtn.setAttribute("aria-selected", String(isUpload));
  modeVibeBtn.classList.toggle("active", !isUpload);
  modeVibeBtn.setAttribute("aria-selected", String(!isUpload));
  dropZone.classList.toggle("hidden", !isUpload);
  vibePanel.classList.toggle("active", !isUpload);
  if (!isUpload) {
    if (focusInput) vibeInput.focus();
    prewarmTextOnce();
  }
}

function resetToLanding(historyMode: "push" | "replace" | "none" = "push"): void {
  state.walkTrail = [];
  setView("landing");
  if (historyMode !== "none") {
    syncUrlState(historyMode);
  }
}

// ============================================================================
// Event Listeners & Initialization
// ============================================================================
matchedArtImg.addEventListener("load", () => {
  matchedArtImg.classList.remove("is-loading", "is-error");
  matchedArtFallback.hidden = true;
});

matchedArtImg.addEventListener("error", () => {
  matchedArtImg.classList.remove("is-loading");
  matchedArtImg.classList.add("is-error");
  matchedArtFallback.hidden = false;
});

matchedFrameTrigger.addEventListener("click", () => {
  openArtworkLightbox(matchedFrameTrigger);
});

matchedFrameTrigger.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    openArtworkLightbox(matchedFrameTrigger);
  }
});

queryFrameContent.addEventListener("click", () => {
  if (state.queryType === "image") {
    openCropForActivePhoto(queryFrameContent);
  }
});

cropPhotoBtn.addEventListener("click", () => {
  openCropForActivePhoto(cropPhotoBtn);
});

resetCropBtn.addEventListener("click", () => {
  void reapplyCropAndSearch(null);
});

saveArtworkBtn.addEventListener("click", () => {
  void toggleSaveArtwork(state.activeMatch);
});

steerInput.addEventListener("focus", prewarmTextOnce);

steerForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = steerInput.value.trim();
  if (!text) {
    clearSteering();
    return;
  }
  state.steerText = text;
  state.steerWeight = Number(steerSlider.value) / 100;
  void runSteeredQuery();
});

steerClearBtn.addEventListener("click", () => {
  clearSteering();
});

steerSlider.addEventListener("input", () => {
  const pct = Number(steerSlider.value);
  steerValue.textContent = `${pct}%`;
  state.steerWeight = pct / 100;
  const activeText = (state.steerText || steerInput.value).trim();
  if (!activeText) return;
  state.steerText = activeText;
  if (steerDebounceTimer !== undefined) {
    window.clearTimeout(steerDebounceTimer);
  }
  steerDebounceTimer = window.setTimeout(() => {
    void runSteeredQuery();
  }, 80);
});

galleryBtn.addEventListener("click", () => {
  openGalleryModal(galleryBtn);
});

closeGalleryBtn.addEventListener("click", () => {
  resetClearConfirm();
  closeDialog(galleryModal);
});

galleryModal.addEventListener("click", (e) => {
  if (e.target === galleryModal) {
    resetClearConfirm();
    closeDialog(galleryModal);
  }
});

galleryWalkBtn.addEventListener("click", () => {
  const works = getDisplayedGalleryItems();
  if (works.length === 0) return;
  closeDialog(galleryModal);
  void handleWalkCollection(works);
});

gallerySaveAllBtn.addEventListener("click", () => {
  const shared = state.sharedCollectionPreview;
  if (!shared || shared.length === 0) return;
  void saveArtworksBulk(shared).then((next) => {
    state.sharedCollectionPreview = null;
    syncSavedState(next);
    renderGalleryModalContent();
    showToast(`Saved ${shared.length} works to My Gallery`);
  });
});

galleryExportSheetBtn.addEventListener("click", async () => {
  const works = getDisplayedGalleryItems();
  if (works.length === 0) return;
  galleryExportSheetBtn.disabled = true;
  const originalLabel = galleryExportSheetBtn.textContent;
  galleryExportSheetBtn.textContent = "Rendering…";
  try {
    await exportContactSheetPng(
      works,
      state.sharedCollectionPreview ? "SHARED COLLECTION" : undefined
    );
    showToast("Contact Sheet PNG Downloaded");
  } catch (err) {
    showToast(err instanceof Error ? err.message : "Failed to export contact sheet");
  } finally {
    galleryExportSheetBtn.disabled = false;
    galleryExportSheetBtn.textContent = originalLabel;
  }
});

galleryShareBtn.addEventListener("click", () => {
  const works = getDisplayedGalleryItems();
  if (works.length === 0) return;
  const encoded = encodeCollectionParam(works.map((w) => w.id));
  if (!encoded) return;
  const url = `${window.location.origin}${window.location.pathname}?collection=${encoded}`;
  void navigator.clipboard
    ?.writeText(url)
    .then(() => showToast("Collection Link Copied"))
    .catch(() => showToast("Copy failed"));
});

galleryClearBtn.addEventListener("click", () => {
  if (!clearConfirmArmed) {
    clearConfirmArmed = true;
    galleryClearBtn.textContent = "Confirm Clear?";
    clearConfirmTimer = window.setTimeout(resetClearConfirm, 3000);
    return;
  }
  resetClearConfirm();
  void clearSavedArtworks().then(() => {
    syncSavedState([]);
    showToast("Gallery Cleared");
  });
});

installAppBtn.addEventListener("click", () => {
  void promptPwaInstall().then((outcome) => {
    if (outcome === "accepted") {
      installAppBtn.hidden = true;
      showToast("Placard Installed");
    }
  });
});

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("pointerenter", prewarmVisionOnce, { passive: true });
dropZone.addEventListener("focus", prewarmVisionOnce);
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) {
    void handleFileUpload(fileInput.files[0]);
    fileInput.value = "";
  }
});

// Global drop-anywhere & Ctrl+V paste support across all views
function hasDraggedFiles(e: DragEvent): boolean {
  return Boolean(e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files"));
}

window.addEventListener("dragenter", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  windowDragDepth += 1;
  dropOverlay.classList.add("active");
  dropFrame.classList.add("drag-over");
});

window.addEventListener("dragover", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  if (e.dataTransfer) {
    e.dataTransfer.dropEffect = "copy";
  }
});

window.addEventListener("dragleave", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  windowDragDepth = Math.max(0, windowDragDepth - 1);
  if (windowDragDepth === 0) {
    dropOverlay.classList.remove("active");
    dropFrame.classList.remove("drag-over");
  }
});

window.addEventListener("drop", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  windowDragDepth = 0;
  dropOverlay.classList.remove("active");
  dropFrame.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) {
    if (activeDialog === cropModal) {
      cropModalCtrl.close();
    } else if (activeDialog) {
      closeDialog(activeDialog);
    }
    void handleFileUpload(file);
  }
});

window.addEventListener("paste", (e: ClipboardEvent) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of Array.from(items)) {
    if (item.kind === "file" && item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        e.preventDefault();
        if (activeDialog === cropModal) {
          cropModalCtrl.close();
        } else if (activeDialog) {
          closeDialog(activeDialog);
        }
        void handleFileUpload(file);
      }
      return;
    }
  }
});

modeUploadBtn.addEventListener("click", () => switchLandingMode("upload"));
modeVibeBtn.addEventListener("click", () => switchLandingMode("vibe", true));

vibeInput.addEventListener("focus", prewarmTextOnce);

vibeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  void handleVibeSearch(vibeInput.value);
});

document.querySelectorAll<HTMLButtonElement>(".vibe-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const text = chip.getAttribute("data-vibe") ?? "";
    vibeInput.value = text;
    void handleVibeSearch(text);
  });
});

museumSelect.addEventListener("change", () => {
  const val = museumSelect.value;
  const validMuseum: MuseumFilter = (MUSEUM_SLUGS as readonly string[]).includes(val)
    ? (val as MuseumFilter)
    : "All";
  void handleFilterChange(state.activeCategory, state.activeEra, validMuseum);
});

eraSelect.addEventListener("change", () => {
  const val = eraSelect.value;
  const validEra: EraFilter = (CURATOR_ERAS as readonly string[]).includes(val)
    ? (val as EraFilter)
    : "All";
  void handleFilterChange(state.activeCategory, validEra, state.activeMuseum);
});

downloadPlacardBtn.addEventListener("click", async () => {
  if (!state.activeMatch) return;
  downloadPlacardBtn.disabled = true;
  const originalLabel = downloadPlacardBtn.textContent;
  downloadPlacardBtn.textContent = "Rendering...";
  try {
    await exportPlacardPng({
      artwork: state.activeMatch,
      queryType: state.queryType,
      queryImage: state.queryImage,
      queryVibeText: state.queryVibeText,
      queryCollectionImages: state.queryCollectionArtworks.map((a) => a.image),
      steerLabel: state.steerText,
    });
    showToast("Placard PNG Downloaded");
  } catch (err) {
    showToast(err instanceof Error ? err.message : "Failed to export Placard PNG");
  } finally {
    downloadPlacardBtn.disabled = false;
    downloadPlacardBtn.textContent = originalLabel;
  }
});

walkGalleryBtn.addEventListener("click", () => {
  void handleWalkGallery();
});

shareLinkBtn.addEventListener("click", () => {
  syncUrlState("replace");
  void navigator.clipboard
    ?.writeText(window.location.href)
    .then(() => showToast("Link Copied"))
    .catch(() => showToast("Copy failed"));
});

newPhotoBtn.addEventListener("click", () => resetToLanding("push"));
logoBtn.addEventListener("click", () => resetToLanding("push"));

function switchAboutTab(tab: "about" | "privacy", moveFocus = false): void {
  const isAbout = tab === "about";
  aboutTabBtn.classList.toggle("active", isAbout);
  aboutTabBtn.setAttribute("aria-selected", String(isAbout));
  privacyTabBtn.classList.toggle("active", !isAbout);
  privacyTabBtn.setAttribute("aria-selected", String(!isAbout));
  aboutTabPanel.hidden = !isAbout;
  privacyTabPanel.hidden = isAbout;
  aboutModalTitle.textContent = isAbout ? "About Placard" : "Privacy";
  if (moveFocus) {
    (isAbout ? aboutTabBtn : privacyTabBtn).focus();
  }
}

aboutTabBtn.addEventListener("click", () => switchAboutTab("about"));
privacyTabBtn.addEventListener("click", () => switchAboutTab("privacy"));
[aboutTabBtn, privacyTabBtn].forEach((tabBtn) => {
  tabBtn.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      switchAboutTab(tabBtn === aboutTabBtn ? "privacy" : "about", true);
    }
  });
});

aboutBtn.addEventListener("click", () => {
  switchAboutTab("about");
  openDialog(aboutModal, closeModalBtn, aboutBtn);
});
closeModalBtn.addEventListener("click", () => closeDialog(aboutModal));
aboutModal.addEventListener("click", (e) => {
  if (e.target === aboutModal) closeDialog(aboutModal);
});

closeLightboxBtn.addEventListener("click", () => closeDialog(lightboxModal));
lightboxModal.addEventListener("click", (e) => {
  if (e.target === lightboxModal) closeDialog(lightboxModal);
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (activeDialog === cropModal) {
      cropModalCtrl.close();
      return;
    }
    if (activeDialog === galleryModal) {
      resetClearConfirm();
    }
    if (activeDialog) {
      closeDialog(activeDialog);
      return;
    }
    if (state.currentView === "reveal") {
      resetToLanding("push");
    }
    return;
  }

  if (e.key === "Tab" && activeDialog) {
    const focusable = getFocusableInside(activeDialog);
    if (focusable.length === 0) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
    return;
  }

  if (activeDialog) return;

  const target = e.target as HTMLElement | null;
  if (
    target &&
    (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT")
  ) {
    return;
  }

  if (e.key === "/") {
    e.preventDefault();
    if (state.currentView !== "landing") {
      resetToLanding("push");
    }
    switchLandingMode("vibe", true);
    return;
  }

  if (state.currentView === "reveal") {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      stepActiveRunner(1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepActiveRunner(-1);
    } else if (e.key === "w" || e.key === "W") {
      e.preventDefault();
      void handleWalkGallery();
    } else if (e.key === "d" || e.key === "D") {
      e.preventDefault();
      downloadPlacardBtn.click();
    } else if (e.key === "s" || e.key === "S") {
      e.preventDefault();
      void toggleSaveArtwork(state.activeMatch);
    } else if ((e.key === "c" || e.key === "C") && state.queryType === "image") {
      e.preventDefault();
      openCropForActivePhoto(cropPhotoBtn);
    }
  }
});

window.addEventListener("popstate", () => {
  const params = new URLSearchParams(window.location.search);
  const workId = params.get("work")?.trim();
  const vibe = params.get("vibe")?.trim();
  const collectionIds = decodeCollectionParam(params.get("collection"));

  if (collectionIds.length > 0 && state.indexCount > 0) {
    void handleSharedCollectionLink(collectionIds);
    return;
  }

  if (activeDialog === galleryModal) {
    resetClearConfirm();
    closeDialog(galleryModal);
  }

  if (workId) {
    const localHit = state.allMatches.find((m) => m.id === workId);
    if (localHit && state.currentView === "reveal") {
      state.activeMatch = localHit;
      renderActiveMatch();
      renderFilmstrip(state.filteredMatches, true);
      return;
    }
    if (state.indexCount > 0) {
      void handleLookupArtwork(workId, "none");
      return;
    }
  }

  if (vibe) {
    void handleVibeSearch(vibe, "none");
    return;
  }

  resetToLanding("none");
});

// Boot static sample strip, PWA cache, saved gallery & static int8 index
const initialParams = new URLSearchParams(window.location.search);
const initialWorkId = initialParams.get("work")?.trim() || null;
const initialVibe = initialParams.get("vibe")?.trim() || null;
const initialCollectionIds = decodeCollectionParam(initialParams.get("collection"));

initPwa({
  onStateChange: renderPwaUi,
  onNetworkChange: (offline) => {
    showToast(offline ? "Offline mode — cached archive active" : "Back online");
  },
});

void refreshSavedGallery();

const samplesReadyPromise = renderSampleStrip();

if (initialVibe && !initialWorkId && initialCollectionIds.length === 0) {
  void samplesReadyPromise.then(() => {
    vibeInput.value = initialVibe;
    switchLandingMode("vibe", false);
    return handleVibeSearch(initialVibe, "none");
  });
}

function renderMuseumToggleList(): void {
  museumToggleList.innerHTML = "";
  for (const m of state.availableMuseums) {
    const label = document.createElement("label");
    label.className = "museum-toggle-item";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = state.enabledMuseums.includes(m.slug);
    checkbox.addEventListener("change", () => {
      if (!checkbox.checked && state.enabledMuseums.length <= 1) {
        checkbox.checked = true;
        showToast("Keep at least one archive enabled");
        return;
      }
      if (checkbox.checked) {
        if (!state.enabledMuseums.includes(m.slug)) {
          state.enabledMuseums = [...state.enabledMuseums, m.slug];
        }
      } else {
        state.enabledMuseums = state.enabledMuseums.filter((s) => s !== m.slug);
      }
      saveEnabledMuseumsToStorage(state.enabledMuseums);
      void callWorker({ type: "set-enabled-museums", museums: state.enabledMuseums });
      if (state.currentView === "reveal" && state.hasWorkerQuery) {
        void handleFilterChange(state.activeCategory, state.activeEra, state.activeMuseum);
      }
    });

    const info = document.createElement("span");
    const nameSpan = document.createElement("span");
    nameSpan.className = "museum-toggle-name";
    nameSpan.textContent = m.linkLabel;

    const sizeMb = ((m.embeddingsBytes + m.metadataBytes) / (1024 * 1024)).toFixed(1);
    const metaSpan = document.createElement("span");
    metaSpan.className = "museum-toggle-meta";
    metaSpan.textContent = `${m.count.toLocaleString()} · ${sizeMb} MB`;

    info.append(nameSpan, metaSpan);
    label.append(checkbox, info);
    museumToggleList.appendChild(label);
  }
}

void callWorker({ type: "init" })
  .then((resp) => {
    if (resp.type === "ready") {
      state.indexCount = resp.count;
      state.availableMuseums = resp.museums ?? [];
      if (state.availableMuseums.length > 0) {
        const availableSlugs = new Set(state.availableMuseums.map((m) => m.slug));
        const filteredEnabled = state.enabledMuseums.filter((s) => availableSlugs.has(s));
        state.enabledMuseums =
          filteredEnabled.length > 0
            ? filteredEnabled
            : state.availableMuseums.map((m) => m.slug);
        void callWorker({ type: "set-enabled-museums", museums: state.enabledMuseums });
        renderMuseumToggleList();
      }
      if (resp.count > 0) {
        if (initialWorkId) {
          void handleLookupArtwork(initialWorkId, "none");
        } else if (initialCollectionIds.length > 0) {
          void handleSharedCollectionLink(initialCollectionIds);
        }
      }
    }
  })
  .catch(() => {
    // Non-fatal on initial landing load
  });
