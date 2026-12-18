import {
  AutoTokenizer,
  CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection,
  Tensor,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type ProgressInfo,
} from "@huggingface/transformers";
import { museumSlugFromObjectId } from "../lib/collection-codec";
import { versionedAssetUrl } from "../lib/data-url";
import { decodeFloat32Base64, decodeMetadataPayload } from "../lib/metadata-codec";
import {
  computeSearchPercent,
  formatBytes,
  ModelDownloadTracker,
} from "../lib/progress-tracker";
import { rerankPhotoCandidates, rerankSteeredCandidates } from "../lib/rerank";
import {
  calibrateMatchPercent,
  extractRowVectorScaled,
  l2Normalize,
  meanCenterAndNormalize,
  scanInt4UnpackedCosineTopK,
  unpackInt4RowEmbeddings,
} from "../lib/vector-math";
import { applyVibeMetadataBoost } from "../lib/vibe-boost";
import {
  CURATOR_DEPARTMENTS,
  CURATOR_ERAS,
  VECTOR_DIMENSIONS,
  type ArtworkRecord,
  type CuratorDepartment,
  type CuratorEra,
  type DataManifest,
  type DepartmentFilter,
  type EraFilter,
  type MuseumFilter,
  type MuseumShardDescriptor,
  type MuseumSlug,
  type RankedArtwork,
  type WorkerRequest,
  type WorkerResponse,
} from "../types";

const MODEL_ID = "Xenova/clip-vit-base-patch32";
const TOP_K_CANDIDATES = 40;
const VIBE_CACHE_MAX = 64;

interface LoadedShard {
  desc: MuseumShardDescriptor;
  metadata: ArtworkRecord[];
  embeddings: Int8Array;
  rowScales: Float32Array;
  departmentMasks: Map<CuratorDepartment, Uint8Array>;
  eraMasks: Map<CuratorEra, Uint8Array>;
  idToLocalIndex: Map<string, number>;
}

let manifestPromise: Promise<DataManifest | null> | null = null;
let loadedManifest: DataManifest | null = null;
let meanVector: Float32Array | null = null;
const shardDescBySlug = new Map<MuseumSlug, MuseumShardDescriptor>();
const loadedShards = new Map<MuseumSlug, LoadedShard>();
const shardPromises = new Map<MuseumSlug, Promise<LoadedShard>>();

let visionPromise: Promise<{
  model: PreTrainedModel;
  backend: string;
}> | null = null;

let textPromise: Promise<{
  tokenizer: PreTrainedTokenizer;
  model: PreTrainedModel;
  backend: string;
}> | null = null;

let lastQueryUnit: Float32Array | null = null;
let baseImageUnit: Float32Array | null = null;
let lastExcludeIndices: Set<number> | null = null;
let lastSteerText = "";
let lastSteerWeight = 0;
let defaultEnabledMuseums: MuseumSlug[] = [];
let visionLoading = false;
let textLoading = false;
let visionReady = false;
let textReady = false;
let activeBackend = "pending";
const vibeVectorCache = new Map<string, Float32Array>();
const visionTracker = new ModelDownloadTracker();
const textTracker = new ModelDownloadTracker();
const shardProgressMap = new Map<MuseumSlug, { loaded: number; total: number; done: boolean }>();
const shardProgressListeners = new Set<() => void>();

function notifyShardProgress(): void {
  for (const listener of shardProgressListeners) {
    listener();
  }
}

function postMsg(msg: WorkerResponse): void {
  self.postMessage(msg);
}

async function hasWebGpu(): Promise<boolean> {
  try {
    const nav = globalThis.navigator as {
      gpu?: { requestAdapter(): Promise<unknown | null> };
    };
    if (!nav?.gpu?.requestAdapter) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function readResponseBytes(
  res: Response,
  fallbackBytes: number,
  onChunk: (loaded: number, total: number) => void
): Promise<Uint8Array> {
  const contentLength = Number(res.headers.get("content-length"));
  const estimatedTotal =
    Number.isFinite(contentLength) && contentLength > 0 ? contentLength : fallbackBytes;

  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    onChunk(buf.byteLength, Math.max(estimatedTotal, buf.byteLength));
    return buf;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      loaded += value.byteLength;
      onChunk(loaded, Math.max(estimatedTotal, loaded));
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onChunk(loaded, Math.max(estimatedTotal, loaded));
  return merged;
}

async function loadManifestFromStatic(): Promise<DataManifest | null> {
  const res = await fetch(versionedAssetUrl("/data/manifest.json"));
  if (!res.ok) {
    throw new Error("Failed to fetch static /data/manifest.json");
  }
  const manifest = (await res.json()) as DataManifest;
  if (
    !manifest ||
    manifest.v !== 1 ||
    !Array.isArray(manifest.museums) ||
    manifest.museums.length === 0 ||
    manifest.totalCount === 0
  ) {
    return null;
  }

  const mean = new Float32Array(manifest.mean);
  if (mean.length !== VECTOR_DIMENSIONS) {
    throw new Error(`Invalid manifest.json mean vector length: ${mean.length}`);
  }

  loadedManifest = manifest;
  meanVector = mean;
  shardDescBySlug.clear();
  for (const desc of manifest.museums) {
    shardDescBySlug.set(desc.slug, desc);
  }
  if (defaultEnabledMuseums.length === 0) {
    defaultEnabledMuseums = manifest.museums.map((m) => m.slug);
  }
  return manifest;
}

async function ensureManifest(): Promise<DataManifest> {
  if (loadedManifest) return loadedManifest;
  if (!manifestPromise) {
    manifestPromise = loadManifestFromStatic();
  }
  const m = await manifestPromise;
  if (!m) {
    manifestPromise = null;
    throw new Error(
      "Collection index is not populated yet. Run py -I scripts/ingest_museums.py to build sharded assets."
    );
  }
  return m;
}

async function fetchAndDecodeShard(desc: MuseumShardDescriptor): Promise<LoadedShard> {
  let metaLoaded = 0;
  let metaTotal = desc.metadataBytes;
  let binLoaded = 0;
  let binTotal = desc.embeddingsBytes;

  const updateShardBytes = () => {
    const loaded = metaLoaded + binLoaded;
    const total = Math.max(metaTotal + binTotal, loaded);
    shardProgressMap.set(desc.slug, { loaded, total, done: false });
    notifyShardProgress();
  };
  updateShardBytes();

  const [metaRes, binRes] = await Promise.all([
    fetch(versionedAssetUrl(`/data/${desc.metadataFile}`)),
    fetch(versionedAssetUrl(`/data/${desc.embeddingsFile}`)),
  ]);

  if (!metaRes.ok || !binRes.ok) {
    throw new Error(`Failed to load ${desc.name} shard files`);
  }

  const [metaBytes, binBytes] = await Promise.all([
    readResponseBytes(metaRes, desc.metadataBytes, (loaded, total) => {
      metaLoaded = loaded;
      metaTotal = total;
      updateShardBytes();
    }),
    readResponseBytes(binRes, desc.embeddingsBytes, (loaded, total) => {
      binLoaded = loaded;
      binTotal = total;
      updateShardBytes();
    }),
  ]);

  const rawMeta = JSON.parse(new TextDecoder().decode(metaBytes)) as unknown;
  const binBuffer =
    binBytes.byteOffset === 0 && binBytes.byteLength === binBytes.buffer.byteLength
      ? (binBytes.buffer as ArrayBuffer)
      : (binBytes.buffer.slice(
          binBytes.byteOffset,
          binBytes.byteOffset + binBytes.byteLength
        ) as ArrayBuffer);

  const metadata = decodeMetadataPayload(rawMeta);
  if (metadata.length !== desc.count) {
    throw new Error(
      `Shard ${desc.slug} metadata count mismatch: ${metadata.length} !== ${desc.count}`
    );
  }

  const { matrix, rowScales } = unpackInt4RowEmbeddings(
    binBuffer,
    desc.count,
    VECTOR_DIMENSIONS
  );

  const departmentMasks = new Map<CuratorDepartment, Uint8Array>();
  for (const dept of CURATOR_DEPARTMENTS) {
    const mask = new Uint8Array(desc.count);
    for (let i = 0; i < desc.count; i += 1) {
      mask[i] = metadata[i].department === dept ? 1 : 0;
    }
    departmentMasks.set(dept, mask);
  }

  const eraMasks = new Map<CuratorEra, Uint8Array>();
  for (const era of CURATOR_ERAS) {
    const mask = new Uint8Array(desc.count);
    for (let i = 0; i < desc.count; i += 1) {
      mask[i] = metadata[i].era === era ? 1 : 0;
    }
    eraMasks.set(era, mask);
  }

  const idToLocalIndex = new Map<string, number>();
  for (let i = 0; i < desc.count; i += 1) {
    idToLocalIndex.set(metadata[i].id, i);
  }

  const shard: LoadedShard = {
    desc,
    metadata,
    embeddings: matrix,
    rowScales,
    departmentMasks,
    eraMasks,
    idToLocalIndex,
  };
  loadedShards.set(desc.slug, shard);
  const finalTotal = Math.max(metaTotal + binTotal, metaLoaded + binLoaded, 1);
  shardProgressMap.set(desc.slug, { loaded: finalTotal, total: finalTotal, done: true });
  notifyShardProgress();
  return shard;
}

function ensureSingleShard(slug: MuseumSlug): Promise<LoadedShard> {
  const existing = loadedShards.get(slug);
  if (existing) return Promise.resolve(existing);

  const inFlight = shardPromises.get(slug);
  if (inFlight) return inFlight;

  const desc = shardDescBySlug.get(slug);
  if (!desc) {
    return Promise.reject(new Error(`Unknown museum archive: ${slug}`));
  }

  const promise = fetchAndDecodeShard(desc).catch((err) => {
    shardPromises.delete(slug);
    shardProgressMap.delete(slug);
    notifyShardProgress();
    throw err;
  });
  shardPromises.set(slug, promise);
  return promise;
}

async function ensureShards(slugs: readonly MuseumSlug[]): Promise<LoadedShard[]> {
  const unique = Array.from(new Set(slugs)).filter((s) => shardDescBySlug.has(s));
  if (unique.length === 0) {
    throw new Error("No enabled museum archives available to search");
  }

  return Promise.all(unique.map((s) => ensureSingleShard(s)));
}

function resolveTargetSlugs(
  manifest: DataManifest,
  museumFilter: MuseumFilter = "All",
  enabledMuseums?: MuseumSlug[]
): MuseumSlug[] {
  if (enabledMuseums && enabledMuseums.length > 0) {
    defaultEnabledMuseums = enabledMuseums.filter((s) => shardDescBySlug.has(s));
  }
  if (museumFilter !== "All") {
    return shardDescBySlug.has(museumFilter) ? [museumFilter] : [];
  }
  if (defaultEnabledMuseums.length > 0) {
    return defaultEnabledMuseums;
  }
  return manifest.museums.map((m) => m.slug);
}

function findDescriptorByGlobalIndex(
  manifest: DataManifest,
  globalIndex: number
): { desc: MuseumShardDescriptor; localIndex: number } {
  for (const desc of manifest.museums) {
    if (globalIndex >= desc.offset && globalIndex < desc.offset + desc.count) {
      return { desc, localIndex: globalIndex - desc.offset };
    }
  }
  throw new RangeError(`Artwork index ${globalIndex} is out of bounds`);
}

async function loadVisionEncoder(): Promise<{
  model: PreTrainedModel;
  backend: string;
}> {
  visionLoading = true;
  try {
    const gpuReady = await hasWebGpu();
    const progress_callback = (info: ProgressInfo) => visionTracker.handleProgress(info);

    if (gpuReady) {
      try {
        const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
          device: "webgpu",
          dtype: "q4f16",
          progress_callback,
        });
        activeBackend = "webgpu-q4f16";
        visionReady = true;
        visionTracker.markComplete();
        return { model, backend: activeBackend };
      } catch {
        visionTracker.reset();
      }
    }

    const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
      device: "wasm",
      dtype: "uint8",
      progress_callback,
    });
    activeBackend = "wasm-uint8";
    visionReady = true;
    visionTracker.markComplete();
    return { model, backend: activeBackend };
  } finally {
    visionLoading = false;
  }
}

async function ensureVisionEncoder() {
  if (!visionPromise) {
    visionPromise = loadVisionEncoder().catch((err) => {
      visionPromise = null;
      visionReady = false;
      visionTracker.reset();
      throw err;
    });
  }
  return visionPromise;
}

async function loadTextEncoder(): Promise<{
  tokenizer: PreTrainedTokenizer;
  model: PreTrainedModel;
  backend: string;
}> {
  textLoading = true;
  try {
    const gpuReady = await hasWebGpu();
    const progress_callback = (info: ProgressInfo) => textTracker.handleProgress(info);
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, {
      progress_callback,
    });

    if (gpuReady) {
      try {
        const model = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, {
          device: "webgpu",
          dtype: "q4f16",
          progress_callback,
        });
        activeBackend = "webgpu-q4f16";
        textReady = true;
        textTracker.markComplete();
        return { tokenizer, model, backend: activeBackend };
      } catch {
        textTracker.reset();
      }
    }

    const model = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, {
      device: "wasm",
      dtype: "uint8",
      progress_callback,
    });
    activeBackend = "wasm-uint8";
    textReady = true;
    textTracker.markComplete();
    return { tokenizer, model, backend: activeBackend };
  } finally {
    textLoading = false;
  }
}

async function ensureTextEncoder() {
  if (!textPromise) {
    textPromise = loadTextEncoder().catch((err) => {
      textPromise = null;
      textReady = false;
      textTracker.reset();
      throw err;
    });
  }
  return textPromise;
}

interface RequestProgressController {
  setPhase: (
    nextPhase: "loading" | "encoding" | "scanning" | "reranking" | "done",
    label: string,
    detail?: string,
    scanFraction?: number
  ) => void;
  cleanup: () => void;
}

function createRequestProgress(
  reqId: number,
  options: {
    basePercent: number;
    modelKind: "vision" | "text" | "none";
    targetSlugs: readonly MuseumSlug[];
  }
): RequestProgressController {
  const modelNeeded =
    (options.modelKind === "vision" && !visionReady) ||
    (options.modelKind === "text" && !textReady);
  const missingSlugs = Array.from(new Set(options.targetSlugs)).filter(
    (s) => !loadedShards.has(s)
  );
  const shardsNeeded = missingSlugs.length > 0;

  let phase: "loading" | "encoding" | "scanning" | "reranking" | "done" = "loading";
  let lastPercent = Math.max(0, Math.min(100, Math.round(options.basePercent)));
  let lastKey = "";

  const emit = (percent: number, label: string, detail = "") => {
    const clamped = Math.max(lastPercent, Math.min(100, Math.round(percent)));
    const key = `${clamped}|${label}|${detail}`;
    if (key === lastKey) return;
    lastPercent = clamped;
    lastKey = key;
    postMsg({ id: reqId, type: "progress", percent: clamped, label, detail });
  };

  const emitLoadingSnapshot = () => {
    if (phase !== "loading") return;

    const modelSnap =
      options.modelKind === "vision" && modelNeeded
        ? visionTracker.getSnapshot()
        : options.modelKind === "text" && modelNeeded
          ? textTracker.getSnapshot()
          : { fraction: 1, loadedBytes: 0, totalBytes: 0, hasWeightBytes: false, done: true };

    let loadedShardBytes = 0;
    let totalShardBytes = 0;
    let doneCount = 0;
    if (shardsNeeded) {
      for (const slug of missingSlugs) {
        const desc = shardDescBySlug.get(slug);
        const fallbackTotal = desc ? desc.metadataBytes + desc.embeddingsBytes : 0;
        const progress = shardProgressMap.get(slug);
        if (loadedShards.has(slug) || progress?.done) {
          const size = Math.max(progress?.total ?? 0, fallbackTotal);
          loadedShardBytes += size;
          totalShardBytes += size;
          doneCount += 1;
        } else if (progress) {
          loadedShardBytes += progress.loaded;
          totalShardBytes += Math.max(progress.total, fallbackTotal);
        } else {
          totalShardBytes += fallbackTotal;
        }
      }
    }

    const shardsFraction = !shardsNeeded
      ? 1
      : totalShardBytes > 0
        ? Math.min(1, loadedShardBytes / totalShardBytes)
        : doneCount / missingSlugs.length;

    const pct = computeSearchPercent({
      basePercent: options.basePercent,
      phase: "loading",
      modelNeeded,
      modelFraction: modelSnap.fraction,
      shardsNeeded,
      shardsFraction,
      scanFraction: 0,
    });

    if (modelNeeded && !modelSnap.done) {
      const label = options.modelKind === "vision" ? "Loading CLIP vision" : "Loading CLIP text";
      let detail = "Preparing model files";
      if (modelSnap.hasWeightBytes && modelSnap.loadedBytes >= modelSnap.totalBytes) {
        detail = "Initializing local AI runtime";
      } else if (modelSnap.hasWeightBytes) {
        detail = `Downloading model · ${formatBytes(modelSnap.loadedBytes)} / ${formatBytes(modelSnap.totalBytes)}`;
      }
      emit(pct, label, detail);
      return;
    }

    if (shardsNeeded && doneCount < missingSlugs.length) {
      const totalLabel = totalShardBytes > 0 ? `${formatBytes(loadedShardBytes)} / ${formatBytes(totalShardBytes)}` : `${doneCount}/${missingSlugs.length}`;
      emit(
        pct,
        "Loading museum archives",
        `${totalLabel} · ${doneCount}/${missingSlugs.length} museums`
      );
      return;
    }

    if (modelNeeded || shardsNeeded) {
      emit(pct, "Preparing archive scan", "Finalizing local resources");
    }
  };

  const unsubscribers: Array<() => void> = [];
  if (modelNeeded) {
    const tracker = options.modelKind === "vision" ? visionTracker : textTracker;
    unsubscribers.push(tracker.subscribe(emitLoadingSnapshot));
  }
  if (shardsNeeded) {
    shardProgressListeners.add(emitLoadingSnapshot);
    unsubscribers.push(() => {
      shardProgressListeners.delete(emitLoadingSnapshot);
    });
  }

  if (modelNeeded || shardsNeeded) {
    emitLoadingSnapshot();
  }

  return {
    setPhase(nextPhase, label, detail = "", scanFraction = 0) {
      phase = nextPhase;
      const pct = computeSearchPercent({
        basePercent: options.basePercent,
        phase: nextPhase,
        modelNeeded,
        modelFraction: 1,
        shardsNeeded,
        shardsFraction: 1,
        scanFraction,
      });
      emit(pct, label, detail);
    },
    cleanup() {
      for (const unsub of unsubscribers) {
        unsub();
      }
      unsubscribers.length = 0;
    },
  };
}

function getShardFilterMask(
  shard: LoadedShard,
  department: DepartmentFilter,
  era: EraFilter
): Uint8Array | null {
  const deptMask = department === "All" ? null : (shard.departmentMasks.get(department) ?? null);
  const eraMask = era === "All" ? null : (shard.eraMasks.get(era) ?? null);
  if (!deptMask && !eraMask) return null;
  if (!deptMask) return eraMask;
  if (!eraMask) return deptMask;

  const combined = new Uint8Array(shard.desc.count);
  for (let i = 0; i < shard.desc.count; i += 1) {
    combined[i] = deptMask[i] & eraMask[i];
  }
  return combined;
}

function rankCandidatesAcrossShards(
  shards: LoadedShard[],
  queryUnit: Float32Array,
  options: {
    mode: "photo" | "vibe" | "walk";
    department: DepartmentFilter;
    era: EraFilter;
    palette?: string[];
    aspectRatio?: number;
    queryText?: string;
    excludeIndices?: ReadonlySet<number> | null;
    steerText?: string;
    steerWeight?: number;
    onShardScanned?: (scannedWorks: number, totalWorks: number, museumLabel: string) => void;
    onReranking?: () => void;
  }
): RankedArtwork[] {
  const mergedHits: Array<{ index: number; clipScore: number; record: ArtworkRecord }> = [];
  const totalWorks = shards.reduce((acc, s) => acc + s.desc.count, 0);
  let scannedWorks = 0;

  for (const shard of shards) {
    let localExclude: Set<number> | null = null;
    if (options.excludeIndices && options.excludeIndices.size > 0) {
      for (const gIdx of options.excludeIndices) {
        const local = gIdx - shard.desc.offset;
        if (local >= 0 && local < shard.desc.count) {
          if (!localExclude) localExclude = new Set<number>();
          localExclude.add(local);
        }
      }
    }

    const hits = scanInt4UnpackedCosineTopK(
      queryUnit,
      shard.embeddings,
      shard.rowScales,
      shard.desc.count,
      VECTOR_DIMENSIONS,
      {
        topK: TOP_K_CANDIDATES,
        excludeIndices: localExclude,
        filterMask: getShardFilterMask(shard, options.department, options.era),
      }
    );

    for (const hit of hits) {
      mergedHits.push({
        index: shard.desc.offset + hit.index,
        clipScore: hit.clipScore,
        record: shard.metadata[hit.index],
      });
    }

    scannedWorks += shard.desc.count;
    options.onShardScanned?.(scannedWorks, totalWorks, shard.desc.linkLabel);
  }

  options.onReranking?.();

  mergedHits.sort((a, b) => b.clipScore - a.clipScore);
  const topCandidates = mergedHits.slice(0, TOP_K_CANDIDATES);

  if (
    (options.mode === "photo" || options.mode === "walk") &&
    options.steerText?.trim() &&
    (options.steerWeight ?? 0) > 0
  ) {
    return rerankSteeredCandidates(
      topCandidates,
      options.steerText,
      options.steerWeight!,
      options.palette,
      options.aspectRatio,
      options.mode
    );
  }

  if (options.mode === "photo") {
    return rerankPhotoCandidates(
      topCandidates,
      options.palette ?? [],
      options.aspectRatio ?? 1.0
    );
  }

  if (options.mode === "vibe") {
    return applyVibeMetadataBoost(topCandidates, options.queryText ?? "");
  }

  return topCandidates.map((hit) => ({
    ...hit.record,
    index: hit.index,
    clipScore: hit.clipScore,
    score: hit.clipScore,
    matchPercent: calibrateMatchPercent(hit.clipScore, "walk"),
  }));
}

function toRankedSource(shard: LoadedShard, localIndex: number): RankedArtwork {
  return {
    ...shard.metadata[localIndex],
    index: shard.desc.offset + localIndex,
    clipScore: 1,
    score: 1,
    matchPercent: 100,
  };
}

function cacheVibeVector(key: string, vec: Float32Array): void {
  if (vibeVectorCache.size >= VIBE_CACHE_MAX) {
    const oldest = vibeVectorCache.keys().next().value;
    if (oldest !== undefined) {
      vibeVectorCache.delete(oldest);
    }
  }
  vibeVectorCache.set(key, vec);
}

async function encodeTextQuery(queryText: string): Promise<Float32Array> {
  const cacheKey = queryText.trim().toLowerCase().replace(/\s+/g, " ");
  const cached = vibeVectorCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const textEnc = await ensureTextEncoder();
  const textInputs = textEnc.tokenizer([queryText], {
    padding: true,
    truncation: true,
  });
  const output = (await textEnc.model(textInputs)) as {
    text_embeds?: { data: ArrayLike<number> };
  };
  if (!output?.text_embeds?.data) {
    throw new Error("CLIP text model did not return text_embeds");
  }

  const textUnit = l2Normalize(output.text_embeds.data);
  cacheVibeVector(cacheKey, textUnit);
  return textUnit;
}

function blendVectorsToUnit(baseUnit: ArrayLike<number>, steerUnit: ArrayLike<number>, steerWeight: number): Float32Array {
  const alpha = Number.isFinite(steerWeight) ? Math.max(0, Math.min(1, steerWeight)) : 0;
  const baseWeight = 1 - alpha;
  const out = new Float32Array(baseUnit.length);
  for (let i = 0; i < baseUnit.length; i += 1) {
    out[i] = baseWeight * baseUnit[i] + alpha * steerUnit[i];
  }
  return l2Normalize(out);
}

self.addEventListener("message", async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;

  try {
    if (req.type === "init") {
      try {
        manifestPromise = loadManifestFromStatic();
        const manifest = await manifestPromise;
        if (manifest) {
          postMsg({
            id: req.id,
            type: "ready",
            count: manifest.totalCount,
            backend: activeBackend,
            museums: manifest.museums,
          });
        } else {
          manifestPromise = null;
          postMsg({ id: req.id, type: "ready", count: 0, backend: "placeholder", museums: [] });
        }
      } catch {
        manifestPromise = null;
        postMsg({ id: req.id, type: "ready", count: 0, backend: "uninitialized", museums: [] });
      }
      return;
    }

    if (req.type === "prewarm-vision") {
      if (loadedManifest && !textLoading && !visionPromise) {
        void ensureVisionEncoder().catch(() => undefined);
      }
      return;
    }

    if (req.type === "prewarm-text") {
      if (loadedManifest && !visionLoading && !textPromise) {
        void ensureTextEncoder().catch(() => undefined);
      }
      return;
    }

    if (req.type === "set-enabled-museums") {
      await ensureManifest();
      defaultEnabledMuseums = req.museums.filter((s) => shardDescBySlug.has(s));
      postMsg({ id: req.id, type: "ack" });
      return;
    }

    if (req.type === "set-query-vector") {
      lastQueryUnit = decodeFloat32Base64(req.vectorB64, VECTOR_DIMENSIONS);
      baseImageUnit = lastQueryUnit;
      lastExcludeIndices = null;
      lastSteerText = "";
      lastSteerWeight = 0;
      postMsg({ id: req.id, type: "ack" });
      return;
    }

    if (req.type === "search-photo") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);

      const prog = createRequestProgress(req.id, {
        basePercent: 10,
        modelKind: "vision",
        targetSlugs,
      });

      try {
        const [vision, shards] = await Promise.all([
          ensureVisionEncoder(),
          ensureShards(targetSlugs),
        ]);

        const scanTotal = shards.reduce((acc, s) => acc + s.desc.count, 0);
        prog.setPhase("encoding", "Encoding photograph", "Running CLIP ViT-B/32");

        const pixelTensor = new Tensor("float32", req.pixelValues, [1, 3, 224, 224]);
        const output = (await vision.model({ pixel_values: pixelTensor })) as {
          image_embeds?: { data: ArrayLike<number> };
        };
        if (!output?.image_embeds?.data || !meanVector) {
          throw new Error("CLIP vision model did not return image_embeds");
        }

        lastQueryUnit = meanCenterAndNormalize(output.image_embeds.data, meanVector);
        baseImageUnit = lastQueryUnit;
        lastExcludeIndices = null;
        lastSteerText = "";
        lastSteerWeight = 0;

        prog.setPhase(
          "scanning",
          `Scanning ${scanTotal.toLocaleString()} works`,
          `0 / ${scanTotal.toLocaleString()} works`
        );

        const department = req.department ?? "All";
        const era = req.era ?? "All";
        const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
          mode: "photo",
          department,
          era,
          palette: req.palette,
          aspectRatio: req.aspectRatio,
          onShardScanned: (scanned, total, museumLabel) => {
            prog.setPhase(
              "scanning",
              `Scanning ${total.toLocaleString()} works`,
              `${scanned.toLocaleString()} / ${total.toLocaleString()} · ${museumLabel}`,
              total > 0 ? scanned / total : 1
            );
          },
          onReranking: () => {
            prog.setPhase("reranking", "Refining palette & match", "Ranking top works");
          },
        });

        prog.setPhase("done", "Match ready", "");
        postMsg({ id: req.id, type: "results", mode: "photo", department, era, museum, results });
      } finally {
        prog.cleanup();
      }
      return;
    }

    if (req.type === "search-vibe") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);

      const cacheKey = req.queryText.trim().toLowerCase().replace(/\s+/g, " ");
      const hasCachedText = vibeVectorCache.has(cacheKey);
      const prog = createRequestProgress(req.id, {
        basePercent: 6,
        modelKind: hasCachedText ? "none" : "text",
        targetSlugs,
      });

      try {
        const [, shards] = await Promise.all([
          hasCachedText ? Promise.resolve(null) : ensureTextEncoder(),
          ensureShards(targetSlugs),
        ]);

        const scanTotal = shards.reduce((acc, s) => acc + s.desc.count, 0);
        prog.setPhase("encoding", "Encoding mood query", `“${req.queryText}”`);
        const textUnit = await encodeTextQuery(req.queryText);

        lastQueryUnit = textUnit;
        baseImageUnit = null;
        lastExcludeIndices = null;
        lastSteerText = "";
        lastSteerWeight = 0;

        prog.setPhase(
          "scanning",
          `Scanning ${scanTotal.toLocaleString()} works`,
          `0 / ${scanTotal.toLocaleString()} works`
        );

        const department = req.department ?? "All";
        const era = req.era ?? "All";
        const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
          mode: "vibe",
          department,
          era,
          queryText: req.queryText,
          onShardScanned: (scanned, total, museumLabel) => {
            prog.setPhase(
              "scanning",
              `Scanning ${total.toLocaleString()} works`,
              `${scanned.toLocaleString()} / ${total.toLocaleString()} · ${museumLabel}`,
              total > 0 ? scanned / total : 1
            );
          },
          onReranking: () => {
            prog.setPhase("reranking", "Refining mood matches", "Ranking top works");
          },
        });

        prog.setPhase("done", "Match ready", "");
        postMsg({ id: req.id, type: "results", mode: "vibe", department, era, museum, results });
      } finally {
        prog.cleanup();
      }
      return;
    }

    if (req.type === "walk-gallery") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);
      const { desc: srcDesc, localIndex } = findDescriptorByGlobalIndex(
        manifest,
        req.artworkIndex
      );

      const neededSlugs = Array.from(new Set([srcDesc.slug, ...targetSlugs]));
      const prog = createRequestProgress(req.id, {
        basePercent: 8,
        modelKind: "none",
        targetSlugs: neededSlugs,
      });

      try {
        const loaded = await ensureShards(neededSlugs);
        const srcShard = loaded.find((s) => s.desc.slug === srcDesc.slug)!;
        const targetShards = loaded.filter((s) => targetSlugs.includes(s.desc.slug));
        const scanTotal = targetShards.reduce((acc, s) => acc + s.desc.count, 0);

        lastQueryUnit = extractRowVectorScaled(
          srcShard.embeddings,
          localIndex,
          srcShard.rowScales[localIndex],
          VECTOR_DIMENSIONS
        );
        baseImageUnit = lastQueryUnit;
        lastExcludeIndices = new Set([req.artworkIndex]);
        lastSteerText = "";
        lastSteerWeight = 0;

        prog.setPhase(
          "scanning",
          `Scanning ${scanTotal.toLocaleString()} works`,
          `0 / ${scanTotal.toLocaleString()} works`
        );

        const department = req.department ?? "All";
        const era = req.era ?? "All";
        const results = rankCandidatesAcrossShards(targetShards, lastQueryUnit, {
          mode: "walk",
          department,
          era,
          excludeIndices: lastExcludeIndices,
          onShardScanned: (scanned, total, museumLabel) => {
            prog.setPhase(
              "scanning",
              `Scanning ${total.toLocaleString()} works`,
              `${scanned.toLocaleString()} / ${total.toLocaleString()} · ${museumLabel}`,
              total > 0 ? scanned / total : 1
            );
          },
          onReranking: () => {
            prog.setPhase("reranking", "Curating neighboring works", "Ranking top works");
          },
        });

        prog.setPhase("done", "Match ready", "");
        postMsg({
          id: req.id,
          type: "results",
          mode: "walk",
          department,
          era,
          museum,
          source: toRankedSource(srcShard, localIndex),
          results,
        });
      } finally {
        prog.cleanup();
      }
      return;
    }

    if (req.type === "lookup-artwork") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const srcSlug = museumSlugFromObjectId(req.objectId);
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);
      const neededSlugs = Array.from(new Set([srcSlug, ...targetSlugs]));

      const prog = createRequestProgress(req.id, {
        basePercent: 8,
        modelKind: "none",
        targetSlugs: neededSlugs,
      });

      try {
        const loaded = await ensureShards(neededSlugs);
        const srcShard = loaded.find((s) => s.desc.slug === srcSlug);
        if (!srcShard) {
          throw new Error(`Archive ${srcSlug} is not available`);
        }
        const localIndex = srcShard.idToLocalIndex.get(req.objectId);
        if (localIndex === undefined) {
          throw new Error(`Artwork No. ${req.objectId} was not found in this index`);
        }

        const globalIndex = srcShard.desc.offset + localIndex;
        const targetShards = loaded.filter((s) => targetSlugs.includes(s.desc.slug));
        const scanTotal = targetShards.reduce((acc, s) => acc + s.desc.count, 0);

        lastQueryUnit = extractRowVectorScaled(
          srcShard.embeddings,
          localIndex,
          srcShard.rowScales[localIndex],
          VECTOR_DIMENSIONS
        );
        baseImageUnit = lastQueryUnit;
        lastExcludeIndices = new Set([globalIndex]);
        lastSteerText = "";
        lastSteerWeight = 0;

        prog.setPhase(
          "scanning",
          `Scanning ${scanTotal.toLocaleString()} works`,
          `0 / ${scanTotal.toLocaleString()} works`
        );

        const department = req.department ?? "All";
        const era = req.era ?? "All";
        const neighbors = rankCandidatesAcrossShards(targetShards, lastQueryUnit, {
          mode: "walk",
          department,
          era,
          excludeIndices: lastExcludeIndices,
          onShardScanned: (scanned, total, museumLabel) => {
            prog.setPhase(
              "scanning",
              `Scanning ${total.toLocaleString()} works`,
              `${scanned.toLocaleString()} / ${total.toLocaleString()} · ${museumLabel}`,
              total > 0 ? scanned / total : 1
            );
          },
          onReranking: () => {
            prog.setPhase("reranking", "Opening catalogue work", "Ranking related works");
          },
        });
        const source = toRankedSource(srcShard, localIndex);
        prog.setPhase("done", "Match ready", "");
        postMsg({
          id: req.id,
          type: "results",
          mode: "walk",
          department,
          era,
          museum,
          source,
          results: [source, ...neighbors],
        });
      } finally {
        prog.cleanup();
      }
      return;
    }

    if (req.type === "steer-query") {
      const manifest = await ensureManifest();
      if (!baseImageUnit) {
        throw new Error("No base photograph or artwork query is active to steer");
      }
      const museum = req.museum ?? "All";
      const department = req.department ?? "All";
      const era = req.era ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);

      const trimmed = req.steerText.trim();
      const weight = Number.isFinite(req.steerWeight)
        ? Math.max(0, Math.min(1, req.steerWeight))
        : 0;

      if (!trimmed || weight <= 0) {
        const shards = await ensureShards(targetSlugs);
        lastQueryUnit = baseImageUnit;
        lastSteerText = "";
        lastSteerWeight = 0;
        const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
          mode: req.queryMode,
          department,
          era,
          palette: req.palette,
          aspectRatio: req.aspectRatio,
          excludeIndices: lastExcludeIndices,
        });
        postMsg({ id: req.id, type: "results", mode: req.queryMode, department, era, museum, results });
        return;
      }

      let unsubSteer: (() => void) | null = null;
      if (!textReady) {
        let lastSteerPct = -1;
        const emitSteerProgress = () => {
          const snap = textTracker.getSnapshot();
          const pct = Math.max(0, Math.min(95, Math.round(snap.fraction * 95)));
          if (pct !== lastSteerPct) {
            lastSteerPct = pct;
            postMsg({
              id: req.id,
              type: "progress",
              percent: pct,
              label: "Loading CLIP text",
              detail: snap.hasWeightBytes
                ? `Downloading model · ${formatBytes(snap.loadedBytes)} / ${formatBytes(snap.totalBytes)}`
                : undefined,
            });
          }
        };
        unsubSteer = textTracker.subscribe(emitSteerProgress);
        emitSteerProgress();
      }

      let textUnit: Float32Array;
      let shards: LoadedShard[];
      try {
        [textUnit, shards] = await Promise.all([
          encodeTextQuery(trimmed),
          ensureShards(targetSlugs),
        ]);
      } finally {
        unsubSteer?.();
      }

      lastQueryUnit = blendVectorsToUnit(baseImageUnit, textUnit, weight);
      lastSteerText = trimmed;
      lastSteerWeight = weight;

      const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
        mode: req.queryMode,
        department,
        era,
        palette: req.palette,
        aspectRatio: req.aspectRatio,
        excludeIndices: lastExcludeIndices,
        steerText: trimmed,
        steerWeight: weight,
      });
      postMsg({ id: req.id, type: "results", mode: req.queryMode, department, era, museum, results });
      return;
    }

    if (req.type === "walk-collection") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);
      const sourceSlugs = req.objectIds.map((id) => museumSlugFromObjectId(id));
      const neededSlugs = Array.from(new Set([...sourceSlugs, ...targetSlugs]));

      const prog = createRequestProgress(req.id, {
        basePercent: 8,
        modelKind: "none",
        targetSlugs: neededSlugs,
      });

      try {
        const loaded = await ensureShards(neededSlugs);
        const loadedMap = new Map(loaded.map((s) => [s.desc.slug, s]));
        const targetShards = loaded.filter((s) => targetSlugs.includes(s.desc.slug));
        const scanTotal = targetShards.reduce((acc, s) => acc + s.desc.count, 0);

        const acc = new Float32Array(VECTOR_DIMENSIONS);
        const excludeSet = new Set<number>();
        let validCount = 0;

        for (const id of req.objectIds) {
          const slug = museumSlugFromObjectId(id);
          const shard = loadedMap.get(slug);
          if (!shard) continue;
          const localIdx = shard.idToLocalIndex.get(id);
          if (localIdx === undefined) continue;
          const globalIdx = shard.desc.offset + localIdx;
          if (excludeSet.has(globalIdx)) continue;

          excludeSet.add(globalIdx);
          const vec = extractRowVectorScaled(
            shard.embeddings,
            localIdx,
            shard.rowScales[localIdx],
            VECTOR_DIMENSIONS
          );
          for (let j = 0; j < VECTOR_DIMENSIONS; j += 1) {
            acc[j] += vec[j];
          }
          validCount += 1;
        }

        if (validCount === 0) {
          throw new Error("None of the saved works were found in this index");
        }

        const centroid = l2Normalize(acc);
        baseImageUnit = centroid;
        lastQueryUnit = centroid;
        lastExcludeIndices = excludeSet;
        lastSteerText = "";
        lastSteerWeight = 0;

        prog.setPhase(
          "scanning",
          `Scanning ${scanTotal.toLocaleString()} works`,
          `0 / ${scanTotal.toLocaleString()} works`
        );

        const department = req.department ?? "All";
        const era = req.era ?? "All";
        const results = rankCandidatesAcrossShards(targetShards, lastQueryUnit, {
          mode: "walk",
          department,
          era,
          excludeIndices: lastExcludeIndices,
          onShardScanned: (scanned, total, museumLabel) => {
            prog.setPhase(
              "scanning",
              `Scanning ${total.toLocaleString()} works`,
              `${scanned.toLocaleString()} / ${total.toLocaleString()} · ${museumLabel}`,
              total > 0 ? scanned / total : 1
            );
          },
          onReranking: () => {
            prog.setPhase("reranking", "Curating collection walk", "Ranking top works");
          },
        });
        prog.setPhase("done", "Match ready", "");
        postMsg({
          id: req.id,
          type: "results",
          mode: "walk",
          department,
          era,
          museum,
          results,
        });
      } finally {
        prog.cleanup();
      }
      return;
    }

    if (req.type === "lookup-batch") {
      await ensureManifest();
      const neededSlugs = Array.from(
        new Set(
          req.objectIds
            .map((id) => museumSlugFromObjectId(id))
            .filter((slug) => shardDescBySlug.has(slug))
        )
      );
      const loaded = neededSlugs.length > 0 ? await ensureShards(neededSlugs) : [];
      const loadedMap = new Map(loaded.map((s) => [s.desc.slug, s]));

      const artworks: RankedArtwork[] = [];
      const missingIds: string[] = [];
      const seen = new Set<string>();
      for (const id of req.objectIds) {
        if (!id || seen.has(id)) continue;
        seen.add(id);
        const slug = museumSlugFromObjectId(id);
        const shard = loadedMap.get(slug);
        const localIdx = shard?.idToLocalIndex.get(id);
        if (!shard || localIdx === undefined) {
          missingIds.push(id);
        } else {
          artworks.push(toRankedSource(shard, localIdx));
        }
      }
      postMsg({ id: req.id, type: "batch", artworks, missingIds });
      return;
    }

    if (req.type === "filter-department") {
      if (!lastQueryUnit) {
        throw new Error("No active query vector available for department scan");
      }
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const era = req.era ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);
      const shards = await ensureShards(targetSlugs);

      const excludeIndices =
        lastExcludeIndices ??
        (req.queryMode === "walk" && req.artworkIndex !== undefined
          ? new Set([req.artworkIndex])
          : null);
      const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
        mode: req.queryMode,
        department: req.department,
        era,
        palette: req.palette,
        aspectRatio: req.aspectRatio,
        queryText: req.queryText,
        excludeIndices,
        steerText: req.queryMode !== "vibe" ? lastSteerText : undefined,
        steerWeight: req.queryMode !== "vibe" ? lastSteerWeight : undefined,
      });
      postMsg({
        id: req.id,
        type: "results",
        mode: req.queryMode,
        department: req.department,
        era,
        museum,
        results,
      });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown worker search error";
    postMsg({ id: req.id, type: "error", message });
  }
});
