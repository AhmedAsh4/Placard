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
let activeBackend = "pending";
const vibeVectorCache = new Map<string, Float32Array>();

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

function makeProgressReporter(reqId: number | null, label: string) {
  let lastPercent = -1;
  return (info: ProgressInfo) => {
    if (reqId === null) return;
    if (info.status === "progress" && typeof info.progress === "number") {
      const pct = Math.max(0, Math.min(100, Math.round(info.progress)));
      if (pct !== lastPercent) {
        lastPercent = pct;
        postMsg({ id: reqId, type: "progress", percent: pct, label });
      }
    }
  };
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
  const [metaRes, binRes] = await Promise.all([
    fetch(versionedAssetUrl(`/data/${desc.metadataFile}`)),
    fetch(versionedAssetUrl(`/data/${desc.embeddingsFile}`)),
  ]);

  if (!metaRes.ok || !binRes.ok) {
    throw new Error(`Failed to load ${desc.name} shard files`);
  }

  const [rawMeta, binBuffer] = await Promise.all([metaRes.json(), binRes.arrayBuffer()]);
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
    throw err;
  });
  shardPromises.set(slug, promise);
  return promise;
}

async function ensureShards(
  slugs: readonly MuseumSlug[],
  reqId: number | null
): Promise<LoadedShard[]> {
  const unique = Array.from(new Set(slugs)).filter((s) => shardDescBySlug.has(s));
  if (unique.length === 0) {
    throw new Error("No enabled museum archives available to search");
  }

  const missing = unique.filter((s) => !loadedShards.has(s));
  if (missing.length > 0 && reqId !== null) {
    const names = missing.map((s) => shardDescBySlug.get(s)?.linkLabel ?? s).join(", ");
    postMsg({ id: reqId, type: "status", message: `Loading ${names} archive` });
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

async function loadVisionEncoder(reqId: number | null): Promise<{
  model: PreTrainedModel;
  backend: string;
}> {
  visionLoading = true;
  try {
    const gpuReady = await hasWebGpu();
    const progress_callback = makeProgressReporter(reqId, "Loading CLIP vision");

    if (gpuReady) {
      try {
        const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
          device: "webgpu",
          dtype: "q4f16",
          progress_callback,
        });
        activeBackend = "webgpu-q4f16";
        return { model, backend: activeBackend };
      } catch {
        // Fallback to uint8 WASM
      }
    }

    const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, {
      device: "wasm",
      dtype: "uint8",
      progress_callback,
    });
    activeBackend = "wasm-uint8";
    return { model, backend: activeBackend };
  } finally {
    visionLoading = false;
  }
}

async function ensureVisionEncoder(reqId: number | null) {
  if (!visionPromise) {
    visionPromise = loadVisionEncoder(reqId).catch((err) => {
      visionPromise = null;
      throw err;
    });
  }
  return visionPromise;
}

async function loadTextEncoder(reqId: number | null): Promise<{
  tokenizer: PreTrainedTokenizer;
  model: PreTrainedModel;
  backend: string;
}> {
  textLoading = true;
  try {
    const gpuReady = await hasWebGpu();
    const progress_callback = makeProgressReporter(reqId, "Loading CLIP text");
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);

    if (gpuReady) {
      try {
        const model = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, {
          device: "webgpu",
          dtype: "q4f16",
          progress_callback,
        });
        activeBackend = "webgpu-q4f16";
        return { tokenizer, model, backend: activeBackend };
      } catch {
        // Fallback to uint8 WASM
      }
    }

    const model = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, {
      device: "wasm",
      dtype: "uint8",
      progress_callback,
    });
    activeBackend = "wasm-uint8";
    return { tokenizer, model, backend: activeBackend };
  } finally {
    textLoading = false;
  }
}

async function ensureTextEncoder(reqId: number | null) {
  if (!textPromise) {
    textPromise = loadTextEncoder(reqId).catch((err) => {
      textPromise = null;
      throw err;
    });
  }
  return textPromise;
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
  }
): RankedArtwork[] {
  const mergedHits: Array<{ index: number; clipScore: number; record: ArtworkRecord }> = [];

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
  }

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

async function encodeTextQuery(
  reqId: number,
  queryText: string,
  statusLabel?: string
): Promise<Float32Array> {
  const cacheKey = queryText.trim().toLowerCase().replace(/\s+/g, " ");
  const cached = vibeVectorCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  if (!textPromise) {
    postMsg({ id: reqId, type: "status", message: "Loading CLIP text" });
  }
  const textEnc = await ensureTextEncoder(reqId);

  if (statusLabel) {
    postMsg({ id: reqId, type: "status", message: statusLabel });
  }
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
        void ensureVisionEncoder(null).catch(() => undefined);
      }
      return;
    }

    if (req.type === "prewarm-text") {
      if (loadedManifest && !visionLoading && !textPromise) {
        void ensureTextEncoder(null).catch(() => undefined);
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

      if (!visionPromise) {
        postMsg({ id: req.id, type: "status", message: "Loading CLIP vision" });
      }
      const [vision, shards] = await Promise.all([
        ensureVisionEncoder(req.id),
        ensureShards(targetSlugs, req.id),
      ]);

      const scanTotal = shards.reduce((acc, s) => acc + s.desc.count, 0);
      postMsg({ id: req.id, type: "status", message: `Scanning ${scanTotal.toLocaleString()} works` });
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

      const department = req.department ?? "All";
      const era = req.era ?? "All";
      const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
        mode: "photo",
        department,
        era,
        palette: req.palette,
        aspectRatio: req.aspectRatio,
      });

      postMsg({ id: req.id, type: "results", mode: "photo", department, era, museum, results });
      return;
    }

    if (req.type === "search-vibe") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);

      const [textUnit, shards] = await Promise.all([
        encodeTextQuery(req.id, req.queryText),
        ensureShards(targetSlugs, req.id),
      ]);

      lastQueryUnit = textUnit;
      baseImageUnit = null;
      lastExcludeIndices = null;
      lastSteerText = "";
      lastSteerWeight = 0;

      const department = req.department ?? "All";
      const era = req.era ?? "All";
      const results = rankCandidatesAcrossShards(shards, lastQueryUnit, {
        mode: "vibe",
        department,
        era,
        queryText: req.queryText,
      });

      postMsg({ id: req.id, type: "results", mode: "vibe", department, era, museum, results });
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
      const loaded = await ensureShards(neededSlugs, req.id);
      const srcShard = loaded.find((s) => s.desc.slug === srcDesc.slug)!;
      const targetShards = loaded.filter((s) => targetSlugs.includes(s.desc.slug));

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

      const department = req.department ?? "All";
      const era = req.era ?? "All";
      const results = rankCandidatesAcrossShards(targetShards, lastQueryUnit, {
        mode: "walk",
        department,
        era,
        excludeIndices: lastExcludeIndices,
      });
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
      return;
    }

    if (req.type === "lookup-artwork") {
      const manifest = await ensureManifest();
      const museum = req.museum ?? "All";
      const srcSlug = museumSlugFromObjectId(req.objectId);
      const targetSlugs = resolveTargetSlugs(manifest, museum, req.enabledMuseums);
      const neededSlugs = Array.from(new Set([srcSlug, ...targetSlugs]));

      const loaded = await ensureShards(neededSlugs, req.id);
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

      const department = req.department ?? "All";
      const era = req.era ?? "All";
      const neighbors = rankCandidatesAcrossShards(targetShards, lastQueryUnit, {
        mode: "walk",
        department,
        era,
        excludeIndices: lastExcludeIndices,
      });
      const source = toRankedSource(srcShard, localIndex);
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
        const shards = await ensureShards(targetSlugs, req.id);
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

      const [textUnit, shards] = await Promise.all([
        encodeTextQuery(req.id, trimmed),
        ensureShards(targetSlugs, req.id),
      ]);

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

      const loaded = await ensureShards(neededSlugs, req.id);
      const loadedMap = new Map(loaded.map((s) => [s.desc.slug, s]));
      const targetShards = loaded.filter((s) => targetSlugs.includes(s.desc.slug));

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

      const department = req.department ?? "All";
      const era = req.era ?? "All";
      const results = rankCandidatesAcrossShards(targetShards, lastQueryUnit, {
        mode: "walk",
        department,
        era,
        excludeIndices: lastExcludeIndices,
      });
      postMsg({
        id: req.id,
        type: "results",
        mode: "walk",
        department,
        era,
        museum,
        results,
      });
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
      const loaded = neededSlugs.length > 0 ? await ensureShards(neededSlugs, req.id) : [];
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
      const shards = await ensureShards(targetSlugs, req.id);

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
