export interface ProgressLike {
  status: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
  files?: Record<string, { loaded: number; total: number }>;
}

export interface ModelProgressSnapshot {
  fraction: number;
  loadedBytes: number;
  totalBytes: number;
  hasWeightBytes: boolean;
  done: boolean;
}

interface TrackedFileState {
  loaded: number;
  total: number;
  progressRatio: number;
  isWeight: boolean;
  done: boolean;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 KB";
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function isOnnxWeightFile(fileName: string): boolean {
  return fileName.toLowerCase().endsWith(".onnx");
}

/**
 * Aggregates multi-file Transformers.js progress events into a smooth [0, 1] fraction
 * and accurate byte totals without letting tiny config/tokenizer JSONs spike to 100%.
 */
export class ModelDownloadTracker {
  private readonly files = new Map<string, TrackedFileState>();
  private readonly listeners = new Set<() => void>();
  private completed = false;

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  private upsertFile(
    file: string,
    patch: { loaded?: number; total?: number; progress?: number; done?: boolean }
  ): void {
    const prev = this.files.get(file) ?? {
      loaded: 0,
      total: 0,
      progressRatio: 0,
      isWeight: isOnnxWeightFile(file),
      done: false,
    };

    const nextTotal =
      typeof patch.total === "number" && Number.isFinite(patch.total) && patch.total > 0
        ? Math.max(prev.total, patch.total)
        : prev.total;

    let nextLoaded =
      typeof patch.loaded === "number" && Number.isFinite(patch.loaded) && patch.loaded >= 0
        ? Math.max(prev.loaded, patch.loaded)
        : prev.loaded;

    if (patch.done && nextTotal > 0) {
      nextLoaded = Math.max(nextLoaded, nextTotal);
    }

    let nextRatio = prev.progressRatio;
    if (nextTotal > 0) {
      nextRatio = Math.max(nextRatio, clamp01(nextLoaded / nextTotal));
    } else if (typeof patch.progress === "number" && Number.isFinite(patch.progress)) {
      nextRatio = Math.max(nextRatio, clamp01(patch.progress / 100));
    }
    if (patch.done) {
      nextRatio = 1;
    }

    this.files.set(file, {
      loaded: nextLoaded,
      total: nextTotal,
      progressRatio: nextRatio,
      isWeight: prev.isWeight || isOnnxWeightFile(file),
      done: prev.done || Boolean(patch.done),
    });
  }

  handleProgress(info: ProgressLike): void {
    if (info.status === "ready") {
      this.completed = true;
      this.notify();
      return;
    }

    if (info.status === "progress_total" && info.files) {
      for (const [file, stats] of Object.entries(info.files)) {
        this.upsertFile(file, {
          loaded: stats.loaded,
          total: stats.total,
          done: stats.total > 0 && stats.loaded >= stats.total,
        });
      }
      this.notify();
      return;
    }

    const file = info.file;
    if (!file) return;

    if (info.status === "initiate" || info.status === "download") {
      this.upsertFile(file, {});
      this.notify();
      return;
    }

    if (info.status === "progress") {
      this.upsertFile(file, {
        loaded: info.loaded,
        total: info.total,
        progress: info.progress,
      });
      this.notify();
      return;
    }

    if (info.status === "done") {
      this.upsertFile(file, { done: true });
      this.notify();
    }
  }

  markComplete(): void {
    this.completed = true;
    this.notify();
  }

  reset(): void {
    this.files.clear();
    this.completed = false;
    this.notify();
  }

  getSnapshot(): ModelProgressSnapshot {
    const entries = Array.from(this.files.values());
    const weightFiles = entries.filter((f) => f.isWeight);
    const weightFilesWithTotal = weightFiles.filter((f) => f.total > 0);

    let loadedBytes = 0;
    let totalBytes = 0;
    const hasWeightBytes = weightFilesWithTotal.length > 0;

    if (hasWeightBytes) {
      for (const f of weightFilesWithTotal) {
        loadedBytes += Math.min(f.loaded, f.total);
        totalBytes += f.total;
      }
    }

    if (this.completed) {
      return {
        fraction: 1,
        loadedBytes: hasWeightBytes ? totalBytes : loadedBytes,
        totalBytes,
        hasWeightBytes,
        done: true,
      };
    }

    if (hasWeightBytes && totalBytes > 0) {
      const ratio = clamp01(loadedBytes / totalBytes);
      return {
        fraction: 0.05 + ratio * 0.93,
        loadedBytes,
        totalBytes,
        hasWeightBytes: true,
        done: false,
      };
    }

    if (weightFiles.length > 0) {
      const avgRatio =
        weightFiles.reduce((acc, f) => acc + (f.done ? 1 : f.progressRatio), 0) /
        weightFiles.length;
      return {
        fraction: 0.05 + clamp01(avgRatio) * 0.93,
        loadedBytes: 0,
        totalBytes: 0,
        hasWeightBytes: false,
        done: false,
      };
    }

    const nonWeightFiles = entries.filter((f) => !f.isWeight);
    if (nonWeightFiles.length > 0) {
      const avgRatio =
        nonWeightFiles.reduce(
          (acc, f) => acc + (f.done ? 1 : f.total > 0 ? clamp01(f.loaded / f.total) : f.progressRatio),
          0
        ) / nonWeightFiles.length;
      return {
        fraction: clamp01(avgRatio) * 0.05,
        loadedBytes: 0,
        totalBytes: 0,
        hasWeightBytes: false,
        done: false,
      };
    }

    return {
      fraction: 0,
      loadedBytes: 0,
      totalBytes: 0,
      hasWeightBytes: false,
      done: false,
    };
  }
}

export interface SearchPercentInput {
  basePercent: number;
  phase: "loading" | "encoding" | "scanning" | "reranking" | "done";
  modelNeeded: boolean;
  modelFraction: number;
  shardsNeeded: boolean;
  shardsFraction: number;
  scanFraction: number;
}

export function computeSearchPercent(input: SearchPercentInput): number {
  if (input.phase === "done") {
    return 100;
  }

  const base = Math.max(0, Math.min(99, input.basePercent));
  const modelFrac = clamp01(input.modelFraction);
  const shardFrac = clamp01(input.shardsFraction);
  const scanFrac = clamp01(input.scanFraction);

  let raw = base;

  if (input.modelNeeded && input.shardsNeeded) {
    if (input.phase === "loading") {
      raw = base + (82 - base) * (0.75 * modelFrac + 0.25 * shardFrac);
    } else if (input.phase === "encoding") {
      raw = 82;
    } else if (input.phase === "scanning") {
      raw = 90 + 8 * scanFrac;
    } else if (input.phase === "reranking") {
      raw = 99;
    }
  } else if (input.modelNeeded) {
    if (input.phase === "loading") {
      raw = base + (78 - base) * modelFrac;
    } else if (input.phase === "encoding") {
      raw = 78;
    } else if (input.phase === "scanning") {
      raw = 88 + 10 * scanFrac;
    } else if (input.phase === "reranking") {
      raw = 99;
    }
  } else if (input.shardsNeeded) {
    if (input.phase === "loading") {
      raw = base + (72 - base) * shardFrac;
    } else if (input.phase === "encoding") {
      raw = 72;
    } else if (input.phase === "scanning") {
      raw = 82 + 16 * scanFrac;
    } else if (input.phase === "reranking") {
      raw = 99;
    }
  } else {
    if (input.phase === "loading") {
      raw = base;
    } else if (input.phase === "encoding") {
      raw = Math.max(base, 28);
    } else if (input.phase === "scanning") {
      raw = 58 + 39 * scanFrac;
    } else if (input.phase === "reranking") {
      raw = 99;
    }
  }

  return Math.max(0, Math.min(100, Math.round(raw)));
}
