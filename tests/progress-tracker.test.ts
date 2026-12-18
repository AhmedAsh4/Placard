import { describe, expect, it, vi } from "vitest";
import {
  computeSearchPercent,
  formatBytes,
  ModelDownloadTracker,
} from "../web/src/lib/progress-tracker";

describe("formatBytes", () => {
  it("formats zero, KB, and MB cleanly", () => {
    expect(formatBytes(0)).toBe("0 KB");
    expect(formatBytes(512)).toBe("1 KB");
    expect(formatBytes(250 * 1024)).toBe("250 KB");
    expect(formatBytes(1024 * 1024)).toBe("1.0 MB");
    expect(formatBytes(56.34 * 1024 * 1024)).toBe("56.3 MB");
  });
});

describe("ModelDownloadTracker", () => {
  it("keeps non-weight JSON files under 5% and never spikes to 100%", () => {
    const tracker = new ModelDownloadTracker();
    tracker.handleProgress({ status: "initiate", file: "config.json" });
    tracker.handleProgress({
      status: "progress",
      file: "config.json",
      loaded: 2048,
      total: 2048,
      progress: 100,
    });
    tracker.handleProgress({ status: "done", file: "config.json" });

    const snap = tracker.getSnapshot();
    expect(snap.hasWeightBytes).toBe(false);
    expect(snap.done).toBe(false);
    expect(snap.fraction).toBeLessThanOrEqual(0.05);
  });

  it("maps .onnx byte progress across 5%..98% and hits 100% only on markComplete", () => {
    const tracker = new ModelDownloadTracker();
    tracker.handleProgress({ status: "done", file: "config.json" });
    tracker.handleProgress({ status: "initiate", file: "onnx/vision_model_uint8.onnx" });

    const total = 88 * 1024 * 1024;
    tracker.handleProgress({
      status: "progress",
      file: "onnx/vision_model_uint8.onnx",
      loaded: 44 * 1024 * 1024,
      total,
      progress: 50,
    });

    const half = tracker.getSnapshot();
    expect(half.hasWeightBytes).toBe(true);
    expect(half.loadedBytes).toBe(44 * 1024 * 1024);
    expect(half.totalBytes).toBe(total);
    expect(half.fraction).toBeCloseTo(0.05 + 0.5 * 0.93, 4);

    tracker.handleProgress({
      status: "progress",
      file: "onnx/vision_model_uint8.onnx",
      loaded: total,
      total,
      progress: 100,
    });
    const downloaded = tracker.getSnapshot();
    expect(downloaded.fraction).toBeCloseTo(0.98, 4);
    expect(downloaded.done).toBe(false);

    tracker.markComplete();
    const done = tracker.getSnapshot();
    expect(done.fraction).toBe(1);
    expect(done.done).toBe(true);
  });

  it("lets late subscribers read current mid-download state and receive updates, and clears on reset", () => {
    const tracker = new ModelDownloadTracker();
    const total = 100_000_000;
    tracker.handleProgress({
      status: "progress",
      file: "model.onnx",
      loaded: 25_000_000,
      total,
      progress: 25,
    });

    // Late subscriber sees current snapshot immediately before subscribing
    expect(tracker.getSnapshot().loadedBytes).toBe(25_000_000);

    const listener = vi.fn();
    const unsub = tracker.subscribe(listener);

    tracker.handleProgress({
      status: "progress_total",
      files: {
        "model.onnx": { loaded: 60_000_000, total },
      },
    });
    expect(listener).toHaveBeenCalledTimes(1);
    expect(tracker.getSnapshot().loadedBytes).toBe(60_000_000);

    unsub();
    tracker.reset();
    expect(listener).toHaveBeenCalledTimes(1);
    expect(tracker.getSnapshot()).toEqual({
      fraction: 0,
      loadedBytes: 0,
      totalBytes: 0,
      hasWeightBytes: false,
      done: false,
    });
  });
});

describe("computeSearchPercent", () => {
  it("stays strictly monotonic across cold start (model + shards)", () => {
    const steps = [
      computeSearchPercent({
        basePercent: 10,
        phase: "loading",
        modelNeeded: true,
        modelFraction: 0,
        shardsNeeded: true,
        shardsFraction: 0,
        scanFraction: 0,
      }),
      computeSearchPercent({
        basePercent: 10,
        phase: "loading",
        modelNeeded: true,
        modelFraction: 0.5,
        shardsNeeded: true,
        shardsFraction: 0.5,
        scanFraction: 0,
      }),
      computeSearchPercent({
        basePercent: 10,
        phase: "loading",
        modelNeeded: true,
        modelFraction: 1,
        shardsNeeded: true,
        shardsFraction: 1,
        scanFraction: 0,
      }),
      computeSearchPercent({
        basePercent: 10,
        phase: "encoding",
        modelNeeded: true,
        modelFraction: 1,
        shardsNeeded: true,
        shardsFraction: 1,
        scanFraction: 0,
      }),
      computeSearchPercent({
        basePercent: 10,
        phase: "scanning",
        modelNeeded: true,
        modelFraction: 1,
        shardsNeeded: true,
        shardsFraction: 1,
        scanFraction: 0.5,
      }),
      computeSearchPercent({
        basePercent: 10,
        phase: "reranking",
        modelNeeded: true,
        modelFraction: 1,
        shardsNeeded: true,
        shardsFraction: 1,
        scanFraction: 1,
      }),
      computeSearchPercent({
        basePercent: 10,
        phase: "done",
        modelNeeded: true,
        modelFraction: 1,
        shardsNeeded: true,
        shardsFraction: 1,
        scanFraction: 1,
      }),
    ];

    expect(steps[0]).toBe(10);
    expect(steps[steps.length - 1]).toBe(100);
    for (let i = 1; i < steps.length; i += 1) {
      expect(steps[i]).toBeGreaterThanOrEqual(steps[i - 1]);
    }
  });

  it("scales smoothly for warm, model-only, and shards-only searches", () => {
    const warmStart = computeSearchPercent({
      basePercent: 10,
      phase: "encoding",
      modelNeeded: false,
      modelFraction: 1,
      shardsNeeded: false,
      shardsFraction: 1,
      scanFraction: 0,
    });
    const warmMidScan = computeSearchPercent({
      basePercent: 10,
      phase: "scanning",
      modelNeeded: false,
      modelFraction: 1,
      shardsNeeded: false,
      shardsFraction: 1,
      scanFraction: 0.5,
    });
    expect(warmStart).toBe(28);
    expect(warmMidScan).toBeGreaterThan(warmStart);
    expect(warmMidScan).toBeLessThan(99);

    const modelOnlyEndLoad = computeSearchPercent({
      basePercent: 10,
      phase: "loading",
      modelNeeded: true,
      modelFraction: 1,
      shardsNeeded: false,
      shardsFraction: 1,
      scanFraction: 0,
    });
    expect(modelOnlyEndLoad).toBe(78);

    const shardsOnlyEndLoad = computeSearchPercent({
      basePercent: 8,
      phase: "loading",
      modelNeeded: false,
      modelFraction: 1,
      shardsNeeded: true,
      shardsFraction: 1,
      scanFraction: 0,
    });
    expect(shardsOnlyEndLoad).toBe(72);
  });
});
