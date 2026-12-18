import { getDataVersion } from "./data-url";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed"; platform: string }>;
}

export interface PwaState {
  supported: boolean;
  offline: boolean;
  cachedDataReady: boolean;
  canInstall: boolean;
  installed: boolean;
}

export interface PwaCallbacks {
  onStateChange?: (state: PwaState) => void;
  onNetworkChange?: (offline: boolean) => void;
}

let deferredInstallPrompt: BeforeInstallPromptEvent | null = null;
let cachedDataReady = false;
let appInstalled = false;

function readDisplayStandalone(): boolean {
  try {
    const nav = navigator as Navigator & { standalone?: boolean };
    return (
      window.matchMedia?.("(display-mode: standalone)")?.matches === true ||
      nav.standalone === true
    );
  } catch {
    return false;
  }
}

async function checkCachedDataReady(): Promise<boolean> {
  try {
    if (typeof caches === "undefined") return false;
    const cacheName = `placard-data-${getDataVersion()}`;
    const cache = await caches.open(cacheName);
    const keys = await cache.keys();
    return (
      keys.some((req) => req.url.includes("manifest.json")) &&
      keys.some((req) => req.url.includes("samples.json"))
    );
  } catch {
    return false;
  }
}

export function getPwaState(): PwaState {
  const supported = typeof navigator !== "undefined" && "serviceWorker" in navigator;
  const offline = typeof navigator !== "undefined" ? !navigator.onLine : false;
  return {
    supported,
    offline,
    cachedDataReady,
    canInstall: Boolean(deferredInstallPrompt) && !appInstalled,
    installed: appInstalled || readDisplayStandalone(),
  };
}

export async function promptPwaInstall(): Promise<"accepted" | "dismissed" | "unavailable"> {
  if (!deferredInstallPrompt) return "unavailable";
  const promptEvent = deferredInstallPrompt;
  deferredInstallPrompt = null;
  await promptEvent.prompt();
  const choice = await promptEvent.userChoice;
  if (choice.outcome === "accepted") {
    appInstalled = true;
  }
  return choice.outcome;
}

export function initPwa(callbacks: PwaCallbacks = {}): void {
  const emitState = () => {
    callbacks.onStateChange?.(getPwaState());
  };

  appInstalled = readDisplayStandalone();

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    deferredInstallPrompt = event as BeforeInstallPromptEvent;
    emitState();
  });

  window.addEventListener("appinstalled", () => {
    deferredInstallPrompt = null;
    appInstalled = true;
    emitState();
  });

  window.addEventListener("online", () => {
    callbacks.onNetworkChange?.(false);
    emitState();
  });

  window.addEventListener("offline", () => {
    callbacks.onNetworkChange?.(true);
    emitState();
  });

  if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
    void navigator.serviceWorker
      .register("/sw.js")
      .then(async (reg) => {
        const refreshCacheFlag = async () => {
          cachedDataReady = await checkCachedDataReady();
          emitState();
        };
        if (reg.active) {
          await refreshCacheFlag();
        }
        reg.addEventListener("updatefound", () => {
          const worker = reg.installing;
          if (!worker) return;
          worker.addEventListener("statechange", () => {
            if (worker.state === "activated") {
              void refreshCacheFlag();
            }
          });
        });
        await navigator.serviceWorker.ready;
        await refreshCacheFlag();
      })
      .catch(() => {
        emitState();
      });
  }

  emitState();
}
