import type { ArtworkRecord } from "../types";

export interface SavedArtwork extends ArtworkRecord {
  savedAt: number;
}

const DB_NAME = "placard-gallery-db";
const DB_VERSION = 1;
const STORE_NAME = "saved";
const FALLBACK_KEY = "placard.saved.v1";

function sortNewestFirst(items: SavedArtwork[]): SavedArtwork[] {
  return items.slice().sort((a, b) => b.savedAt - a.savedAt);
}

function readLocalStorageFallback(): SavedArtwork[] {
  try {
    const raw = window.localStorage.getItem(FALLBACK_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return sortNewestFirst(
      parsed.filter(
        (item): item is SavedArtwork =>
          Boolean(item && typeof item === "object" && typeof (item as SavedArtwork).id === "string")
      )
    );
  } catch {
    return [];
  }
}

function writeLocalStorageFallback(items: SavedArtwork[]): void {
  try {
    window.localStorage.setItem(FALLBACK_KEY, JSON.stringify(sortNewestFirst(items)));
  } catch {
    // Ignore quota errors in restricted storage environments
  }
}

function openGalleryDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open gallery IndexedDB"));
  });
}

function runTransaction<T>(
  mode: IDBTransactionMode,
  action: (store: IDBObjectStore) => IDBRequest<T> | void
): Promise<T | undefined> {
  return openGalleryDb().then(
    (db) =>
      new Promise<T | undefined>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, mode);
        const store = tx.objectStore(STORE_NAME);
        let reqResult: T | undefined;
        let hasReq = false;

        try {
          const req = action(store);
          if (req) {
            hasReq = true;
            req.onsuccess = () => {
              reqResult = req.result;
            };
          }
        } catch (err) {
          db.close();
          reject(err);
          return;
        }

        tx.oncomplete = () => {
          db.close();
          resolve(hasReq ? reqResult : undefined);
        };
        tx.onerror = () => {
          db.close();
          reject(tx.error ?? new Error("IndexedDB transaction failed"));
        };
        tx.onabort = () => {
          db.close();
          reject(tx.error ?? new Error("IndexedDB transaction aborted"));
        };
      })
  );
}

export async function listSavedArtworks(): Promise<SavedArtwork[]> {
  try {
    const items = await runTransaction<SavedArtwork[]>("readonly", (store) => store.getAll());
    return sortNewestFirst(items ?? []);
  } catch {
    return readLocalStorageFallback();
  }
}

export async function saveArtwork(art: ArtworkRecord): Promise<SavedArtwork[]> {
  const entry: SavedArtwork = { ...art, savedAt: Date.now() };
  try {
    await runTransaction("readwrite", (store) => store.put(entry));
    return await listSavedArtworks();
  } catch {
    const current = readLocalStorageFallback().filter((item) => item.id !== art.id);
    const next = sortNewestFirst([entry, ...current]);
    writeLocalStorageFallback(next);
    return next;
  }
}

export async function saveArtworksBulk(arts: readonly ArtworkRecord[]): Promise<SavedArtwork[]> {
  const baseTime = Date.now();
  try {
    await openGalleryDb().then(
      (db) =>
        new Promise<void>((resolve, reject) => {
          const tx = db.transaction(STORE_NAME, "readwrite");
          const store = tx.objectStore(STORE_NAME);
          arts.forEach((art, idx) => {
            store.put({ ...art, savedAt: baseTime + arts.length - idx } satisfies SavedArtwork);
          });
          tx.oncomplete = () => {
            db.close();
            resolve();
          };
          tx.onerror = () => {
            db.close();
            reject(tx.error ?? new Error("Bulk save failed"));
          };
        })
    );
    return await listSavedArtworks();
  } catch {
    const map = new Map<string, SavedArtwork>();
    for (const existing of readLocalStorageFallback()) {
      map.set(existing.id, existing);
    }
    arts.forEach((art, idx) => {
      map.set(art.id, { ...art, savedAt: baseTime + arts.length - idx });
    });
    const next = sortNewestFirst(Array.from(map.values()));
    writeLocalStorageFallback(next);
    return next;
  }
}

export async function removeSavedArtwork(id: string): Promise<SavedArtwork[]> {
  try {
    await runTransaction("readwrite", (store) => store.delete(id));
    return await listSavedArtworks();
  } catch {
    const next = readLocalStorageFallback().filter((item) => item.id !== id);
    writeLocalStorageFallback(next);
    return next;
  }
}

export async function clearSavedArtworks(): Promise<void> {
  try {
    await runTransaction("readwrite", (store) => store.clear());
  } catch {
    writeLocalStorageFallback([]);
  }
}
