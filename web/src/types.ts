export const VECTOR_DIMENSIONS = 512;

export const MUSEUM_SLUGS = ["met", "aic", "cma", "nga"] as const;
export type MuseumSlug = (typeof MUSEUM_SLUGS)[number];
export type MuseumFilter = "All" | MuseumSlug;

export const CURATOR_DEPARTMENTS = [
  "Paintings",
  "Sculpture",
  "Photography",
  "Ancient",
  "Armor & Objects",
] as const;

export type CuratorDepartment = (typeof CURATOR_DEPARTMENTS)[number];
export type DepartmentFilter = "All" | CuratorDepartment;

export const CURATOR_ERAS = [
  "Antiquity",
  "Medieval & Renaissance",
  "17th-18th c.",
  "19th-20th c.",
] as const;

export type CuratorEra = (typeof CURATOR_ERAS)[number];
export type EraFilter = "All" | CuratorEra;

export interface ArtworkRecord {
  id: string;
  museum?: MuseumSlug;
  museumName?: string;
  title: string;
  artist: string;
  date: string;
  medium: string;
  culture: string;
  department: CuratorDepartment;
  era: string;
  image: string;
  url: string;
  aspectRatio: number;
  palette: string[];
}

export interface MuseumShardDescriptor {
  slug: MuseumSlug;
  name: string;
  shortName: string;
  linkLabel: string;
  count: number;
  offset: number;
  embeddingsFile: string;
  metadataFile: string;
  embeddingsBytes: number;
  metadataBytes: number;
}

export interface DataManifest {
  v: 1;
  model: string;
  dimensions: number;
  quantFormat: "int4-row";
  totalCount: number;
  mean: number[];
  museums: MuseumShardDescriptor[];
}

export interface RankedArtwork extends ArtworkRecord {
  index: number;
  clipScore: number;
  score: number;
  matchPercent: number;
}

export interface MeanVectorPayload {
  model: string;
  dimensions: number;
  count: number;
  quantScale: number;
  isPlaceholder?: boolean;
  mean: number[];
}

export interface SamplePolaroid {
  id: string;
  label: string;
  image: string;
  vibePrompt: string;
  palette: string[];
  aspectRatio: number;
  queryVectorB64?: string;
  matches: RankedArtwork[];
}

export interface SamplesBundle {
  samples: SamplePolaroid[];
  vibePresets: Record<string, RankedArtwork[]>;
  vibePresetVectors?: Record<string, string>;
}

export type WorkerRequest =
  | { id: number; type: "init" }
  | { id: number; type: "prewarm-vision" }
  | { id: number; type: "prewarm-text" }
  | { id: number; type: "set-query-vector"; vectorB64: string }
  | { id: number; type: "set-enabled-museums"; museums: MuseumSlug[] }
  | {
      id: number;
      type: "search-photo";
      pixelValues: Float32Array;
      palette: string[];
      aspectRatio: number;
      department?: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
    }
  | {
      id: number;
      type: "search-vibe";
      queryText: string;
      department?: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
    }
  | {
      id: number;
      type: "walk-gallery";
      artworkIndex: number;
      department?: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
    }
  | {
      id: number;
      type: "lookup-artwork";
      objectId: string;
      department?: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
    }
  | {
      id: number;
      type: "filter-department";
      department: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
      queryMode: "photo" | "vibe" | "walk";
      queryText?: string;
      palette?: string[];
      aspectRatio?: number;
      artworkIndex?: number;
    }
  | {
      id: number;
      type: "steer-query";
      steerText: string;
      steerWeight: number;
      queryMode: "photo" | "walk";
      department?: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
      palette?: string[];
      aspectRatio?: number;
    }
  | {
      id: number;
      type: "walk-collection";
      objectIds: string[];
      department?: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      enabledMuseums?: MuseumSlug[];
    }
  | {
      id: number;
      type: "lookup-batch";
      objectIds: string[];
    };

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
export type WorkerRequestPayload = DistributiveOmit<WorkerRequest, "id">;

export type WorkerResponse =
  | {
      id: number;
      type: "ready";
      count: number;
      backend: string;
      museums?: MuseumShardDescriptor[];
    }
  | { id: number; type: "ack" }
  | { id: number; type: "status"; message: string }
  | { id: number; type: "progress"; percent: number; label: string; detail?: string }
  | {
      id: number;
      type: "results";
      mode: "photo" | "vibe" | "walk";
      department: DepartmentFilter;
      era?: EraFilter;
      museum?: MuseumFilter;
      results: RankedArtwork[];
      source?: RankedArtwork;
    }
  | {
      id: number;
      type: "batch";
      artworks: RankedArtwork[];
      missingIds: string[];
    }
  | { id: number; type: "error"; message: string };
