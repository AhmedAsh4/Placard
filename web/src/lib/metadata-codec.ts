import {
  VECTOR_DIMENSIONS,
  type ArtworkRecord,
  type CuratorDepartment,
  type MuseumSlug,
} from "../types";

export type CompactMetadataRow = [
  id: string,
  title: string,
  artist: string,
  date: string,
  medium: string,
  culture: string,
  deptIdx: number,
  eraIdx: number,
  imgRel: string,
  aspectRatio: number,
  paletteHex30: string,
  customUrl?: string,
];

export interface CompactMetadataPayload {
  v: 2;
  imgPrefix: string;
  urlPrefix: string;
  depts: string[];
  eras: string[];
  rows: CompactMetadataRow[];
}

export interface CompactMetadataPayloadV3 {
  v: 3;
  museum: MuseumSlug;
  museumName: string;
  imgPrefix: string;
  imgSuffix?: string;
  urlPrefix: string;
  urlSuffix?: string;
  depts: string[];
  eras: string[];
  rows: CompactMetadataRow[];
}

function unpackPaletteHex30(hex30: string): string[] {
  if (!hex30 || hex30.length < 30) {
    return ["#1C1B19", "#6E6A63", "#9E4735", "#C9B9A2", "#ECE6DA"];
  }
  const palette: string[] = [];
  for (let i = 0; i < 5; i += 1) {
    palette.push(`#${hex30.slice(i * 6, (i + 1) * 6)}`);
  }
  return palette;
}

function stripIdPrefix(id: string): string {
  const colonIdx = id.indexOf(":");
  return colonIdx === -1 ? id : id.slice(colonIdx + 1);
}

/**
 * Decodes v3 per-museum shard payloads, v2 columnar metadata payloads, or legacy ArtworkRecord[] arrays
 * into uniform ArtworkRecord objects aligned 1:1 with embeddings.
 */
export function decodeMetadataPayload(raw: unknown): ArtworkRecord[] {
  if (Array.isArray(raw)) {
    return (raw as ArtworkRecord[]).map((item) => ({
      ...item,
      museum: item.museum ?? "met",
      museumName: item.museumName ?? "The Met",
    }));
  }
  if (!raw || typeof raw !== "object") {
    throw new Error("Unsupported metadata.json format");
  }

  const version = (raw as { v?: unknown }).v;
  if (version !== 2 && version !== 3) {
    throw new Error("Unsupported metadata.json format");
  }

  if (version === 3) {
    const payload = raw as CompactMetadataPayloadV3;
    const imgPrefix = payload.imgPrefix || "";
    const imgSuffix = payload.imgSuffix || "";
    const urlPrefix = payload.urlPrefix || "";
    const urlSuffix = payload.urlSuffix || "";

    return payload.rows.map((row) => {
      const id = String(row[0]);
      const rawId = stripIdPrefix(id);
      const imgRel = String(row[8] ?? "");
      const image =
        imgRel.startsWith("http://") || imgRel.startsWith("https://")
          ? imgRel
          : `${imgPrefix}${imgRel}${imgSuffix}`;
      const url =
        row.length > 11 && row[11]
          ? String(row[11])
          : `${urlPrefix}${rawId}${urlSuffix}`;

      return {
        id,
        museum: payload.museum,
        museumName: payload.museumName,
        title: String(row[1] ?? ""),
        artist: String(row[2] ?? ""),
        date: String(row[3] ?? ""),
        medium: String(row[4] ?? ""),
        culture: String(row[5] ?? ""),
        department: (payload.depts[row[6]] ?? "Paintings") as CuratorDepartment,
        era: payload.eras[row[7]] ?? "Undated",
        image,
        url,
        aspectRatio: Number(row[9]) || 1.0,
        palette: unpackPaletteHex30(String(row[10] ?? "")),
      };
    });
  }

  const payload = raw as CompactMetadataPayload;
  const imgPrefix = payload.imgPrefix || "https://images.metmuseum.org/CRDImages/";
  const urlPrefix = payload.urlPrefix || "https://www.metmuseum.org/art/collection/search/";

  return payload.rows.map((row) => {
    const id = String(row[0]);
    const imgRel = String(row[8] ?? "");
    const image =
      imgRel.startsWith("http://") || imgRel.startsWith("https://")
        ? imgRel
        : `${imgPrefix}${imgRel}`;
    const url = row.length > 11 && row[11] ? String(row[11]) : `${urlPrefix}${id}`;
    return {
      id,
      museum: "met",
      museumName: "The Met",
      title: String(row[1] ?? ""),
      artist: String(row[2] ?? ""),
      date: String(row[3] ?? ""),
      medium: String(row[4] ?? ""),
      culture: String(row[5] ?? ""),
      department: (payload.depts[row[6]] ?? "Paintings") as CuratorDepartment,
      era: payload.eras[row[7]] ?? "Undated",
      image,
      url,
      aspectRatio: Number(row[9]) || 1.0,
      palette: unpackPaletteHex30(String(row[10] ?? "")),
    };
  });
}

/**
 * Decodes a base64-encoded little-endian Float32 vector back into Float32Array.
 */
export function decodeFloat32Base64(b64: string, dims = VECTOR_DIMENSIONS): Float32Array {
  const binary = atob(b64);
  const expectedBytes = dims * 4;
  if (binary.length !== expectedBytes) {
    throw new Error(
      `Invalid vector byte length: expected ${expectedBytes}, got ${binary.length}`
    );
  }
  const bytes = new Uint8Array(expectedBytes);
  for (let i = 0; i < expectedBytes; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const view = new DataView(bytes.buffer);
  const vec = new Float32Array(dims);
  for (let i = 0; i < dims; i += 1) {
    vec[i] = view.getFloat32(i * 4, true);
  }
  return vec;
}
