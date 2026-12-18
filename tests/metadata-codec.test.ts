import { describe, expect, it } from "vitest";
import {
  decodeFloat32Base64,
  decodeMetadataPayload,
  type CompactMetadataPayload,
  type CompactMetadataPayloadV3,
} from "../web/src/lib/metadata-codec";

describe("metadata-codec", () => {
  it("decodes v2 columnar payloads with packed palettes and default/custom URLs", () => {
    const payload: CompactMetadataPayload = {
      v: 2,
      imgPrefix: "https://images.metmuseum.org/CRDImages/",
      urlPrefix: "https://www.metmuseum.org/art/collection/search/",
      depts: ["Paintings", "Sculpture"],
      eras: ["19th-20th c.", "Antiquity"],
      rows: [
        [
          "436535",
          "Wheat Field with Cypresses",
          "Vincent van Gogh",
          "1889",
          "Oil on canvas",
          "Dutch",
          0,
          0,
          "ep/web-large/DT1567.jpg",
          1.26,
          "11151B334455778899AABBCCDDEEFF",
        ],
        [
          "999",
          "Marble Head",
          "Unknown Artisan",
          "1st c. CE",
          "Marble",
          "Roman",
          1,
          1,
          "https://cdn.example.com/custom.jpg",
          0.75,
          "010203102030405060708090A0B0C0",
          "https://www.metmuseum.org/custom/999",
        ],
      ],
    };

    const records = decodeMetadataPayload(payload);
    expect(records).toHaveLength(2);
    expect(records[0]).toEqual({
      id: "436535",
      museum: "met",
      museumName: "The Met",
      title: "Wheat Field with Cypresses",
      artist: "Vincent van Gogh",
      date: "1889",
      medium: "Oil on canvas",
      culture: "Dutch",
      department: "Paintings",
      era: "19th-20th c.",
      image: "https://images.metmuseum.org/CRDImages/ep/web-large/DT1567.jpg",
      url: "https://www.metmuseum.org/art/collection/search/436535",
      aspectRatio: 1.26,
      palette: ["#11151B", "#334455", "#778899", "#AABBCC", "#DDEEFF"],
    });
    expect(records[1].image).toBe("https://cdn.example.com/custom.jpg");
    expect(records[1].url).toBe("https://www.metmuseum.org/custom/999");
  });

  it("decodes v3 per-museum shards with imgSuffix, urlSuffix, and namespaced IDs", () => {
    const payloadV3: CompactMetadataPayloadV3 = {
      v: 3,
      museum: "aic",
      museumName: "Art Institute of Chicago",
      imgPrefix: "https://www.artic.edu/iiif/2/",
      imgSuffix: "/full/600,/0/default.jpg",
      urlPrefix: "https://www.artic.edu/artworks/",
      depts: ["Paintings"],
      eras: ["19th-20th c."],
      rows: [
        [
          "aic:28560",
          "The Bedroom",
          "Vincent van Gogh",
          "1889",
          "Oil on canvas",
          "Saint-Rémy-de-Provence",
          0,
          0,
          "6644829f-f292-c5c4-a73c-0356a6fdbf0d",
          1.28,
          "11151B334455778899AABBCCDDEEFF",
        ],
      ],
    };

    const records = decodeMetadataPayload(payloadV3);
    expect(records).toHaveLength(1);
    expect(records[0]).toEqual({
      id: "aic:28560",
      museum: "aic",
      museumName: "Art Institute of Chicago",
      title: "The Bedroom",
      artist: "Vincent van Gogh",
      date: "1889",
      medium: "Oil on canvas",
      culture: "Saint-Rémy-de-Provence",
      department: "Paintings",
      era: "19th-20th c.",
      image:
        "https://www.artic.edu/iiif/2/6644829f-f292-c5c4-a73c-0356a6fdbf0d/full/600,/0/default.jpg",
      url: "https://www.artic.edu/artworks/28560",
      aspectRatio: 1.28,
      palette: ["#11151B", "#334455", "#778899", "#AABBCC", "#DDEEFF"],
    });
  });

  it("passes through legacy ArtworkRecord arrays unchanged", () => {
    const legacy = [
      {
        id: "1",
        title: "Test",
        artist: "A",
        date: "1900",
        medium: "Oil",
        culture: "French",
        department: "Paintings",
        era: "19th-20th c.",
        image: "https://images.metmuseum.org/CRDImages/ep/a.jpg",
        url: "https://www.metmuseum.org/art/collection/search/1",
        aspectRatio: 1,
        palette: ["#111111", "#222222", "#333333", "#444444", "#555555"],
      },
    ];
    expect(decodeMetadataPayload(legacy)).toEqual([
      { ...legacy[0], museum: "met", museumName: "The Met" },
    ]);
  });

  it("decodes little-endian Float32 vectors from base64 and rejects invalid sizes", () => {
    const expected = new Float32Array(512);
    for (let i = 0; i < 512; i += 1) {
      expected[i] = (i - 256) * 0.01;
    }
    const bytes = new Uint8Array(expected.buffer);
    const b64 = Buffer.from(bytes).toString("base64");

    const decoded = decodeFloat32Base64(b64, 512);
    expect(decoded).toHaveLength(512);
    expect(decoded[0]).toBeCloseTo(expected[0], 5);
    expect(decoded[511]).toBeCloseTo(expected[511], 5);

    expect(() => decodeFloat32Base64(Buffer.from([1, 2, 3, 4]).toString("base64"), 512)).toThrow();
  });
});
