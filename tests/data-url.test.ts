import { describe, expect, it } from "vitest";
import {
  buildArtworkImageSrc,
  getDataVersion,
  versionedAssetUrl,
} from "../web/src/lib/data-url";

describe("versionedAssetUrl", () => {
  it("falls back cleanly outside Vite defines", () => {
    expect(getDataVersion()).toBe("dev");
  });

  it("appends ?v= to relative asset paths", () => {
    expect(versionedAssetUrl("/data/samples.json", "abc123")).toBe(
      "/data/samples.json?v=abc123"
    );
    expect(versionedAssetUrl("/samples/tabby-cat.jpg", "abc123")).toBe(
      "/samples/tabby-cat.jpg?v=abc123"
    );
  });

  it("appends &v= when the asset path already has a query string", () => {
    expect(versionedAssetUrl("/data/samples.json?foo=1", "abc123")).toBe(
      "/data/samples.json?foo=1&v=abc123"
    );
  });

  it("leaves data, blob, external URLs, and empty strings untouched", () => {
    expect(versionedAssetUrl("data:image/png;base64,AAAA", "abc123")).toBe(
      "data:image/png;base64,AAAA"
    );
    expect(versionedAssetUrl("blob:http://localhost:8788/123", "abc123")).toBe(
      "blob:http://localhost:8788/123"
    );
    expect(
      versionedAssetUrl("https://images.metmuseum.org/CRDImages/ep/original/DT1.jpg", "abc123")
    ).toBe("https://images.metmuseum.org/CRDImages/ep/original/DT1.jpg");
    expect(versionedAssetUrl("http://example.com/a.jpg", "abc123")).toBe(
      "http://example.com/a.jpg"
    );
    expect(versionedAssetUrl("", "abc123")).toBe("");
  });
});

describe("buildArtworkImageSrc", () => {
  it("uses the image proxy for Art Institute artwork", () => {
    const imageUrl =
      "https://www.artic.edu/iiif/2/example/full/600,/0/default.jpg?foo=bar";
    expect(buildArtworkImageSrc(imageUrl)).toBe(`/api/img?url=${encodeURIComponent(imageUrl)}`);
  });

  it("keeps other museum, local, and invalid image URLs unchanged", () => {
    expect(buildArtworkImageSrc("https://images.metmuseum.org/work.jpg")).toBe(
      "https://images.metmuseum.org/work.jpg"
    );
    expect(buildArtworkImageSrc("/samples/tabby-cat.jpg")).toBe("/samples/tabby-cat.jpg");
    expect(buildArtworkImageSrc("not a URL")).toBe("not a URL");
  });

  it("does not proxy lookalike or non-HTTPS hosts", () => {
    expect(buildArtworkImageSrc("https://www.artic.edu.example.com/image.jpg")).toBe(
      "https://www.artic.edu.example.com/image.jpg"
    );
    expect(buildArtworkImageSrc("http://www.artic.edu/image.jpg")).toBe(
      "http://www.artic.edu/image.jpg"
    );
  });
});
