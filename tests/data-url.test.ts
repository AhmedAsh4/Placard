import { describe, expect, it } from "vitest";
import {
  buildArtworkImageSrc,
  buildExportImageSrc,
  getDataVersion,
  isArtInstituteImageUrl,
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
  it("loads Art Institute artwork directly over HTTPS and via proxy on HTTP dev", () => {
    const imageUrl =
      "https://www.artic.edu/iiif/2/example/full/600,/0/default.jpg?foo=bar";
    expect(isArtInstituteImageUrl(imageUrl)).toBe(true);
    expect(buildArtworkImageSrc(imageUrl)).toBe(imageUrl);
    expect(buildArtworkImageSrc(imageUrl, "https:")).toBe(imageUrl);
    expect(buildArtworkImageSrc(imageUrl, "http:")).toBe(
      `/api/img?url=${encodeURIComponent(imageUrl)}`
    );
  });

  it("keeps other museum, local, and invalid image URLs unchanged", () => {
    expect(buildArtworkImageSrc("https://images.metmuseum.org/work.jpg")).toBe(
      "https://images.metmuseum.org/work.jpg"
    );
    expect(buildArtworkImageSrc("/samples/tabby-cat.jpg")).toBe("/samples/tabby-cat.jpg");
    expect(buildArtworkImageSrc("not a URL")).toBe("not a URL");
  });

  it("does not treat lookalike or non-HTTPS hosts as Art Institute URLs", () => {
    expect(isArtInstituteImageUrl("https://www.artic.edu.example.com/image.jpg")).toBe(false);
    expect(isArtInstituteImageUrl("http://www.artic.edu/image.jpg")).toBe(false);
    expect(buildArtworkImageSrc("https://www.artic.edu.example.com/image.jpg", "http:")).toBe(
      "https://www.artic.edu.example.com/image.jpg"
    );
    expect(buildArtworkImageSrc("http://www.artic.edu/image.jpg", "http:")).toBe(
      "http://www.artic.edu/image.jpg"
    );
  });
});

describe("buildExportImageSrc", () => {
  it("uses direct HTTPS for Art Institute exports on HTTPS and proxy on HTTP dev", () => {
    const aicUrl = "https://www.artic.edu/iiif/2/example/full/600,/0/default.jpg";
    expect(buildExportImageSrc(aicUrl, "https:")).toBe(aicUrl);
    expect(buildExportImageSrc(aicUrl, "http:")).toBe(
      `/api/img?url=${encodeURIComponent(aicUrl)}`
    );
  });

  it("routes Met, CMA, and NGA museum URLs through /api/img on both HTTPS and HTTP", () => {
    for (const url of [
      "https://images.metmuseum.org/CRDImages/ep/web-large/DT1567.jpg",
      "https://openaccess-cdn.clevelandart.org/1915.534/1915.534_web.jpg",
      "https://api.nga.gov/iiif/00007f61/full/!600,600/0/default.jpg",
    ]) {
      const proxied = `/api/img?url=${encodeURIComponent(url)}`;
      expect(buildExportImageSrc(url, "https:")).toBe(proxied);
      expect(buildExportImageSrc(url, "http:")).toBe(proxied);
    }
  });

  it("leaves local, data, and blob URLs unchanged", () => {
    expect(buildExportImageSrc("/samples/tabby-cat.jpg", "https:")).toBe("/samples/tabby-cat.jpg");
    expect(buildExportImageSrc("data:image/png;base64,AA", "https:")).toBe("data:image/png;base64,AA");
    expect(buildExportImageSrc("blob:https://example.com/123", "https:")).toBe(
      "blob:https://example.com/123"
    );
  });
});
