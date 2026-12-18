import { describe, expect, it } from "vitest";
import { getDataVersion, versionedAssetUrl } from "../web/src/lib/data-url";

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
