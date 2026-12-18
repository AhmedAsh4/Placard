/// <reference types="node" />
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = resolve(fileURLToPath(new URL("..", import.meta.url).href));

function readRepoFile(relPath: string): string {
  return readFileSync(resolve(ROOT, relPath), "utf-8");
}

describe("OG preview image, Privacy page, and custom 404", () => {
  it("provides a valid 1200x630 PNG at web/public/og-image.png", () => {
    const ogPath = resolve(ROOT, "web/public/og-image.png");
    expect(existsSync(ogPath)).toBe(true);

    const bytes = readFileSync(ogPath);
    // PNG magic header: 89 50 4E 47 0D 0A 1A 0A
    expect(Array.from(bytes.subarray(0, 8))).toEqual([
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    ]);
    // IHDR chunk starts at byte 8 (4-byte length, 4-byte "IHDR", 4-byte width, 4-byte height)
    expect(bytes.subarray(12, 16).toString("ascii")).toBe("IHDR");
    const width = bytes.readUInt32BE(16);
    const height = bytes.readUInt32BE(20);
    expect(width).toBe(1200);
    expect(height).toBe(630);
  });

  it("configures summary_large_image Open Graph tags, top-bar Privacy link, and Privacy modal tab in index.html", () => {
    const html = readRepoFile("web/index.html");
    expect(html).toContain(
      '<meta property="og:image" content="https://placard.ahmedashraaff.dev/og-image.png" />'
    );
    expect(html).toContain('<meta property="og:image:width" content="1200" />');
    expect(html).toContain('<meta property="og:image:height" content="630" />');
    expect(html).toContain('<meta name="twitter:card" content="summary_large_image" />');
    expect(html).toContain(
      '<meta name="twitter:image" content="https://placard.ahmedashraaff.dev/og-image.png" />'
    );
    expect(html).toContain('href="/privacy"');
    expect(html).toContain('id="aboutTabBtn"');
    expect(html).toContain('id="privacyTabBtn"');
    expect(html).toContain('id="privacyTabPanel"');
  });

  it("provides a dedicated privacy page with canonical metadata, OG image, and home links", () => {
    const html = readRepoFile("web/privacy.html");
    expect(html).toContain('<link rel="canonical" href="https://placard.ahmedashraaff.dev/privacy" />');
    expect(html).toContain(
      '<meta property="og:image" content="https://placard.ahmedashraaff.dev/og-image.png" />'
    );
    expect(html).toContain('<meta name="twitter:card" content="summary_large_image" />');
    expect(html).toContain('href="/"');
    expect(html).toContain('href="/src/styles/tokens.css"');
    expect(html).toContain('href="/src/styles/subpage.css"');
  });

  it("provides a custom 404 page with noindex, root-relative asset paths, and navigation links", () => {
    const html = readRepoFile("web/404.html");
    expect(html).toContain('<meta name="robots" content="noindex" />');
    expect(html).toContain('href="/"');
    expect(html).toContain('href="/privacy"');
    expect(html).toContain('href="/src/styles/tokens.css"');
    expect(html).toContain('href="/src/styles/subpage.css"');

    const attrValues = Array.from(html.matchAll(/\b(?:href|src)="([^"]+)"/g), (m) => m[1]);
    expect(attrValues.length).toBeGreaterThan(0);
    for (const val of attrValues) {
      expect(val.startsWith("./")).toBe(false);
      expect(val.startsWith("../")).toBe(false);
      if (!val.startsWith("http://") && !val.startsWith("https://")) {
        expect(val.startsWith("/")).toBe(true);
      }
    }
  });

  it("enables Cloudflare 404-page handling and safe /privacy caching in sw.js", () => {
    const wrangler = readRepoFile("wrangler.toml");
    expect(wrangler).toContain('not_found_handling = "404-page"');

    const sw = readRepoFile("web/public/sw.js");
    expect(sw).toContain('"/privacy"');
    expect(sw).toContain("navigationCacheKey");
    expect(sw).toMatch(/cache\.put\(cacheKey,\s*res\.clone\(\)\)/);
  });
});
