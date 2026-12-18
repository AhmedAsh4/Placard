import { createHash } from "node:crypto";
import {
  closeSync,
  existsSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";

/**
 * Computes a deterministic short build-time hash over static dataset and sample assets
 * so cached JSON/binary/image files stay in lockstep with each Vite bundle.
 */
function computeDataVersion(): string {
  const publicDir = fileURLToPath(new URL("./web/public", import.meta.url));
  const hash = createHash("sha256");
  let hashedFiles = 0;

  const dataDir = join(publicDir, "data");
  if (existsSync(dataDir)) {
    const dataEntries = readdirSync(dataDir).sort();
    for (const name of dataEntries) {
      const abs = join(dataDir, name);
      const stat = statSync(abs);
      if (!stat.isFile()) continue;
      if (name === "manifest.json" || name === "samples.json") {
        hash.update(`data/${name}:`);
        hash.update(readFileSync(abs));
      } else {
        const buf = Buffer.alloc(4096);
        const fd = openSync(abs, "r");
        let bytesRead = 0;
        try {
          bytesRead = readSync(fd, buf, 0, buf.length, 0);
        } finally {
          closeSync(fd);
        }
        hash.update(`data/${name}:${stat.size}:${stat.mtimeMs}:`);
        hash.update(buf.subarray(0, bytesRead));
      }
      hashedFiles += 1;
    }
  }

  const samplesDir = join(publicDir, "samples");
  if (existsSync(samplesDir)) {
    const entries = readdirSync(samplesDir).sort();
    for (const name of entries) {
      const abs = join(samplesDir, name);
      const stat = statSync(abs);
      if (stat.isFile()) {
        hash.update(`samples/${name}:${stat.size}:${stat.mtimeMs};`);
        hashedFiles += 1;
      }
    }
  }

  return hashedFiles > 0 ? hash.digest("hex").slice(0, 12) : "dev";
}

function externalizeOrtWasmPlugin(): Plugin {
  const ORT_WASM_URL_RE =
    /new URL\(["']ort-wasm-simd-threaded\.asyncify\.wasm["'],\s*import\.meta\.url\)/g;
  const CDN_FALLBACK =
    'new URL("https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm")';

  return {
    name: "externalize-ort-wasm",
    enforce: "pre",
    transform(code, id) {
      if (!id.includes("onnxruntime-web") && !code.includes("ort-wasm-simd-threaded.asyncify.wasm")) {
        return null;
      }
      if (!ORT_WASM_URL_RE.test(code)) {
        return null;
      }
      ORT_WASM_URL_RE.lastIndex = 0;
      return {
        code: code.replace(ORT_WASM_URL_RE, CDN_FALLBACK),
        map: null,
      };
    },
  };
}

const DATA_VERSION = computeDataVersion();

function serviceWorkerVersionPlugin(version: string): Plugin {
  const swPublicPath = fileURLToPath(new URL("./web/public/sw.js", import.meta.url));
  const distSwPath = fileURLToPath(new URL("./dist/sw.js", import.meta.url));

  return {
    name: "service-worker-version",
    configureServer(server) {
      server.middlewares.use("/sw.js", (_req, res, next) => {
        if (!existsSync(swPublicPath)) {
          next();
          return;
        }
        const raw = readFileSync(swPublicPath, "utf-8").replaceAll(
          "__PLACARD_DATA_VERSION__",
          version
        );
        res.setHeader("Content-Type", "application/javascript; charset=utf-8");
        res.setHeader("Cache-Control", "no-cache");
        res.end(raw);
      });
    },
    closeBundle() {
      if (!existsSync(distSwPath)) return;
      const raw = readFileSync(distSwPath, "utf-8");
      const stamped = raw.replaceAll("__PLACARD_DATA_VERSION__", version);
      if (stamped !== raw) {
        writeFileSync(distSwPath, stamped, "utf-8");
      }
    },
  };
}

export default defineConfig({
  root: "web",
  publicDir: "public",
  define: {
    __PLACARD_DATA_VERSION__: JSON.stringify(DATA_VERSION),
  },
  plugins: [externalizeOrtWasmPlugin(), serviceWorkerVersionPlugin(DATA_VERSION)],
  build: {
    outDir: "../dist",
    emptyOutDir: true,
    target: "es2022",
  },
  worker: {
    format: "es",
    plugins: () => [externalizeOrtWasmPlugin()],
  },
  server: {
    port: 5173,
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "credentialless",
    },
    proxy: {
      "/api": "http://127.0.0.1:8788",
    },
  },
});
