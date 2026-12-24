import { readFileSync } from "node:fs";
import { defineConfig } from "vite";

const manifest = JSON.parse(readFileSync(new URL("./public/pyodide/manifest.json", import.meta.url), "utf8")) as {
  version: string;
  gzip_bytes: number;
};

// Relative URLs, so the build works under https://<owner>.github.io/<repo>/ and at a local root.
export default defineConfig({
  base: "./",
  define: {
    __PYODIDE_VERSION__: JSON.stringify(manifest.version),
    __PYODIDE_BYTES__: String(manifest.gzip_bytes),
  },
  worker: { format: "es" },
  build: { target: "es2022", assetsInlineLimit: 0 },
});
