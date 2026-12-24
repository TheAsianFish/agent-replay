/**
 * Serve dist/ the way GitHub Pages does where it matters for size: gzip for the text types
 * and for application/wasm (checked on github.io responses, 2026-12-24), nothing else.
 * Usage: node scripts/serve.mjs [port]
 */
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { dirname, extname, join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "dist");
const port = Number(process.argv[2] ?? 4173);
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
};
const compressed = new Map();

createServer(async (request, response) => {
  const path = decodeURIComponent(new URL(request.url ?? "/", "http://localhost").pathname);
  const file = normalize(join(root, path.endsWith("/") ? `${path}index.html` : path));
  if (!file.startsWith(root + sep)) {
    response.writeHead(403).end();
    return;
  }
  let body = await readFile(file).catch(() => null);
  if (body === null) {
    response.writeHead(404, { "content-type": "text/plain" }).end("not found");
    return;
  }
  const type = TYPES[extname(file)];
  const headers = { "content-type": type ?? "application/octet-stream" };
  if (type && /\bgzip\b/.test(request.headers["accept-encoding"] ?? "")) {
    if (!compressed.has(file)) compressed.set(file, gzipSync(body));
    body = compressed.get(file);
    headers["content-encoding"] = "gzip";
  }
  response.writeHead(200, { ...headers, "content-length": body.length }).end(body);
}).listen(port, "127.0.0.1", () => {
  console.log(`http://127.0.0.1:${port}/`);
});
