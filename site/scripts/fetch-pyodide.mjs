/**
 * Put Pyodide and the five wheels pydantic needs under public/pyodide, so the page loads them
 * from its own origin and never from a CDN. The runtime comes from the pinned npm package;
 * the wheels come from the same release's distribution and are checked against the sha256
 * in that package's lock file. Wheels are cached in node_modules/.cache.
 */
import { createHash } from "node:crypto";
import { copyFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const site = join(dirname(fileURLToPath(import.meta.url)), "..");
const runtime = join(site, "node_modules", "pyodide");
const out = join(site, "public", "pyodide");
const RUNTIME_FILES = ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip"];

const { version } = JSON.parse(await readFile(join(runtime, "package.json"), "utf8"));
const lock = JSON.parse(await readFile(join(runtime, "pyodide-lock.json"), "utf8"));
const cache = join(site, "node_modules", ".cache", `pyodide-${version}`);

const normalise = (name) => name.toLowerCase().replaceAll(/[-_.]+/g, "-");
const byName = new Map(Object.entries(lock.packages).map(([key, entry]) => [normalise(key), [key, entry]]));

/** pydantic and everything it depends on, as lock file entries. */
function closure(name, found = {}) {
  const hit = byName.get(normalise(name));
  if (!hit) throw new Error(`${name} is not in Pyodide ${version}`);
  const [key, entry] = hit;
  if (key in found) return found;
  found[key] = entry;
  for (const dependency of entry.depends) closure(dependency, found);
  return found;
}

async function wheel(entry) {
  const cached = join(cache, entry.file_name);
  const matches = (data) => createHash("sha256").update(data).digest("hex") === entry.sha256;
  const existing = await readFile(cached).catch(() => null);
  if (existing && matches(existing)) return existing;
  const url = `https://cdn.jsdelivr.net/pyodide/v${version}/full/${entry.file_name}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const data = Buffer.from(await response.arrayBuffer());
  if (!matches(data)) throw new Error(`${url} does not match the sha256 in pyodide-lock.json`);
  await writeFile(cached, data);
  return data;
}

await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });
await mkdir(cache, { recursive: true });

const packages = closure("pydantic");
let gzipBytes = 0;
const count = (data) => {
  gzipBytes += gzipSync(data).length;
};
for (const name of RUNTIME_FILES) {
  await copyFile(join(runtime, name), join(out, name));
  count(await readFile(join(out, name)));
}
for (const entry of Object.values(packages)) {
  const data = await wheel(entry);
  await writeFile(join(out, entry.file_name), data);
  count(data);
}
const trimmed = JSON.stringify({ ...lock, packages });
await writeFile(join(out, "pyodide-lock.json"), trimmed);
count(Buffer.from(trimmed));
await writeFile(join(out, "manifest.json"), JSON.stringify({ version, gzip_bytes: gzipBytes }));
console.log(`Pyodide ${version} and ${Object.keys(packages).length} wheels: ${(gzipBytes / 1e6).toFixed(2)} MB gzipped`);
