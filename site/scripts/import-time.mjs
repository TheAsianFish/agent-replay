/**
 * H20.1: how long `import agent_replay.diff` takes in Pyodide under Node, each run in a new process.
 *
 * node scripts/import-time.mjs PACKAGE_PARENT [--install a,b,c] [--runs 5]
 *
 * PACKAGE_PARENT holds agent_replay/. With no --install only pydantic is there, as on the page.
 * --install adds packages with micropip (network), which the import needed before it was lean.
 */
import { execFileSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { loadPyodide } from "pyodide";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { install: { type: "string", default: "" }, runs: { type: "string", default: "5" }, one: { type: "boolean", default: false } },
});
const parent = resolve(positionals[0] ?? "public/py");

if (values.one) {
  const site = join(dirname(fileURLToPath(import.meta.url)), "..");
  // The site's own trimmed runtime, or the npm package's full lock file when micropip is needed.
  const py = await loadPyodide(values.install ? {} : { indexURL: join(site, "public", "pyodide") });
  const quiet = { messageCallback: () => {} };
  await py.loadPackage(values.install ? ["pydantic", "micropip"] : ["pydantic"], quiet);
  if (values.install) {
    await py.runPythonAsync(`import micropip; await micropip.install(${JSON.stringify(values.install.split(","))})`);
  }
  py.FS.mkdirTree("/app");
  py.FS.mount(py.FS.filesystems.NODEFS, { root: parent }, "/app");
  py.runPython("import sys; sys.path.insert(0, '/app')");
  const started = performance.now();
  try {
    py.runPython("import agent_replay.diff");
    console.log(Math.round(performance.now() - started));
  } catch (error) {
    console.log(`failed: ${String(error).trim().split("\n").at(-1)}`);
  }
} else {
  const args = [fileURLToPath(import.meta.url), parent, "--one", "--install", values.install];
  const times = Array.from({ length: Number(values.runs) }, () => execFileSync(process.execPath, args, { encoding: "utf8" }).trim().split("\n").at(-1));
  console.log(JSON.stringify({ package: parent, installed: ["pydantic", ...values.install.split(",").filter(Boolean)], import_ms: times }));
}
