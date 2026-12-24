/// <reference lib="webworker" />
/** Runs the shipped `agent_replay.diff` in Pyodide, off the main thread. */
import type { PyodideAPI } from "pyodide";
import type { DiffInputs } from "./data";

export interface Request {
  /** Absolute URL of the directory the page is served from. */
  root: string;
  python: string[];
  inputs: DiffInputs;
}
export type Reply =
  | { type: "progress"; stage: string }
  | { type: "result"; text: string; import_ms: number; diff_ms: number }
  | { type: "error"; message: string };

const send = (reply: Reply) => {
  self.postMessage(reply);
};

let runtime: Promise<{ py: PyodideAPI; importMs: number }> | undefined;

async function bytes(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

async function start(root: string, python: string[]) {
  send({ type: "progress", stage: "Loading Python" });
  const { loadPyodide } = (await import(/* @vite-ignore */ `${root}pyodide/pyodide.mjs`)) as typeof import("pyodide");
  const [py, sources] = await Promise.all([
    loadPyodide({ indexURL: `${root}pyodide/`, packages: ["pydantic"] }),
    Promise.all(python.map((path) => bytes(`${root}py/${path}`))),
  ]);
  py.FS.mkdirTree("/app/agent_replay");
  python.forEach((path, i) => {
    py.FS.writeFile(`/app/${path}`, sources[i] ?? new Uint8Array());
  });
  send({ type: "progress", stage: "Importing agent_replay.diff" });
  const started = performance.now();
  py.runPython("import sys; sys.path.insert(0, '/app'); import browser_diff");
  return { py, importMs: performance.now() - started };
}

async function recompute({ root, python, inputs }: Request): Promise<void> {
  runtime ??= start(root, python);
  runtime.catch(() => (runtime = undefined));
  const { py, importMs } = await runtime;
  send({ type: "progress", stage: "Diffing" });
  for (const path of [inputs.base, inputs.head]) {
    py.FS.mkdirTree(`/app/${path.slice(0, path.lastIndexOf("/"))}`);
    py.FS.writeFile(`/app/${path}`, await bytes(root + path));
  }
  const started = performance.now();
  const diff = py.pyimport("browser_diff").diff_json;
  const text = diff(`/app/${inputs.base}`, `/app/${inputs.head}`, inputs.tools_only) as string;
  send({ type: "result", text, import_ms: importMs, diff_ms: performance.now() - started });
}

self.addEventListener("message", (event: MessageEvent<Request>) => {
  recompute(event.data).catch((error: unknown) => {
    send({ type: "error", message: error instanceof Error ? error.message : String(error) });
  });
});
