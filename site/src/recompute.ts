import type { DiffInputs } from "./data";
import type { Reply, Request } from "./worker";

export interface Recomputed {
  text: string;
  importMs: number;
  diffMs: number;
}

let worker: Worker | undefined;

/** Diff `inputs` in the browser's Python. One at a time: the button is disabled while it runs. */
export function recompute(python: string[], inputs: DiffInputs, onProgress: (stage: string) => void): Promise<Recomputed> {
  const target = (worker ??= new Worker(new URL("./worker.ts", import.meta.url), { type: "module" }));
  return new Promise((resolve, reject) => {
    target.onerror = (event) => {
      worker = undefined;
      reject(new Error(event.message || "the Python worker could not start"));
    };
    target.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (data.type === "progress") onProgress(data.stage);
      else if (data.type === "error") reject(new Error(data.message));
      else resolve({ text: data.text, importMs: data.import_ms, diffMs: data.diff_ms });
    };
    target.postMessage({ root: new URL("./", document.baseURI).href, python, inputs } satisfies Request);
  });
}
