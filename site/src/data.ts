/** The shapes `site/build_data.py` writes, and how to load them. */

export type Json = string | number | boolean | null | Json[] | { [key: string]: Json };
export type Op = "same" | "changed" | "added" | "removed";
export const OPS: readonly Op[] = ["same", "changed", "added", "removed"];

export interface Step {
  index: number;
  kind: string;
  name: string;
  status: string;
  request: Json;
  response: Json;
  error: Json;
  cost_usd: number | null;
  latency_ms: number | null;
}

export interface FieldChange {
  path: string;
  base: Json;
  head: Json;
  base_present: boolean;
  head_present: boolean;
}

export interface Row {
  op: Op;
  base: Step | null;
  head: Step | null;
  cost: number;
  changes: FieldChange[];
}

export interface TraceDiff {
  rows: Row[];
  distance: number;
  counts: Record<Op, number>;
}

export interface Run {
  id: string;
  label: string;
  file: string;
  model: string;
  date: string;
  date_note: string;
  kind: string;
  passed: boolean | null;
  failed_checks: string[];
  checks: { name: string; passed: boolean; advisory: boolean }[] | null;
  cause: string | null;
  output: Json;
  side: string;
}

export interface Verdict {
  passes: number;
  runs: number;
  interval: [number, number];
  interval_name: string;
  confidence: number;
  degenerate: boolean;
  decision: "pass" | "fail" | "continue";
  decided_after: number;
  gate: string;
  source: string;
}

export interface Arm {
  id: string;
  label: string;
  change: string;
  model: string;
  runs: Run[];
  verdict: Verdict;
}

export interface Scenario {
  id: string;
  title: string;
  group: string;
  task: string;
  steps: "tool-calls" | "full";
  distinct_paths?: number;
  left: Run[];
  left_any_run: boolean;
  arms: Arm[];
  causes: Record<string, string>;
  /** `<left side>|<right side>` to the id of their diff. */
  diffs: Record<string, string>;
}

export interface DiffInputs {
  base: string;
  head: string;
  tools_only: boolean;
}

export interface Index {
  headline: {
    recording_passed: boolean;
    passes: number;
    runs: number;
    failed_without_booking: number;
    failed_after_booking: number;
    pass_4: number;
    pass_8: number;
    tau_bench: { quote: string; source: string; url: string; differences: string[] };
  };
  scenarios: Scenario[];
  diffs: Record<string, DiffInputs>;
  python: string[];
}

async function get(path: string): Promise<Response> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response;
}

export async function loadIndex(): Promise<Index> {
  return (await (await get("data/index.json")).json()) as Index;
}

const texts = new Map<string, Promise<string>>();

/** A precomputed diff as the exact text the build wrote, so a recomputed one can be compared to it. */
export function loadDiffText(id: string): Promise<string> {
  let text = texts.get(id);
  if (!text) {
    text = get(`data/diffs/${id}.json`).then((r) => r.text());
    text.catch(() => texts.delete(id));
    texts.set(id, text);
  }
  return text;
}
