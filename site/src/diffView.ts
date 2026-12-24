/** The two traces side by side, one line per aligned pair of steps. */
import type { FieldChange, Json, Op, Row, Step, TraceDiff } from "./data";
import { OPS } from "./data";
import { h } from "./dom";

const MARK: Record<Op, string> = { same: "=", changed: "~", added: "+", removed: "−" };
const PREVIEW = 160;

function isObject(value: Json | undefined): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function preview(value: Json, limit = PREVIEW): string {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length <= limit ? text : `${text.slice(0, limit - 1)}…`;
}

function argumentsOf(request: Json): string {
  if (!isObject(request)) return preview(request);
  // Sorted, as the diff compares them: key order is not a difference.
  return Object.entries(request)
    .sort(([a], [b]) => (a < b ? -1 : 1))
    .map(([key, value]) => `${key}: ${preview(value, 60)}`)
    .join(", ");
}

/** What a model reply says and asks for, from its content blocks. */
function replyOf(response: Json): string[] {
  const content = isObject(response) ? response["content"] : undefined;
  if (!Array.isArray(content)) return [];
  return content.flatMap((block) => {
    if (!isObject(block)) return [];
    if (block["type"] === "text") return [`“${preview(block["text"] ?? "", 220)}”`];
    if (block["type"] === "tool_use") return [`asks for ${String(block["name"])}(${argumentsOf(block["input"] ?? {})})`];
    return [];
  });
}

const STATUS: Record<string, string> = {
  exact: "served from the recording",
  unrecorded: "never recorded: the run stops here",
};

function stepCell(step: Step | null, side: "base" | "head"): HTMLElement {
  const name = side === "base" ? "Left" : "Right";
  if (!step) return h("div", { class: "cell empty", "data-side": name }, "no matching step");
  const model = step.kind === "model";
  return h(
    "div",
    { class: "cell", "data-side": name },
    h(
      "div",
      { class: "call" },
      h("span", { class: "index" }, String(step.index)),
      model
        ? h("span", { class: "fn" }, "model reply")
        : h("span", {}, h("span", { class: "fn" }, step.name), h("span", { class: "args" }, `(${argumentsOf(step.request)})`)),
    ),
    ...(model ? replyOf(step.response).map((line) => h("div", { class: "reply" }, line)) : []),
    STATUS[step.status] ? h("div", { class: `status ${step.status}` }, STATUS[step.status]) : null,
  );
}

function changeView(change: FieldChange): HTMLElement {
  const value = (present: boolean, v: Json) =>
    h("pre", {}, present ? (typeof v === "string" ? v : JSON.stringify(v, null, 2)) : "(absent)");
  return h(
    "details",
    { class: "change" },
    h(
      "summary",
      {},
      h("code", {}, change.path),
      h("span", { class: "short" }, " differs"),
    ),
    h("div", { class: "pair" }, value(change.base_present, change.base), value(change.head_present, change.head)),
  );
}

function rowView(row: Row): HTMLElement {
  return h(
    "li",
    { class: `row ${row.op}`, "data-op": row.op },
    stepCell(row.base, "base"),
    h("div", { class: "op", title: `${row.op}, cost ${row.cost.toFixed(2)}` }, h("b", { "aria-hidden": "true" }, MARK[row.op]), h("span", {}, row.op)),
    stepCell(row.head, "head"),
    row.changes.length > 0 ? h("div", { class: "changes" }, ...row.changes.map(changeView)) : null,
  );
}

export function diffView(diff: TraceDiff): HTMLElement {
  return h("ol", { class: "rows", "aria-label": "Aligned steps" }, ...diff.rows.map(rowView));
}

export function diffSummary(diff: TraceDiff): string {
  const counts = OPS.filter((op) => diff.counts[op] > 0).map((op) => `${diff.counts[op]} ${op}`);
  return `distance ${Number(diff.distance.toFixed(3))} · ${counts.join(", ") || "no steps"}`;
}
