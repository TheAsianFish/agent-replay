import "./style.css";
import { loadDiffText, loadIndex, type Arm, type Index, type Run, type Scenario, type TraceDiff } from "./data";
import { diffSummary, diffView } from "./diffView";
import { byId, h } from "./dom";
import { recompute } from "./recompute";
import { badge, provenance, verdictView } from "./verdictView";

interface Selection {
  scenario: Scenario;
  arm: Arm;
  run: Run;
  left: Run;
}

const scenarioSelect = byId("scenario") as HTMLSelectElement;
const leftSelect = byId("left") as HTMLSelectElement;
const button = byId("recompute") as HTMLButtonElement;
const status = byId("recompute-status");
const BUTTON_LABEL = "Recompute in your browser";
const MEGABYTES = (__PYODIDE_BYTES__ / 1e6).toFixed(1);

function allRuns(scenario: Scenario): Run[] {
  return scenario.arms.flatMap((a) => a.runs);
}

function decodeHash(): string {
  try {
    return decodeURIComponent(location.hash.slice(1));
  } catch {
    return ""; // a truncated %-escape
  }
}

/** `#scenario|run|left`, any part of which may be missing or stale; falls back to the first of each. */
function parseHash(index: Index): Selection {
  const [scenarioId, runId, leftId] = decodeHash().split("|");
  const scenario = index.scenarios.find((s) => s.id === scenarioId) ?? index.scenarios[0];
  const arm = scenario?.arms.find((a) => a.runs.some((r) => r.id === runId)) ?? scenario?.arms[0];
  const run = arm?.runs.find((r) => r.id === runId) ?? arm?.runs[0];
  const lefts = scenario ? [...scenario.left, ...(scenario.left_any_run ? allRuns(scenario) : [])] : [];
  const left = lefts.find((r) => r.id === leftId) ?? lefts[0];
  if (!scenario || !arm || !run || !left) throw new Error("data/index.json holds no runs");
  return { scenario, arm, run, left };
}

function select(scenario: Scenario, run: Run | undefined, left: Run | undefined): void {
  location.hash = [scenario.id, run?.id ?? "", left?.id ?? ""].map(encodeURIComponent).join("|");
}

function armName(scenario: Scenario, run: Run): string {
  const arm = scenario.arms.find((a) => a.runs.includes(run));
  return arm && arm.runs.length > 1 ? `${arm.label}, ${run.label.toLowerCase()}` : run.label;
}

function renderControls({ scenario, arm, run, left }: Selection): void {
  scenarioSelect.value = scenario.id;
  byId("task").textContent = `“${scenario.task}”`;
  byId("arms").replaceChildren(
    ...scenario.arms.map((a) =>
      h(
        "button",
        {
          type: "button",
          "aria-pressed": String(a === arm),
          "data-arm": a.id,
          click: () => {
            const position = arm.runs.indexOf(run);
            select(scenario, a.runs[position] ?? a.runs[0], left);
          },
        },
        h("b", {}, a.label),
        h("span", {}, a.change),
        a.runs.length > 1 ? h("span", { class: "tally" }, `${a.verdict.passes} of ${a.verdict.runs} runs passed`) : null,
      ),
    ),
  );
  byId("arms").hidden = scenario.arms.length < 2;
  const strip = byId("runs");
  strip.hidden = arm.runs.length < 2;
  strip.replaceChildren(
    ...arm.runs.map((r, i) =>
      h(
        "button",
        {
          type: "button",
          class: r.passed ? "pass" : "fail",
          "aria-pressed": String(r === run),
          "aria-label": `${r.label}, ${r.passed ? "passed" : "failed"}`,
          "data-run": r.id,
          click: () => {
            select(scenario, r, left);
          },
        },
        h("span", { "aria-hidden": "true" }, r.passed ? "✓" : "✗"),
        h("small", { "aria-hidden": "true" }, String(i + 1)),
      ),
    ),
  );
  const option = (r: Run, label: string) => h("option", { value: r.id }, label);
  leftSelect.replaceChildren(
    ...scenario.left.map((r) => option(r, r.label)),
    ...(scenario.left_any_run
      ? scenario.arms.map((a) =>
          h("optgroup", { label: a.label }, ...a.runs.map((r) => option(r, `${a.label}, ${r.label.toLowerCase()} (${r.passed ? "passed" : "failed"})`))),
        )
      : []),
  );
  leftSelect.value = left.id;
  byId("left-info").replaceChildren(badge(left.passed), provenance(left));
  byId("right-name").textContent = armName(scenario, run);
  byId("right-info").replaceChildren(badge(run.passed), provenance(run));
  byId("scope").textContent =
    scenario.steps === "tool-calls"
      ? "Tool calls only, on both sides: these runs were saved without model requests or tool responses, so the diff compares which tools were called, in what order, with what input. " +
        `The ${allRuns(scenario).length} runs take ${scenario.distinct_paths ?? 0} distinct paths.`
      : "Every top-level step, model and tool. The left side is a scripted stand-in the tests use, not a model, so its cost and latency mean nothing and are not shown.";
}

function renderReference({ headline }: Index): void {
  const { tau_bench: tau } = headline;
  byId("lede").textContent =
    `A local model booked a flight correctly once, and that run was recorded. Asked again ${headline.runs} times with nothing changed, ` +
    `the same agent passed ${headline.passes}. Of the ${headline.runs - headline.passes} failures, ${headline.failed_without_booking} never booked the right flight; ` +
    `${headline.failed_after_booking} had booked it and was stopped at a call the recording never made. The estimated chance that four runs in a row all pass: ${headline.pass_4.toFixed(3)}.`;
  byId("reference").replaceChildren(
    h("h2", {}, "How that compares"),
    h("p", { class: "score" }, h("b", {}, `pass^4 ${headline.pass_4.toFixed(3)}`), ` from ${headline.passes} of ${headline.runs} runs of one task`),
    h(
      "p",
      {},
      "pass^k is τ-bench's estimate of the chance that k runs of a task all pass. Its authors report, for the best function-calling agents of 2024, ",
      h("q", { cite: tau.url }, tau.quote),
      ". ",
      h("a", { href: tau.url }, tau.source),
      ".",
    ),
    h("p", {}, "It is the source of the measure, not a like-for-like score:"),
    h("ul", {}, ...tau.differences.map((d) => h("li", {}, d))),
  );
}

let rendering = 0;
let loaded = false;
let recomputing = false;

/** Whether the rows on screen belong to the pair picked above them. Until they do, nothing can be recomputed. */
function setLoaded(value: boolean): void {
  loaded = value;
  byId("main").setAttribute("aria-busy", String(!loaded));
  button.disabled = !loaded || recomputing;
}

async function render(index: Index): Promise<void> {
  const ticket = ++rendering;
  const selection = parseHash(index);
  const { scenario, arm, run, left } = selection;
  renderControls(selection);
  byId("verdict").replaceChildren(...verdictView(scenario, arm, run));
  status.textContent = "";
  status.className = "";
  setLoaded(false);
  const id = scenario.diffs[`${left.side}|${run.side}`];
  const inputs = id === undefined ? undefined : index.diffs[id];
  if (id === undefined || !inputs) throw new Error(`no diff for ${left.id} and ${run.id}`);

  let text: string;
  try {
    text = await loadDiffText(id);
  } catch (error) {
    if (ticket !== rendering) return;
    throw error;
  }
  if (ticket !== rendering) return; // another pair was picked while this one loaded
  const diff = JSON.parse(text) as TraceDiff;
  byId("summary").textContent = diffSummary(diff);
  byId("rows").replaceChildren(diffView(diff));
  byId("main").dataset["pair"] = id;
  setLoaded(true);

  button.onclick = () => {
    const clicked = performance.now();
    recomputing = true;
    button.disabled = true;
    status.className = "";
    const show = (message: string, className: string) => {
      if (ticket === rendering) {
        status.textContent = message;
        status.className = className;
      }
    };
    recompute(index.python, inputs, (stage) => {
      show(`${stage}…`, "busy");
    })
      .then((result) => {
        const elapsed = performance.now() - clicked;
        const timing = `${(elapsed / 1000).toFixed(2)} s from the click, ${result.diffMs.toFixed(0)} ms of it the diff itself (Pyodide ${__PYODIDE_VERSION__}).`;
        if (result.text === text) show(`✓ matches the build, byte for byte. ${timing}`, "match");
        else show(`✗ differs from the build. ${timing}`, "mismatch");
        status.dataset["clickMs"] = elapsed.toFixed(1);
        status.dataset["importMs"] = result.importMs.toFixed(1);
        status.dataset["diffMs"] = result.diffMs.toFixed(1);
      })
      .catch((error: unknown) => {
        show(`Could not recompute: ${error instanceof Error ? error.message : String(error)}. The diff above is the build's.`, "mismatch");
      })
      .finally(() => {
        recomputing = false;
        button.disabled = !loaded;
        button.textContent = BUTTON_LABEL;
      });
  };
}

function fail(error: unknown): void {
  setLoaded(false);
  byId("main").setAttribute("aria-busy", "false");
  byId("rows").replaceChildren(); // never another pair's rows under this pair's verdict
  byId("summary").textContent = `Could not load the traces: ${error instanceof Error ? error.message : String(error)}. Reload to try again.`;
}

async function start(): Promise<void> {
  button.textContent = `${BUTTON_LABEL} (downloads ${MEGABYTES} MB of Python once)`;
  const index = await loadIndex();
  const groups = Map.groupBy(index.scenarios, (s) => s.group);
  scenarioSelect.replaceChildren(
    ...[...groups].map(([label, scenarios]) => h("optgroup", { label }, ...scenarios.map((s) => h("option", { value: s.id }, s.title)))),
  );
  const find = (id: string) => index.scenarios.find((s) => s.id === id);
  scenarioSelect.addEventListener("change", () => {
    const scenario = find(scenarioSelect.value);
    if (scenario) select(scenario, undefined, undefined);
  });
  leftSelect.addEventListener("change", () => {
    const { scenario, run } = parseHash(index);
    select(scenario, run, [...scenario.left, ...allRuns(scenario)].find((r) => r.id === leftSelect.value));
  });
  window.addEventListener("hashchange", () => {
    render(index).catch(fail);
  });
  renderReference(index);
  await render(index);
}

start().catch(fail);
