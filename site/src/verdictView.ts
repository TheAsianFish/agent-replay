/** What the checks said about the run on the right, and what its whole arm adds up to. */
import type { Arm, Run, Scenario, Verdict } from "./data";
import { h } from "./dom";

const REPO = "https://github.com/TheAsianFish/agent-replay/blob/main/";

const CHECKS: Record<string, string> = {
  "rule:writes_match": "it did not make exactly the booking the task asks for",
  "rule:answer_states": "its answer is missing or leaves out a fact the task requires",
  tool_sequence: "it did not call the expected tools in order",
  "error:UnrecordedCallError": "it made a call the recording never made",
};

export function badge(passed: boolean | null): HTMLElement {
  if (passed === null) return h("span", { class: "badge none" }, "not checked");
  return h("span", { class: `badge ${passed ? "pass" : "fail"}` }, passed ? "✓ passed" : "✗ failed");
}

export function provenance(run: Run): HTMLElement {
  return h(
    "p",
    { class: "provenance" },
    h("b", {}, run.kind),
    ` · ${run.model} · ${run.date} (${run.date_note}) · `,
    h("a", { href: REPO + run.file }, run.file),
  );
}

function runVerdict(scenario: Scenario, run: Run): HTMLElement {
  const passedChecks = run.checks?.filter((c) => !c.advisory) ?? [];
  const advisory = run.checks?.filter((c) => c.advisory) ?? [];
  return h(
    "section",
    { class: "panel", "aria-label": "This run" },
    h("h3", {}, `${run.label} `, badge(run.passed)),
    run.failed_checks.length > 0
      ? h(
          "ul",
          { class: "failed" },
          ...run.failed_checks.map((name) => h("li", {}, h("code", {}, name), CHECKS[name] ? ` ${CHECKS[name]}` : "")),
        )
      : h(
          "p",
          {},
          passedChecks.length > 0
            ? `All ${passedChecks.length} gating checks pass when this recording is replayed.`
            : "Every check passed.",
          advisory.length > 0 ? ` The LLM judge also graded it (${advisory.every((c) => c.passed) ? "passed" : "failed"}), but it is advisory: it has not been calibrated against people yet.` : "",
        ),
    run.cause && run.cause !== "passed" && scenario.causes[run.cause]
      ? h("p", { class: "quiet" }, `Cause: ${scenario.causes[run.cause] ?? ""}.`)
      : null,
    run.output
      ? h("blockquote", {}, typeof run.output === "string" ? run.output : JSON.stringify(run.output))
      : h("p", { class: "quiet" }, "The run ended before the agent gave an answer."),
    provenance(run),
  );
}

const percent = (value: number) => `${Math.round(value * 100)}%`;

function intervalBar(v: Verdict): HTMLElement {
  const [low, high] = v.interval;
  const label = `${percent(v.passes / v.runs)} of runs passed; ${percent(v.confidence)} ${v.interval_name} interval ${percent(low)} to ${percent(high)}`;
  const style = (left: number, width?: number) => `left:${left * 100}%${width === undefined ? "" : `;width:${width * 100}%`}`;
  return h(
    "div",
    { class: "interval", role: "img", "aria-label": label },
    h("div", { class: "track" }, h("i", { class: "range", style: style(low, high - low) }), h("i", { class: "dot", style: style(v.passes / v.runs) })),
    h("div", { class: "ticks", "aria-hidden": "true" }, h("span", {}, "0%"), h("span", {}, "50%"), h("span", {}, "100%")),
  );
}

const DECISION = { pass: "The gate passes", fail: "The gate fails", continue: "The gate has not decided" } as const;

function armVerdict(scenario: Scenario, arm: Arm): HTMLElement {
  const v = arm.verdict;
  const [low, high] = v.interval;
  return h(
    "section",
    { class: "panel", "aria-label": "All runs" },
    h("h3", {}, scenario.steps === "full" ? `Live runs of ${arm.model}` : `${arm.label}: all ${v.runs} runs`),
    h("p", { class: "score", "data-testid": "score" }, h("b", {}, `${v.passes} / ${v.runs}`), " passed"),
    intervalBar(v),
    h(
      "p",
      { "data-testid": "interval" },
      `${percent(v.confidence)} ${v.interval_name} interval [${low.toFixed(2)}, ${high.toFixed(2)}]`,
      v.degenerate ? h("em", {}, ` Not informative: a ${v.interval_name} interval shrinks to a point when every run agrees, whatever the number of runs.`) : null,
    ),
    h("p", { "data-testid": "decision" }, h("b", {}, DECISION[v.decision]), `: ${v.gate}.`),
    scenario.steps === "full"
      ? h("p", { class: "quiet" }, "These runs were recorded separately. The recording on the right is not one of them.")
      : null,
    h("p", { class: "provenance" }, h("a", { href: REPO + v.source.split(",")[0] }, v.source)),
  );
}

export function verdictView(scenario: Scenario, arm: Arm, run: Run): HTMLElement[] {
  return [runVerdict(scenario, run), armVerdict(scenario, arm)];
}
