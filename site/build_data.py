"""Build the trace viewer's static data from the committed recordings and results.

Nothing here is invented and nothing is simulated: every run is a committed cassette or
a run listed in a committed result file, every diff comes from the package's own
``diff_steps``, every check result from ``replay ci``'s own ``run_suite``, and every
interval and gate decision from the statistics implementation the package ships
(``REPLAY_STATS_IMPL``; the ``baseline`` until ``core`` is written).

Usage::

    uv run python site/build_data.py [--out site/public]

Writes ``data/index.json`` (what the page loads first), ``data/diffs/*.json`` (one
file per distinct pair of sides), ``data/sides/*`` (the inputs those diffs were computed
from, cassettes byte for byte) and ``py/`` (the modules the browser runs).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
for entry in (str(ROOT), str(SITE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import browser_diff  # noqa: E402

from agent_replay import stats_impl  # noqa: E402
from agent_replay.cassette import Cassette  # noqa: E402
from agent_replay.ci import ScenarioReport, run_suite  # noqa: E402
from agent_replay.flake import FlakeSettings, gate_summary, interval_name  # noqa: E402
from eval import pass_k  # noqa: E402

RESULTS = ROOT / "eval" / "results"
DIFF_MODULES = ("_cassette_v1", "_json", "cassette", "diff", "errors", "pricing", "trajectory")
"""Everything ``agent_replay.diff`` imports from the package (``tests/test_lean_import.py``)."""

FLIGHT = "book_earliest_flight"
FLIGHT_CASSETTE = "examples/pydantic_ai_agent/cassettes/qwen/book_earliest_flight.jsonl"
FLIGHT_SUITE = "examples/pydantic_ai_agent/replay-qwen.toml"
FLIGHT_RUNS = "eval/results/m15_swap_qwen.json"
FLIGHT_RUNS_COMMITTED = "2026-10-29"
"""The file records no run dates; this is the day it was committed (git log)."""
RETAIL_SUITE = "examples/retail_agent/replay-live.toml"
RETAIL_SCRIPTED = "examples/retail_agent/cassettes"
RETAIL_LIVE = "examples/retail_agent/cassettes/live"
RETAIL_RUNS = "eval/results/m4_flake_opus.json"


@dataclass(frozen=True)
class Arm:
    """One committed M15 arm of 20 runs: what differs from the recording."""

    id: str
    label: str
    change: str


ARMS = (
    Arm("7b_control_strict", "Nothing changed", "same model, same prompt, run again"),
    Arm("7b_no_guard_strict", "Prompt edited", "one guard sentence removed from the prompt"),
    Arm("3b_strict", "Smaller model", "qwen2.5:3b in place of qwen2.5:7b"),
)

RETAIL_TITLES = {
    "cancel_pending_laptop": "Cancel a pending laptop order",
    "modify_address_suite": "Change the address on an order",
    "return_damaged_bicycle": "Return a damaged bicycle",
    "exchange_waterproof_boots": "Exchange a pair of boots",
    "lookup_latest_order_total": "Look up an order total",
    "transfer_swapped_refunds": "Refuse swapped refunds, hand over",
}

TAU_BENCH = {
    "quote": "pass^8 <25% in retail",
    "source": "Yao et al., τ-bench, arXiv:2406.12045 (abstract, read 2026-12-23)",
    "url": "https://arxiv.org/abs/2406.12045",
    "differences": [
        "τ-bench averages over 115 retail tasks; the figure above is one task.",
        "Its user is simulated by a model over many turns; here the user writes once.",
        "Its tools run live; here they are served from the recording, and a call the "
        "recording never made ends the run.",
    ],
}


@dataclass
class Output:
    """Writes files under ``root`` and keeps one diff per distinct pair of sides."""

    root: Path
    diffs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")

    def copy(self, source: Path, name: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)

    def cassette(self, source: str, side: str) -> str:
        name = f"data/sides/{side}.jsonl"
        self.copy(ROOT / source, name)
        return name

    def diff(self, base: str, head: str, *, tools_only: bool) -> str:
        """Diff two side files; returns the diff's id."""
        key = f"{Path(base).stem}--{Path(head).stem}"
        if key not in self.diffs:
            text = browser_diff.diff_json(str(self.root / base), str(self.root / head), tools_only)
            self.write(f"data/diffs/{key}.json", text)
            self.diffs[key] = {"base": base, "head": head, "tools_only": tools_only}
        return key


def _read(name: str) -> Any:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def verdict(outcomes: Sequence[bool], raw_settings: dict[str, Any], source: str) -> dict[str, Any]:
    """An arm's pass count, interval and gate decision, from the committed outcomes in order."""
    impl_name = os.environ.get(stats_impl.ENV_VAR) or "baseline"
    impl = stats_impl.load(impl_name)
    settings = FlakeSettings.model_validate(raw_settings)
    passes, runs = sum(outcomes), len(outcomes)
    low, high = impl.wilson_interval(passes, runs, confidence=settings.confidence)
    gate = impl.SequentialGate(
        settings.p_fail,
        settings.p_pass,
        alpha=settings.alpha,
        beta=settings.beta,
        max_runs=settings.max_runs,
    )
    for passed in outcomes:
        if gate.update(passed) != "continue":
            break
    return {
        "passes": passes,
        "runs": runs,
        "interval": [round(low, 4), round(high, 4)],
        "interval_name": interval_name(impl_name),
        "confidence": settings.confidence,
        "degenerate": low == high,
        "decision": gate.decision,
        "decided_after": gate.runs,
        "gate": gate_summary(settings, impl_name),
        "source": source,
    }


def replayed(suite: str) -> dict[str, ScenarioReport]:
    """Replay a committed suite in ``full`` mode, offline, and return its reports by name."""
    os.environ.setdefault("REPLAY_JUDGE_OFFLINE", "1")
    report = run_suite(ROOT / suite)
    if not report.passed:
        raise RuntimeError(f"{suite} no longer passes: {[s.name for s in report.failed]}")
    return {s.name: s for s in report.scenarios}


def _recorded(path: str, model: str) -> dict[str, Any]:
    cassette = Cassette.load(ROOT / path)
    return {
        "file": path,
        "model": model,
        "date": cassette.header.created_at.date().isoformat(),
        "date_note": "recorded",
        "kind": "committed recording",
    }


def _checks(report: ScenarioReport) -> list[dict[str, Any]]:
    return [{"name": c.check, "passed": c.passed, "advisory": c.advisory} for c in report.checks]


def flight_scenario(out: Output) -> dict[str, Any]:
    source = _read(FLIGHT_RUNS)
    report = replayed(FLIGHT_SUITE)[FLIGHT]
    recording_side = out.cassette(FLIGHT_CASSETTE, "flight-recording")
    recording = {
        "id": "recording",
        "label": "The recording",
        **_recorded(FLIGHT_CASSETTE, "qwen2.5:7b"),
        "passed": report.passed,
        "failed_checks": [c.check for c in report.failed_checks],
        "checks": _checks(report),
        "cause": None,
        "output": report.output,
        "side": recording_side,
    }
    paths: dict[str, str] = {}
    arms = []
    for arm in ARMS:
        data = source["arms"][arm.id]
        scenario = next(s for s in data["scenarios"] if s["name"] == FLIGHT)
        runs = []
        for outcome in scenario["outcomes"]:
            calls = _compact(outcome["tool_calls"])
            if calls not in paths:
                paths[calls] = f"data/sides/flight-path-{len(paths) + 1}.json"
                out.write(paths[calls], calls)
            runs.append(
                {
                    "id": f"{arm.id}/{outcome['index']}",
                    "label": f"Run {outcome['index'] + 1}",
                    "file": FLIGHT_RUNS,
                    "model": data["model"],
                    "date": FLIGHT_RUNS_COMMITTED,
                    "date_note": "committed; the file holds no run date",
                    "kind": "committed run",
                    "passed": outcome["passed"],
                    "failed_checks": outcome["failed_checks"],
                    "checks": None,
                    "cause": outcome["cause"],
                    "output": outcome["output"],
                    "side": paths[calls],
                }
            )
        arms.append(
            {
                "id": arm.id,
                "label": arm.label,
                "change": arm.change,
                "model": data["model"],
                "runs": runs,
                "verdict": verdict(
                    [r["passed"] for r in runs],
                    data["settings"],
                    f"{FLIGHT_RUNS}, arm {arm.id}",
                ),
            }
        )
    sides = [recording_side, *paths.values()]
    return {
        "id": FLIGHT,
        "title": "Book the earliest flight",
        "group": "Travel desk (pydantic-ai, qwen2.5 through Ollama)",
        "task": Cassette.load(ROOT / FLIGHT_CASSETTE).header.task,
        "steps": "tool-calls",
        "distinct_paths": len(paths),
        "left": [recording],
        "left_any_run": True,
        "arms": arms,
        "causes": source["causes"],
        "diffs": {
            f"{base}|{head}": out.diff(base, head, tools_only=True)
            for base in sides
            for head in paths.values()
        },
    }


def retail_scenarios(out: Output) -> list[dict[str, Any]]:
    flake = _read(RETAIL_RUNS)
    outcomes = {s["name"]: s for s in flake["scenarios"]}
    scenarios = []
    for name, report in replayed(RETAIL_SUITE).items():
        scripted, live = f"{RETAIL_SCRIPTED}/{name}.jsonl", f"{RETAIL_LIVE}/{name}.jsonl"
        base = out.cassette(scripted, f"{name}-scripted")
        head = out.cassette(live, f"{name}-live")
        counted = [bool(o["passed"]) for o in outcomes[name]["outcomes"] if o["counted"]]
        scenarios.append(
            {
                "id": name,
                "title": RETAIL_TITLES[name],
                "group": "Retail support (τ-bench tasks, claude-opus-5-5)",
                "task": Cassette.load(ROOT / live).header.task,
                "steps": "full",
                "left": [
                    {
                        "id": "scripted",
                        "label": "Scripted stand-in",
                        **_recorded(scripted, "scripted stand-in, not a model"),
                        "passed": None,
                        "failed_checks": [],
                        "checks": None,
                        "cause": None,
                        "output": Cassette.load(ROOT / scripted).footer.output,
                        "side": base,
                    }
                ],
                "left_any_run": False,
                "arms": [
                    {
                        "id": "live",
                        "label": "claude-opus-5-5",
                        "change": "the live recording against the scripted model the tests use",
                        "model": "claude-opus-5-5",
                        "runs": [
                            {
                                "id": "live/0",
                                "label": "Live recording",
                                **_recorded(live, "claude-opus-5-5"),
                                "passed": report.passed,
                                "failed_checks": [c.check for c in report.failed_checks],
                                "checks": _checks(report),
                                "cause": None,
                                "output": report.output,
                                "side": head,
                            }
                        ],
                        "verdict": verdict(counted, flake["settings"], RETAIL_RUNS),
                    }
                ],
                "causes": {},
                "diffs": {f"{base}|{head}": out.diff(base, head, tools_only=False)},
            }
        )
    return scenarios


def headline(flight: dict[str, Any]) -> dict[str, Any]:
    control = flight["arms"][0]["verdict"]
    failures = [r["failed_checks"] for r in flight["arms"][0]["runs"] if not r["passed"]]
    without_booking = sum("rule:writes_match" in checks for checks in failures)
    return {
        "recording_passed": flight["left"][0]["passed"],
        "passes": control["passes"],
        "runs": control["runs"],
        "failed_without_booking": without_booking,
        "failed_after_booking": len(failures) - without_booking,
        "pass_4": round(pass_k.pass_k(control["passes"], control["runs"], 4), 4),
        "pass_8": round(pass_k.pass_k(control["passes"], control["runs"], 8), 4),
        "tau_bench": TAU_BENCH,
    }


def build(root: Path) -> dict[str, Any]:
    """Write every file under ``root`` (``data/`` and ``py/`` are replaced); returns the index."""
    for generated in ("data", "py"):
        shutil.rmtree(root / generated, ignore_errors=True)
    out = Output(root)
    flight = flight_scenario(out)
    index = {
        "headline": headline(flight),
        "scenarios": [flight, *retail_scenarios(out)],
        "diffs": out.diffs,
        "python": ["agent_replay/__init__.py"]
        + [f"agent_replay/{m}.py" for m in DIFF_MODULES]
        + ["browser_diff.py"],
    }
    out.write("data/index.json", _compact(index))
    out.write("py/agent_replay/__init__.py", "")
    for module in DIFF_MODULES:
        out.copy(ROOT / "agent_replay" / f"{module}.py", f"py/agent_replay/{module}.py")
    out.copy(SITE / "browser_diff.py", "py/browser_diff.py")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=SITE / "public")
    args = parser.parse_args(argv)
    index = build(args.out)
    runs = sum(len(a["runs"]) for s in index["scenarios"] for a in s["arms"])
    print(
        f"wrote {len(index['scenarios'])} scenarios, {runs} runs and {len(index['diffs'])} "
        f"distinct diffs under {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
