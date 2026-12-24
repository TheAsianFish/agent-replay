"""M20: pass^k over the committed flake counts: what repeating a task does to a pass rate.

pass^k is the chance that k independent runs of a task all pass. For a task with ``c``
passes in ``n`` runs, τ-bench (Yao et al., arXiv:2406.12045) estimates it without bias
as ``C(c, k) / C(n, k)``, the share of size-k subsets of the runs that hold passes only,
and averages over tasks. This module applies that estimator to runs this repository has
already recorded; it calls nothing.

The number of tasks is a column because it decides how much the average means: τ-bench's
retail figure is over 115 tasks with a simulated user and live tools, and these are one,
two or six tasks with tools served from a recording. The two are not on one scale.

Offline and byte-stable: standard library only.

Usage::

    uv run python -m eval.pass_k [--out eval/results/pass_k.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
OUT = RESULTS / "pass_k.json"
KS = (1, 2, 4, 8)


@dataclass(frozen=True)
class Source:
    """One row of the table: some or all scenarios of a committed report (or of one arm)."""

    label: str
    file: str
    arm: str | None = None
    scenario: str | None = None


SOURCES: tuple[Source, ...] = (
    Source("claude-haiku-5-5, retail (M4)", "m4_flake_haiku.json"),
    Source("qwen2.5:7b, travel desk (M15 control)", "m15_swap_qwen.json", "7b_control_strict"),
    Source("qwen2.5:7b, travel desk (M12 strict)", "m12_arms_qwen.json", "strict"),
    Source("qwen2.5:7b, travel desk (M12 fallback)", "m12_arms_qwen.json", "fallback"),
    Source(
        "qwen2.5:7b, book_earliest_flight alone (M15 control)",
        "m15_swap_qwen.json",
        "7b_control_strict",
        "book_earliest_flight",
    ),
)


def pass_k(passes: int, runs: int, k: int) -> float:
    """The unbiased estimate of the chance that ``k`` runs all pass: ``C(c, k) / C(n, k)``."""
    if not 0 <= passes <= runs:
        raise ValueError(f"need 0 <= passes <= runs, got {passes} of {runs}")
    if not 1 <= k <= runs:
        raise ValueError(f"pass^{k} needs at least {k} runs and k >= 1, got {runs} runs")
    return comb(passes, k) / comb(runs, k)


def mean_pass_k(counts: Sequence[tuple[int, int]], k: int) -> float:
    """The mean over tasks, each given as ``(passes, runs)``."""
    if not counts:
        raise ValueError("no tasks to average over")
    return sum(pass_k(c, n, k) for c, n in counts) / len(counts)


def load_counts(source: Source, results: Path = RESULTS) -> dict[str, tuple[int, int]]:
    """``{scenario: (passes, runs)}``, counted from the report's own outcomes."""
    path = results / source.file
    report = json.loads(path.read_text(encoding="utf-8"))
    scenarios = (report["arms"][source.arm] if source.arm else report)["scenarios"]
    counts: dict[str, tuple[int, int]] = {}
    for s in scenarios:
        if source.scenario not in (None, s["name"]):
            continue
        outcomes = [bool(o["passed"]) for o in s["outcomes"] if o.get("counted", True)]
        if (sum(outcomes), len(outcomes)) != (s["passes"], s["runs"]):
            raise ValueError(f"{path}: {s['name']}'s outcomes disagree with its pass count")
        counts[s["name"]] = (sum(outcomes), len(outcomes))
    if not counts:
        raise ValueError(f"{path}: no scenario {source.scenario!r}")
    return counts


def report(results: Path = RESULTS) -> dict[str, Any]:
    rows = []
    for source in SOURCES:
        counts = load_counts(source, results)
        rows.append(
            {
                "source": source.label,
                "file": f"eval/results/{source.file}",
                "arm": source.arm,
                "tasks": len(counts),
                "counts": {name: list(c) for name, c in counts.items()},
                "pass_k": {str(k): round(mean_pass_k(list(counts.values()), k), 6) for k in KS},
            }
        )
    return {
        "command": "uv run python -m eval.pass_k",
        "method": "mean over tasks of C(passes, k) / C(runs, k), as in arXiv:2406.12045",
        "rows": rows,
    }


def to_markdown(result: dict[str, Any]) -> str:
    lines = [
        "| Runs | Tasks | " + " | ".join(f"pass^{k}" for k in KS) + " |",
        "|---|---|" + "---|" * len(KS),
    ]
    for r in result["rows"]:
        cells = " | ".join(f"{r['pass_k'][str(k)]:.3f}" for k in KS)
        lines.append(f"| {r['source']} | {r['tasks']} | {cells} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    result = report()
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(to_markdown(result))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
