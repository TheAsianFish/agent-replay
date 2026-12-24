"""Tests for eval.pass_k: τ-bench's pass^k estimator on the committed flake counts."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import pytest

from eval import pass_k as pk


@pytest.mark.parametrize(("passes", "runs"), [(0, 6), (3, 6), (5, 6), (6, 6)])
def test_the_estimate_is_the_share_of_subsets_that_all_pass(passes: int, runs: int) -> None:
    outcomes = [True] * passes + [False] * (runs - passes)
    for k in range(1, runs + 1):
        subsets = list(combinations(outcomes, k))
        assert pk.pass_k(passes, runs, k) == pytest.approx(
            sum(all(s) for s in subsets) / len(subsets)
        )


def test_the_mean_weighs_tasks_equally_not_runs() -> None:
    assert pk.mean_pass_k([(10, 10), (0, 2)], 1) == 0.5
    # A perfect task and a hopeless one: repeating does not lower the mean ...
    assert pk.mean_pass_k([(20, 20), (0, 20)], 8) == 0.5
    # ... and two mediocre tasks with the same mean pass rate collapse.
    assert pk.mean_pass_k([(10, 20), (10, 20)], 8) < 0.001


def test_impossible_counts_are_refused() -> None:
    with pytest.raises(ValueError, match="passes <= runs"):
        pk.pass_k(3, 2, 1)
    with pytest.raises(ValueError, match="at least 8 runs"):
        pk.pass_k(5, 5, 8)
    with pytest.raises(ValueError, match="at least 0 runs"):
        pk.pass_k(5, 5, 0)
    with pytest.raises(ValueError, match="no tasks"):
        pk.mean_pass_k([], 1)


def test_uncounted_runs_are_left_out_and_a_wrong_count_is_refused(tmp_path: Path) -> None:
    scenario = {
        "name": "x",
        "passes": 1,
        "runs": 2,
        "outcomes": [{"passed": True}, {"passed": False}, {"passed": True, "counted": False}],
    }
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"scenarios": [scenario]}), encoding="utf-8")
    assert pk.load_counts(pk.Source("r", "r.json"), tmp_path) == {"x": (1, 2)}
    with pytest.raises(ValueError, match="no scenario 'y'"):
        pk.load_counts(pk.Source("r", "r.json", scenario="y"), tmp_path)
    scenario["passes"] = 2
    path.write_text(json.dumps({"scenarios": [scenario]}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        pk.load_counts(pk.Source("r", "r.json"), tmp_path)


def test_the_committed_table_is_byte_stable(tmp_path: Path) -> None:
    out = tmp_path / "pass_k.json"
    assert pk.main(["--out", str(out)]) == 0
    assert out.read_bytes() == pk.OUT.read_bytes()
