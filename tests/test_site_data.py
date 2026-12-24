"""The trace viewer's data (site/build_data.py) says only what the committed files say."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from agent_replay.cassette import Cassette
from agent_replay.diff import diff_steps, steps_from_cassette

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


@pytest.fixture(scope="module")
def build_data() -> ModuleType:
    """Loaded by path: a package called ``site`` would clash with the standard library's."""
    spec = importlib.util.spec_from_file_location("site_build_data", SITE / "build_data.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(build_data: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    out = tmp_path_factory.mktemp("site")
    with pytest.MonkeyPatch.context() as env:  # build() sets the first for the process
        env.setenv("REPLAY_JUDGE_OFFLINE", "1")
        env.delenv("REPLAY_STATS_IMPL", raising=False)
        build_data.build(out)
    return out, json.loads((out / "data" / "index.json").read_text(encoding="utf-8"))


def _scenario(index: Any, name: str) -> Any:
    return next(s for s in index["scenarios"] if s["id"] == name)


def test_it_offers_the_sixty_runs_and_the_six_retail_tasks(built: tuple[Path, Any]) -> None:
    _, index = built
    flight, *retail = index["scenarios"]
    assert [len(a["runs"]) for a in flight["arms"]] == [20, 20, 20]
    assert flight["distinct_paths"] == 5
    assert len(retail) == 6
    assert all(s["left"][0]["model"] == "scripted stand-in, not a model" for s in retail)


def test_the_verdicts_are_the_ones_the_committed_reports_reached(built: tuple[Path, Any]) -> None:
    _, index = built
    swap = json.loads((ROOT / "eval/results/m15_swap_qwen.json").read_text(encoding="utf-8"))
    flight = _scenario(index, "book_earliest_flight")
    for arm in flight["arms"]:
        committed = next(
            s for s in swap["arms"][arm["id"]]["scenarios"] if s["name"] == flight["id"]
        )
        verdict = arm["verdict"]
        assert (verdict["passes"], verdict["runs"]) == (committed["passes"], committed["runs"])
        assert verdict["decision"] == committed["decision"]
        assert verdict["interval_name"] == "Wald"
        assert verdict["gate"].startswith("fixed 20 runs")
        assert verdict["degenerate"] == (committed["passes"] in (0, committed["runs"]))
        assert [r["passed"] for r in arm["runs"]] == [o["passed"] for o in committed["outcomes"]]

    flake = json.loads((ROOT / "eval/results/m4_flake_opus.json").read_text(encoding="utf-8"))
    for committed in flake["scenarios"]:
        verdict = _scenario(index, committed["name"])["arms"][0]["verdict"]
        assert (verdict["passes"], verdict["runs"]) == (committed["passes"], committed["runs"])
        assert verdict["interval"] == pytest.approx(committed["interval"], abs=1e-4)
        assert verdict["decision"] == committed["decision"]


def test_every_offered_pair_has_its_diff(built: tuple[Path, Any]) -> None:
    out, index = built
    used = set()
    for scenario in index["scenarios"]:
        runs = [r for a in scenario["arms"] for r in a["runs"]]
        lefts = scenario["left"] + (runs if scenario["left_any_run"] else [])
        for left in lefts:
            for right in runs:
                used.add(scenario["diffs"][f"{left['side']}|{right['side']}"])
    assert used == set(index["diffs"]) == {p.stem for p in (out / "data/diffs").iterdir()}


def test_a_run_that_did_what_the_recording_did_diffs_at_zero(built: tuple[Path, Any]) -> None:
    out, index = built
    flight = _scenario(index, "book_earliest_flight")
    recording = flight["left"][0]
    for run in (r for a in flight["arms"] for r in a["runs"]):
        key = flight["diffs"][f"{recording['side']}|{run['side']}"]
        diff = json.loads((out / f"data/diffs/{key}.json").read_text(encoding="utf-8"))
        assert (diff["distance"] == 0) == run["passed"], run["id"]


def test_retail_diffs_are_the_packages_own_on_the_committed_cassettes(
    built: tuple[Path, Any],
) -> None:
    out, index = built
    for scenario in index["scenarios"][1:]:
        left, right = scenario["left"][0], scenario["arms"][0]["runs"][0]
        sides = [steps_from_cassette(Cassette.load(ROOT / r["file"])) for r in (left, right)]
        [key] = scenario["diffs"].values()
        assert (out / f"data/diffs/{key}.json").read_text(encoding="utf-8") == (
            diff_steps(*sides).model_dump_json()
        )
        for run in (left, right):
            assert (out / run["side"]).read_bytes() == (ROOT / run["file"]).read_bytes()
        assert right["passed"]
        assert [c for c in right["checks"] if not c["advisory"]]


def test_every_run_names_a_committed_file_a_model_and_a_date(built: tuple[Path, Any]) -> None:
    _, index = built
    for scenario in index["scenarios"]:
        for run in scenario["left"] + [r for a in scenario["arms"] for r in a["runs"]]:
            assert (ROOT / run["file"]).is_file()
            assert run["model"]
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", run["date"])
            assert run["kind"] in {"committed recording", "committed run"}


def test_the_browser_gets_the_shipped_modules_byte_for_byte(built: tuple[Path, Any]) -> None:
    out, index = built
    assert sorted(index["python"]) == sorted(
        p.relative_to(out / "py").as_posix() for p in (out / "py").rglob("*.py")
    )
    for name in index["python"]:
        served = (out / "py" / name).read_bytes()
        if name == "agent_replay/__init__.py":
            assert served == b""
        else:
            source = SITE / name if name == "browser_diff.py" else ROOT / name
            assert served == source.read_bytes()


def test_the_headline_comes_from_the_committed_counts(built: tuple[Path, Any]) -> None:
    out, index = built
    table = json.loads((ROOT / "eval/results/pass_k.json").read_text(encoding="utf-8"))
    row = next(r for r in table["rows"] if r["tasks"] == 1)
    headline = index["headline"]
    assert headline["recording_passed"] is True
    assert [headline["passes"], headline["runs"]] == row["counts"]["book_earliest_flight"]
    # Not every failure is the model's: one run booked DL2207, then asked for a currency
    # conversion the recording does not hold, and strict replay ended it there.
    flight = _scenario(index, "book_earliest_flight")
    ended_after_booking = [
        r
        for r in flight["arms"][0]["runs"]
        if not r["passed"] and "rule:writes_match" not in r["failed_checks"]
    ]
    assert [r["cause"] for r in ended_after_booking] == ["unrecorded"]
    calls = json.loads((out / ended_after_booking[0]["side"]).read_text(encoding="utf-8"))
    assert [(c["name"], c["status"]) for c in calls] == [
        ("search_flights", "exact"),
        ("book_flight", "exact"),
        ("convert_currency", "unrecorded"),
    ]
    assert (headline["failed_without_booking"], headline["failed_after_booking"]) == (9, 1)
    assert headline["pass_4"] == pytest.approx(row["pass_k"]["4"], abs=1e-4)


def test_the_deploy_runs_when_an_input_changes(build_data: ModuleType) -> None:
    """pages.yml's path filters name every file the build reads."""
    workflow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    paths = re.findall(r'^ {6}- "([^"]+)"$', workflow, re.MULTILINE)
    inputs = [
        "site/build_data.py",
        "eval/pass_k.py",
        *(f"agent_replay/{m}.py" for m in build_data.DIFF_MODULES),
        "agent_replay/flake.py",
        "agent_replay/stats.py",
        build_data.FLIGHT_CASSETTE,
        build_data.FLIGHT_SUITE,
        build_data.FLIGHT_RUNS,
        build_data.RETAIL_SUITE,
        build_data.RETAIL_RUNS,
        f"{build_data.RETAIL_LIVE}/cancel_pending_laptop.jsonl",
        f"{build_data.RETAIL_SCRIPTED}/cancel_pending_laptop.jsonl",
    ]
    patterns = [
        re.compile(re.escape(p).replace(r"\*\*", ".*").replace(r"\*", "[^/]*")) for p in paths
    ]
    missing = [i for i in inputs if not any(p.fullmatch(i) for p in patterns)]
    assert missing == []


def test_the_committed_measurement_covers_every_offered_diff(built: tuple[Path, Any]) -> None:
    _, index = built
    path = ROOT / "eval/results/m20_site.json"
    equality = json.loads(path.read_text(encoding="utf-8"))["equality"]
    assert set(equality["pairs"]) == set(index["diffs"])
    assert equality["equal"] == equality["distinct_diffs"] == len(index["diffs"])
