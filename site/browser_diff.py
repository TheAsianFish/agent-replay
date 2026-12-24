"""The one function the page calls: diff two sides with the shipped ``agent_replay.diff``.

This file runs twice. ``site/build_data.py`` imports it to precompute every diff the
page offers; the browser loads the same bytes into Pyodide next to the seven
``agent_replay`` modules the diff needs and computes the diff again from the same
inputs. The page then compares the two JSON strings.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from agent_replay.cassette import Cassette
from agent_replay.diff import DiffStep, diff_steps, steps_from_cassette


def tool_path(steps: Sequence[DiffStep]) -> list[DiffStep]:
    """The tool calls alone, renumbered: which tool, with what input, how it was served.

    The committed ``model-live`` runs kept their tool calls but no model requests and no
    tool responses. Diffed against a full recording, even a run that did exactly the same
    would share nothing with it, so both sides are cut down to what both have.
    """
    calls = [s for s in steps if s.kind == "tool"]
    return [
        DiffStep(index=i, kind=s.kind, name=s.name, status=s.status, request=s.request)
        for i, s in enumerate(calls)
    ]


def load_side(path: str) -> list[DiffStep]:
    """A cassette (``.jsonl``) or a run's committed tool calls (``.json``)."""
    if path.endswith(".jsonl"):
        return steps_from_cassette(Cassette.load(Path(path)))
    calls = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        DiffStep(index=i, kind="tool", name=c["name"], status=c["status"], request=c["input"])
        for i, c in enumerate(calls)
    ]


def diff_json(base: str, head: str, tools_only: bool) -> str:
    """The trace diff of two files, as the JSON the page renders."""
    sides = [load_side(base), load_side(head)]
    if tools_only:
        sides = [tool_path(s) for s in sides]
    return diff_steps(*sides).model_dump_json()
