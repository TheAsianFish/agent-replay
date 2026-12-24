"""The trace diff loads from seven modules, pydantic and the standard library.

``site/`` ships those modules byte for byte and runs them in the browser, where none
of the package's other dependencies is installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from anthropic import NOT_GIVEN, omit
from anthropic.types import TextBlock

from agent_replay._json import canonical_json, to_jsonable

ROOT = Path(__file__).resolve().parents[1]
DIFF_MODULES = ("_cassette_v1", "_json", "cassette", "diff", "errors", "pricing", "trajectory")
LIVE = ROOT / "examples/retail_agent/cassettes/live/cancel_pending_laptop.jsonl"
SCRIPTED = ROOT / "examples/retail_agent/cassettes/cancel_pending_laptop.jsonl"

PROBE = """
import importlib.metadata, json, re, sys
from pathlib import Path

package, base, head = sys.argv[1:]

def closure(name, seen):
    key = re.sub(r"[-_.]+", "-", name).lower()
    if key not in seen:
        seen.add(key)
        for line in importlib.metadata.requires(name) or []:
            if "extra ==" not in line:
                closure(re.match(r"[A-Za-z0-9_.-]+", line)[0], seen)
    return seen

allowed = closure("pydantic", set())
owners = importlib.metadata.packages_distributions()

class Block:
    def find_spec(self, name, path=None, target=None):
        top = name.partition(".")[0]
        dists = {re.sub(r"[-_.]+", "-", d).lower() for d in owners.get(top, [])}
        if dists and not dists & allowed and top != "agent_replay":
            raise ModuleNotFoundError(f"{name} is blocked", name=name)

sys.meta_path.insert(0, Block())
sys.path.insert(0, package)
from agent_replay import diff
from agent_replay.cassette import Cassette

assert Path(diff.__file__).is_relative_to(package), diff.__file__
steps = [diff.steps_from_cassette(Cassette.load(Path(p))) for p in (base, head)]
result = diff.diff_steps(*steps)
print(json.dumps({
    "modules": sorted(m for m in sys.modules if m.startswith("agent_replay.")),
    "diff": result.model_dump_json(),
}))
"""


def test_the_diff_runs_on_seven_modules_and_pydantic(tmp_path: Path) -> None:
    package = tmp_path / "agent_replay"
    package.mkdir()
    (package / "__init__.py").touch()
    for name in DIFF_MODULES:
        shutil.copy(ROOT / "agent_replay" / f"{name}.py", package)
    done = subprocess.run(
        [sys.executable, "-c", PROBE, str(tmp_path), str(SCRIPTED), str(LIVE)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    lean = json.loads(done.stdout)
    assert lean["modules"] == [f"agent_replay.{m}" for m in DIFF_MODULES]

    from agent_replay.cassette import Cassette  # noqa: PLC0415
    from agent_replay.diff import diff_steps, steps_from_cassette  # noqa: PLC0415

    full = diff_steps(*(steps_from_cassette(Cassette.load(p)) for p in (SCRIPTED, LIVE)))
    assert lean["diff"] == full.model_dump_json()


def test_sdk_values_still_serialise_when_the_sdk_is_loaded() -> None:
    block = TextBlock(type="text", text="hi")
    assert block.citations is None
    assert to_jsonable([{"block": block, "a": NOT_GIVEN, "b": omit}]) == [
        {"block": {"type": "text", "text": "hi"}}
    ]
    assert canonical_json({"nested": {"deep": (block,)}}) == (
        '{"nested":{"deep":[{"text":"hi","type":"text"}]}}'
    )


def test_importing_the_serialiser_does_not_import_the_sdk(tmp_path: Path) -> None:
    package = tmp_path / "agent_replay"
    package.mkdir()
    (package / "__init__.py").touch()
    shutil.copy(ROOT / "agent_replay" / "_json.py", package)
    code = (
        "import sys; from agent_replay._json import canonical_json as c; "
        "assert c({'b': {2, 1}, 'a': 1.5}) == '{\"a\":1.5,\"b\":[1,2]}'; "
        "assert 'anthropic' not in sys.modules"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=tmp_path
    )
    assert done.returncode == 0, done.stderr
