"""Regression tests: write a pytest file for a case, and the check it calls."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

from .case import Case
from .oracle import Runner, execute

_TARGET = re.compile(r"^(?P<module>[^:\n\"'\\]+(?:\.py)?):(?P<name>[A-Za-z_]\w*)$")

_TEMPLATE = '''"""Regression test written by agentshrink.

{description}
It fails while the bug exists and passes once the agent is fixed.
"""

from pathlib import Path

from agentshrink import assert_fixed

CASE = Path(__file__).with_name("{case_file}")


def test_{slug}():
    assert_fixed(CASE, "{target}", runs={runs})
'''


def parse_target(target: str) -> tuple[str, str]:
    match = _TARGET.match(target)
    if not match:
        raise ValueError(
            f"bad target {target!r}: use 'package.module:function' or 'path/file.py:function' "
            "(relative path, forward slashes)"
        )
    return match["module"], match["name"]


def load_target(target: str) -> Runner:
    """Import a runner from "package.module:function" or "path/file.py:function"."""
    module_name, name = parse_target(target)
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    if module_name.endswith(".py"):
        path = Path(module_name).resolve()
        spec = importlib.util.spec_from_file_location(f"_agentshrink_{path.stem}", path)
        if spec is None or spec.loader is None or not path.exists():
            raise ValueError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    fn = getattr(module, name, None)
    if not callable(fn):
        raise ValueError(f"{target!r} is not a function")
    return fn


def assert_fixed(case: Case | str | Path, target: Runner | str, *, runs: int = 1) -> None:
    """Replay a case ``runs`` times and fail on the first failing run."""
    loaded = case if isinstance(case, Case) else Case.load(case)
    run = load_target(target) if isinstance(target, str) else target
    for i in range(1, runs + 1):
        outcome = execute(run, loaded)
        if outcome.failure:
            raise AssertionError(
                f"agent failed with {outcome.failure!r} in run {i} of {runs} "
                f"({len(loaded)}-step case {loaded.name!r})"
            )


def export_pytest(
    case: Case, directory: str | Path, target: str, *, overwrite: bool = True
) -> Path:
    """Write test_<name>.py and its case file. Returns the path of the test."""
    parse_target(target)
    out = Path(directory)
    slug = re.sub(r"\W+", "_", case.name, flags=re.ASCII).strip("_").lower() or "case"
    stats: dict[str, Any] = case.meta.get("agentshrink", {})
    description = "Minimal failing agent run."
    if stats:
        description = (
            f"Reduced from {int(stats['steps_before'])} to {int(stats['steps_after'])} steps. "
            f"The reduced run failed in {int(stats['final_failures'])} of "
            f"{int(stats['final_runs'])} replays."
        )
    case_path, test_path = out / f"{slug}.case.json", out / f"test_{slug}.py"
    for path in (case_path, test_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path.name} already exists in {out}")
    case.save(case_path)
    test_path.write_text(
        _TEMPLATE.format(
            description=description,
            case_file=case_path.name,
            slug=slug,
            target=target,
            runs=int(stats.get("regression_runs", 1)),
        ),
        encoding="utf-8",
    )
    return test_path
