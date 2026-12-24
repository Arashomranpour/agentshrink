"""agentshrink: turn a long failing agent run into the shortest one that still fails."""

from .agenttrace import load_agenttrace
from .case import Case, Step
from .engine import Rate, ShrinkResult, shrink
from .export import assert_fixed, export_pytest
from .oracle import NotReproducible, Outcome, RunnerError, raises
from .replay import MissingRecording, ReplayTools

__version__ = "0.1.0"

__all__ = [
    "Case",
    "MissingRecording",
    "NotReproducible",
    "Outcome",
    "Rate",
    "ReplayTools",
    "RunnerError",
    "ShrinkResult",
    "Step",
    "assert_fixed",
    "export_pytest",
    "load_agenttrace",
    "raises",
    "shrink",
]
