"""Runs the user's agent on a candidate and decides whether the failure is still there."""

from __future__ import annotations

import asyncio
import functools
import inspect
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .case import Case
from .stats import SPRT

DEFAULT_SIGNATURE = "failure"


@dataclass(frozen=True)
class Outcome:
    """What one replay did. ``failure`` is None if the run was fine."""

    failure: str | None = None
    cost: float = 0.0


Runner = Callable[[Case], Any]


class RunnerError(TypeError):
    """The runner returned something agentshrink cannot read."""


class NotReproducible(RuntimeError):
    """The original run does not fail often enough to shrink it."""


class BudgetExhausted(Exception):
    """Internal: stop searching and return the best case so far."""


def to_outcome(value: Any) -> Outcome:
    if isinstance(value, Outcome):
        return value
    if value is None or value is False:
        return Outcome()
    if value is True:
        return Outcome(DEFAULT_SIGNATURE)
    if isinstance(value, str) and value:
        return Outcome(value)
    raise RunnerError(
        "the runner must return None/False (run was fine), True or a non-empty string "
        f"(run failed, string = which failure) or an Outcome; got {value!r}"
    )


def resolve(value: Any) -> Any:
    """Finish an awaitable, also when an event loop is already running (notebooks)."""
    if not inspect.isawaitable(value):
        return value

    async def wait() -> Any:
        return await value

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(wait())
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, wait()).result()


def execute(run: Runner, case: Case) -> Outcome:
    """Call a sync or async runner once."""
    return to_outcome(resolve(run(case)))


def raises(*types: type[BaseException]) -> Callable[[Callable[[Case], Any]], Runner]:
    """Turn "the agent raises X" into a failure::

    @raises(sqlite3.OperationalError)
    def run(case): ...
    """
    caught = types or (Exception,)

    def wrap(fn: Callable[[Case], Any]) -> Runner:
        @functools.wraps(fn)
        def runner(case: Case) -> Any:
            try:
                resolve(fn(case))
            except caught as exc:
                return type(exc).__name__
            return None

        # The wrapper is sync even if fn is async.
        del runner.__wrapped__  # type: ignore[attr-defined]
        return runner

    return wrap


@dataclass
class Limits:
    max_runs: int
    max_seconds: float | None
    max_cost: float | None


class Oracle:
    def __init__(
        self, run: Runner, limits: Limits, *, alpha: float, beta: float, max_runs_per_test: int
    ) -> None:
        self._run = run
        self._limits = limits
        self._alpha, self._beta = alpha, beta
        self._max_per_test = max_runs_per_test
        self._decisions: dict[str, bool] = {}
        self._start = time.monotonic()
        self.signature: str | None = None
        self.low, self.high = 0.25, 0.75
        self.deterministic = False
        self.runs = 0
        self.cost = 0.0
        self.errors: Counter[str] = Counter()
        self.last_error: Exception | None = None
        self.cache_hits = 0
        self.undecided = 0

    @property
    def seconds(self) -> float:
        return time.monotonic() - self._start

    def replay(self, case: Case, share: float = 1.0, reserve_runs: int = 0) -> Outcome | None:
        """One replay. None means the runner raised, which is not the failure we want.

        ``share`` and ``reserve_runs`` hold back part of the budget for the final check.
        """
        lim = self._limits
        if self.runs >= lim.max_runs - reserve_runs:
            raise BudgetExhausted
        if lim.max_seconds is not None and self.seconds >= lim.max_seconds * share:
            raise BudgetExhausted
        if lim.max_cost is not None and self.cost >= lim.max_cost * share:
            raise BudgetExhausted
        self.runs += 1
        try:
            value = execute(self._run, case)
        except RunnerError:
            raise
        except Exception as exc:
            self.errors[type(exc).__name__] += 1
            self.last_error = exc
            return None
        self.cost += value.cost
        return value

    def matches(self, outcome: Outcome | None) -> bool:
        return outcome is not None and outcome.failure == self.signature

    def set_baseline(self, rate: float) -> None:
        # "Still fails" = at least 3/4 of the original rate; "gone" = at most 1/4.
        self.high = min(0.95, 0.75 * rate)
        self.low = max(0.01, 0.25 * rate)

    def reproduces(self, case: Case, reserve_runs: int, share: float) -> bool:
        key = case.key()
        if key in self._decisions:
            self.cache_hits += 1
            return self._decisions[key]
        if self.deterministic:
            verdict = self.matches(self.replay(case, share, reserve_runs))
        else:
            test = SPRT(self.low, self.high, self._alpha, self._beta)
            decision: bool | None = None
            for _ in range(self._max_per_test):
                decision = test.update(self.matches(self.replay(case, share, reserve_runs)))
                if decision is not None:
                    break
            if decision is None:  # not enough evidence: keep the larger case
                self.undecided += 1
            verdict = bool(decision)
        self._decisions[key] = verdict
        return verdict
