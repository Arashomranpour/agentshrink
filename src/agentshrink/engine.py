"""shrink(): turn a long failing agent run into the shortest one that still fails."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .case import Case
from .oracle import BudgetExhausted, Limits, NotReproducible, Oracle, Outcome, Runner
from .reduce import LEVELS, ddmin, get_path, set_path, shrink_value, text_paths
from .stats import runs_to_catch, wilson

# Part of the time/cost budget the search may use; the rest pays for the final check.
_SEARCH_SHARE = 0.85


@dataclass(frozen=True)
class Rate:
    failures: int
    runs: int

    @property
    def value(self) -> float:
        return self.failures / self.runs if self.runs else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.failures, self.runs)

    def __str__(self) -> str:
        lo, hi = self.interval
        return f"{self.failures}/{self.runs} ({self.value:.0%}, 95% CI {lo:.0%}-{hi:.0%})"


@dataclass
class ShrinkResult:
    """Outcome of a shrink.

    complete: the search finished, so no single remaining piece could be removed
        (up to the error rates of the statistical test). False: budget ran out first.
    verified: the small case failed again in fresh replays that the search never saw.
    """

    original: Case
    case: Case
    signature: str
    baseline: Rate
    final: Rate
    complete: bool
    verified: bool
    runs: int
    cost: float
    seconds: float
    cache_hits: int
    undecided: int
    deterministic: bool = False
    errors: dict[str, int] = field(default_factory=dict)

    @property
    def runs_for_regression(self) -> int:
        """Replays a regression test needs to catch this failure with 95% confidence."""
        return 1 if self.deterministic else runs_to_catch(self.final.interval[0])

    def stats(self) -> dict[str, Any]:
        return {
            "signature": self.signature,
            "steps_before": len(self.original),
            "steps_after": len(self.case),
            "chars_before": self.original.chars,
            "chars_after": self.case.chars,
            "baseline_failures": self.baseline.failures,
            "baseline_runs": self.baseline.runs,
            "final_failures": self.final.failures,
            "final_runs": self.final.runs,
            "regression_runs": self.runs_for_regression,
            "complete": self.complete,
            "verified": self.verified,
            "replays": self.runs,
            "cost": round(self.cost, 6),
            "seconds": round(self.seconds, 2),
            "undecided": self.undecided,
            "runner_errors": self.errors,
        }

    def summary(self) -> str:
        lines = [
            f"{len(self.original)} steps -> {len(self.case)} steps, "
            f"{self.original.chars:,} -> {self.case.chars:,} characters",
            f"failure: {self.signature}",
            f"original fails {self.baseline}",
            f"minimal fails  {self.final}",
            f"replays: {self.runs} in {self.seconds:.1f}s"
            + (f", cost {self.cost:.4f}" if self.cost else ""),
        ]
        if not self.complete:
            lines.append("NOTE: the budget ran out, a smaller case may exist")
        if not self.verified:
            lines.append("WARNING: the result was not confirmed in fresh replays")
        if self.undecided:
            lines.append(f"NOTE: {self.undecided} candidates were too close to call and were kept")
        if self.errors:
            errs = ", ".join(f"{k} x{v}" for k, v in self.errors.items())
            lines.append(f"runner errors on candidates (counted as not reproduced): {errs}")
        return "\n".join(lines)

    def save(self, path: str | Path) -> Path:
        """Save the minimal case together with these statistics."""
        return replace(self.case, meta={**self.case.meta, "agentshrink": self.stats()}).save(path)

    def export_pytest(self, directory: str | Path, target: str) -> Path:
        """Write a regression test. ``target`` is the runner as "module:function"."""
        from .export import export_pytest

        meta = {**self.case.meta, "agentshrink": self.stats()}
        return export_pytest(replace(self.case, meta=meta), directory, target)


def shrink(
    case: Case | Sequence[dict[str, Any]],
    run: Runner,
    *,
    signature: str | None = None,
    deterministic: bool = False,
    content: str | None = "sentences",
    max_runs: int = 1000,
    max_seconds: float | None = None,
    max_cost: float | None = None,
    baseline_runs: int = 20,
    verify_runs: int = 20,
    min_rate: float = 0.2,
    max_runs_per_test: int = 40,
    alpha: float = 0.05,
    beta: float = 0.05,
    on_progress: Callable[[Case, int], None] | None = None,
) -> ShrinkResult:
    """Find a small part of ``case`` that still makes ``run`` fail in the same way.

    run: takes a Case, replays it once and returns None/False if the run was fine,
        True or a string naming the failure if it failed, or an Outcome (with a cost).
        May be async. If it raises, that candidate counts as "did not reproduce".
    signature: which failure to keep. Default: the most common one in the baseline.
    deterministic: one replay per candidate instead of a sequential test.
    content: also shorten text, down to "lines", "sentences" or "words". None: only
        remove steps.
    max_runs, max_seconds, max_cost: budget, including baseline and final check. Time
        and cost are checked between replays, so the last replay may go over.
    min_rate: refuse to shrink a failure that is rarer than this.
    on_progress: called with (smaller case, replays so far) after each reduction.
    """
    if not isinstance(case, Case):
        case = Case.from_messages(case)
    if content is not None and content not in LEVELS:
        raise ValueError(f"content must be one of {LEVELS} or None")
    if deterministic:
        baseline_runs = verify_runs = 1
    if baseline_runs < 1 or verify_runs < 1 or max_runs_per_test < 1:
        raise ValueError("run counts must be at least 1")
    if max_runs < baseline_runs + verify_runs + 1:
        raise ValueError(f"max_runs must be at least {baseline_runs + verify_runs + 1}")

    limits = Limits(max_runs, max_seconds, max_cost)
    oracle = Oracle(run, limits, alpha=alpha, beta=beta, max_runs_per_test=max_runs_per_test)
    oracle.deterministic = deterministic
    baseline = _baseline(case, oracle, baseline_runs, signature, min_rate)

    history = [case]

    def accept(candidate: Case) -> bool:
        if not oracle.reproduces(candidate, verify_runs, _SEARCH_SHARE):
            return False
        history.append(candidate)
        if on_progress:
            on_progress(candidate, oracle.runs)
        return True

    complete = True
    try:
        while True:
            before = history[-1].key()
            _shrink_units(history, accept)
            _shrink_parallel_calls(history, accept)
            if content is not None:
                _shrink_content(history, accept, LEVELS[: LEVELS.index(content) + 1])
            if history[-1].key() == before:
                break
    except BudgetExhausted:
        complete = False

    best, final, verified = _verify(history, oracle, baseline, verify_runs)
    return ShrinkResult(
        original=case,
        case=best,
        signature=oracle.signature or "",
        baseline=baseline,
        final=final,
        # After falling back to an earlier case the minimality claim no longer holds.
        complete=complete and verified and best is history[-1],
        verified=verified,
        runs=oracle.runs,
        cost=oracle.cost,
        seconds=oracle.seconds,
        cache_hits=oracle.cache_hits,
        undecided=oracle.undecided,
        deterministic=deterministic,
        errors=dict(oracle.errors),
    )


def _baseline(
    case: Case, oracle: Oracle, runs: int, signature: str | None, min_rate: float
) -> Rate:
    outcomes: list[Outcome | None] = []
    try:
        for _ in range(runs):
            outcomes.append(oracle.replay(case))
    except BudgetExhausted:
        raise NotReproducible("the time or cost budget ran out during the baseline runs") from None
    seen = Counter(o.failure for o in outcomes if o is not None and o.failure)
    if not seen:
        if oracle.last_error is not None:
            raise NotReproducible(
                f"the original case never failed in {runs} run(s); the runner itself raised "
                f"{dict(oracle.errors)}. If that exception is the failure, wrap the runner "
                "with agentshrink.raises(...)"
            ) from oracle.last_error
        raise NotReproducible(f"the original case never failed in {runs} run(s)")
    oracle.signature = signature or seen.most_common(1)[0][0]
    rate = Rate(seen.get(oracle.signature, 0), runs)
    if rate.value < min_rate:
        raise NotReproducible(
            f"failure {oracle.signature!r} appeared in {rate}, below min_rate={min_rate}. "
            f"Failures seen: {dict(seen)}"
        )
    oracle.errors.clear()
    oracle.set_baseline(rate.value)
    return rate


def _shrink_units(history: list[Case], accept: Callable[[Case], bool]) -> None:
    start = history[-1]
    ddmin(start.removable_units(), lambda units: accept(start.keep_units(units)))


def _shrink_parallel_calls(history: list[Case], accept: Callable[[Case], bool]) -> None:
    for call_id in history[-1].parallel_calls():
        # The last sibling stays: dropping whole messages is the step reducer's job.
        if call_id in history[-1].parallel_calls():
            accept(history[-1].without_call(call_id))


def _shrink_content(
    history: list[Case], accept: Callable[[Case], bool], levels: Sequence[str]
) -> None:
    for index in range(len(history[-1])):
        step = history[-1].steps[index]
        if step.pinned:
            continue
        for path in text_paths(step.kind, step.data):

            def test(value: Any, index: int = index, path: tuple[Any, ...] = path) -> bool:
                current = history[-1]
                return accept(
                    current.with_data(index, set_path(current.steps[index].data, path, value))
                )

            shrink_value(get_path(history[-1].steps[index].data, path), test, levels)


def _verify(
    history: list[Case], oracle: Oracle, baseline: Rate, runs: int
) -> tuple[Case, Rate, bool]:
    """Re-test with fresh replays; on failure walk back to larger accepted cases."""
    position = len(history) - 1
    first: Rate | None = None
    stride = 1
    while position > 0:
        failures = done = 0
        try:
            for _ in range(runs):
                failures += oracle.matches(oracle.replay(history[position]))
                done += 1
        except BudgetExhausted:
            first = first or Rate(failures, done)
            break
        rate = Rate(failures, done)
        first = first or rate
        if rate.value >= 0.5 * baseline.value:
            return history[position], rate, True
        position = max(0, position - stride)
        stride *= 2
    if position == 0:  # nothing smaller held up: the baseline already covers the original
        return history[0], baseline, True
    return history[-1], first or Rate(0, 0), False
