"""The small amount of statistics needed to judge a flaky failure."""

from __future__ import annotations

import math


def wilson(failures: int, runs: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a failure rate."""
    if runs == 0:
        return (0.0, 1.0)
    p = failures / runs
    denom = 1 + z * z / runs
    mid = (p + z * z / (2 * runs)) / denom
    half = z * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs)) / denom
    return (max(0.0, mid - half), min(1.0, mid + half))


def runs_to_catch(rate: float, confidence: float = 0.95, cap: int = 100) -> int:
    """How many runs until a failure with this rate shows up at least once."""
    if rate >= 1:
        return 1
    if rate <= 0:
        return cap
    return min(cap, max(1, math.ceil(math.log(1 - confidence) / math.log(1 - rate))))


class SPRT:
    """Wald's sequential test: does this candidate still fail about as often?

    H1: failure rate >= ``high``. H0: failure rate <= ``low``. It stops as soon as
    the evidence is strong enough, so clear candidates cost only a few replays.
    """

    def __init__(self, low: float, high: float, alpha: float = 0.05, beta: float = 0.05) -> None:
        if not 0 < low < high < 1:
            raise ValueError("need 0 < low < high < 1")
        if not (0 < alpha < 0.5 and 0 < beta < 0.5):
            raise ValueError("alpha and beta must be between 0 and 0.5")
        self._fail = math.log(high / low)
        self._pass = math.log((1 - high) / (1 - low))
        self._accept = math.log((1 - beta) / alpha)
        self._reject = math.log(beta / (1 - alpha))
        self.score = 0.0

    def update(self, failed: bool) -> bool | None:
        """True: still reproduces. False: does not. None: run it again."""
        self.score += self._fail if failed else self._pass
        if self.score >= self._accept:
            return True
        if self.score <= self._reject:
            return False
        return None
