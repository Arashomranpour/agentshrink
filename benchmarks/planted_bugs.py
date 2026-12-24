"""How often does agentshrink find exactly the steps that cause a flaky failure?

Each case is a 40-step run in which 1 to 4 random steps together cause the failure.
We know the right answer, so we can score the result. "naive" is the same delta
debugging with one replay per candidate, which is right for deterministic programs.

    python benchmarks/planted_bugs.py
"""

from __future__ import annotations

import random
import statistics
import sys

from agentshrink import Case, NotReproducible, shrink

CASES = 200
STEPS = 40


def trial(seed: int, rate: float, noise: float, naive: bool) -> tuple[str, int]:
    rng = random.Random(seed)
    culprits = set(rng.sample(range(STEPS), rng.randint(1, 4)))
    case = Case.from_messages({"role": "user", "content": f"step {i}"} for i in range(STEPS))

    def run(c: Case) -> bool:
        present = {int(m["content"].split()[1]) for m in c.messages}
        return rng.random() < (rate if culprits <= present else noise)

    try:
        result = shrink(case, run, content=None, deterministic=naive, max_runs=3000)
    except NotReproducible:
        return "not reproduced", 0
    found = {int(m["content"].split()[1]) for m in result.case.messages}
    if found == culprits:
        return "exact", result.runs
    return ("too large" if culprits < found else "wrong"), result.runs


def main() -> None:
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else CASES
    print(f"{cases} cases per row, {STEPS} steps each\n")
    print("| Failure rate | Background noise | Method | Exact | Too large | Wrong | Replays |")
    print("|---|---|---|---|---|---|---|")
    for rate, noise in ((1.0, 0.0), (0.8, 0.0), (0.8, 0.05), (0.5, 0.0), (0.5, 0.05)):
        for naive in (True, False):
            outcomes = [trial(seed, rate, noise, naive) for seed in range(cases)]
            kinds = [o[0] for o in outcomes]
            share = {k: f"{kinds.count(k) / cases:.0%}" for k in ("exact", "too large")}
            wrong = f"{(kinds.count('wrong') + kinds.count('not reproduced')) / cases:.0%}"
            median = round(statistics.median(o[1] for o in outcomes if o[1]))
            method = "naive" if naive else "agentshrink"
            print(f"| {rate:.0%} | {noise:.0%} | {method} | {share['exact']} |"
                  f" {share['too large']} | {wrong} | {median} |")  # fmt: skip


if __name__ == "__main__":
    main()
