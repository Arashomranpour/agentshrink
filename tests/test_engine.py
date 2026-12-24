import json
import random

import pytest

from agentshrink import (
    Case,
    MissingRecording,
    NotReproducible,
    Outcome,
    RunnerError,
    raises,
    shrink,
)
from agentshrink.reduce import LEVELS, ddmin, shrink_value, split
from agentshrink.stats import SPRT, runs_to_catch, wilson


def user(*texts):
    return [{"role": "user", "content": t} for t in texts]


def texts(case):
    return [m["content"] for m in case.messages]


def needs(*wanted):
    return lambda case: set(wanted) <= set(texts(case))


# reducers -----------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(30))
def test_ddmin_finds_exact_set(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 60)
    want = set(rng.sample(range(n), rng.randint(0, min(5, n))))
    assert set(ddmin(range(n), lambda xs: want <= set(xs))) == want


def test_ddmin_is_one_minimal_for_non_monotone_tests():
    def test(xs):
        return len(xs) % 2 == 0 and 3 in xs

    out = ddmin(range(10), test)
    assert test(out)
    assert not any(test(out[:i] + out[i + 1 :]) for i in range(len(out)))


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize(
    "text",
    ["", " ", "a", "One. Two!  Three?\n\nFour 3.5 v1.2.3", "سلام. خوبی؟ بله", "a\r\nb\n", "\n\n"],
)
def test_split_is_lossless(level, text):
    assert "".join(split(text, level)) == text


def test_json_text_stays_valid_json():
    value = json.dumps({"rows": [{"id": i, "note": f"n{i}"} for i in range(9)], "page": 1})

    def test(text):
        rows = json.loads(text).get("rows", [])
        return any(r.get("note") == "n4" for r in rows)

    assert json.loads(shrink_value(value, test, LEVELS)) == {"rows": [{"note": "n4"}]}


# statistics ---------------------------------------------------------------------
def test_stats():
    lo, hi = wilson(8, 10)
    assert (round(lo, 2), round(hi, 2)) == (0.49, 0.94)
    assert [runs_to_catch(r) for r in (1, 0.5, 0)] == [1, 5, 100]
    with pytest.raises(ValueError):
        SPRT(0.5, 0.5)


def test_sprt_error_rates():
    rng = random.Random(0)

    def accepted(rate):
        test = SPRT(0.2, 0.6)
        while (decision := test.update(rng.random() < rate)) is None:
            pass
        return decision

    assert sum(accepted(0.2) for _ in range(2000)) / 2000 <= 0.06
    assert sum(accepted(0.6) for _ in range(2000)) / 2000 >= 0.94


# shrink -------------------------------------------------------------------------
def test_deterministic():
    case = Case.from_messages(user(*"abcdefghij"))
    result = shrink(case, needs("c", "h"), deterministic=True)
    assert texts(result.case) == ["c", "h"]
    assert result.complete and result.verified and result.runs_for_regression == 1


def test_flaky_failure():
    rng = random.Random(1)
    want = needs("c", "h")
    result = shrink(
        user(*"abcdefghijklmnop"), lambda c: want(c) and rng.random() < 0.6, max_runs=2000
    )
    assert texts(result.case) == ["c", "h"]
    assert result.verified and result.runs_for_regression > 1


def test_system_message_is_pinned():
    messages = [{"role": "system", "content": "Be safe. Be kind."}, *user("a", "b")]
    result = shrink(messages, needs("b"), deterministic=True)
    assert texts(result.case) == ["Be safe. Be kind.", "b"]
    everything = Case.from_messages(messages, pin=lambda m: False)
    assert texts(shrink(everything, needs("b"), deterministic=True).case) == ["b"]


def test_keeps_the_same_failure():
    def run(case):
        if "a" in texts(case) and "b" in texts(case):
            return "leak"
        return "crash"  # everything smaller fails in a different way

    result = shrink(user("a", "b", "c"), run, deterministic=True)
    assert (texts(result.case), result.signature) == (["a", "b"], "leak")
    other = shrink(user("a", "c"), run, deterministic=True, signature="crash")
    assert texts(other.case) == []


def test_not_reproducible():
    with pytest.raises(NotReproducible, match="never failed"):
        shrink(user("a"), lambda c: False)
    with pytest.raises(NotReproducible, match="raises") as info:
        shrink(user("a"), lambda c: 1 / 0)
    assert isinstance(info.value.__cause__, ZeroDivisionError)
    hits = iter([True] + [False] * 99)
    with pytest.raises(NotReproducible, match="min_rate"):
        shrink(user("a"), lambda c: next(hits))


def test_bad_return_value_is_an_error():
    with pytest.raises(RunnerError):
        shrink(user("a"), lambda c: {"failed": True})
    with pytest.raises(RunnerError):
        shrink(user("a"), lambda c: "")


def test_errors_on_candidates_are_reported():
    def run(case):
        if "a" not in texts(case):
            raise ConnectionError("no")
        return True

    result = shrink(user("a", "b"), run, deterministic=True)
    assert texts(result.case) == ["a"]
    assert result.errors["ConnectionError"] >= 1 and "ConnectionError" in result.summary()


def test_outage_is_not_reported_as_success():
    calls = 0

    def run(case):
        nonlocal calls
        calls += 1
        if calls > 30:
            raise ConnectionError
        return "b" in texts(case)

    result = shrink(user(*"abcdefgh"), run)
    assert not result.complete


def test_budgets():
    calls = 0

    def run(case):
        nonlocal calls
        calls += 1
        return Outcome("x" if {"c", "h", "p"} <= set(texts(case)) else None, cost=0.01)

    letters = user(*"abcdefghijklmnopqrstuvwxyz")
    result = shrink(letters, run, max_runs=60)
    assert calls == result.runs <= 60
    assert not result.complete and result.verified and {"c", "h", "p"} <= set(texts(result.case))
    calls = 0
    result = shrink(letters, run, max_cost=0.5)
    assert result.cost <= 0.51 and not result.complete
    with pytest.raises(NotReproducible, match="budget"):
        shrink(letters, run, max_cost=0.05)
    with pytest.raises(ValueError):
        shrink(letters, run, max_runs=10)


def test_falls_back_when_result_does_not_hold():
    """A candidate that only fails while searching must not be returned as verified."""
    seen = {}

    def run(case):
        key = case.key()
        seen[key] = seen.get(key, 0) + 1
        t = set(texts(case))
        return "a" in t and ("b" in t or seen[key] <= 3)

    result = shrink(user(*"abcd"), run, content=None)
    assert {"a", "b"} <= set(texts(result.case))
    assert result.verified and not result.complete


def test_async_runner_inside_and_outside_a_loop():
    import asyncio

    async def run(case):
        await asyncio.sleep(0)
        return "b" in texts(case)

    assert texts(shrink(user("a", "b"), run, deterministic=True).case) == ["b"]

    async def notebook():
        return shrink(user("a", "b"), run, deterministic=True)

    assert texts(asyncio.run(notebook()).case) == ["b"]


def test_raises_wrapper():
    @raises(KeyError)
    def run(case):
        if "b" in texts(case):
            raise KeyError("x")

    result = shrink(user("a", "b"), run, deterministic=True)
    assert (result.signature, texts(result.case)) == ("KeyError", ["b"])

    @raises(KeyError)
    async def arun(case):
        if "b" in texts(case):
            raise KeyError("x")

    assert texts(shrink(user("a", "b"), arun, deterministic=True).case) == ["b"]


def test_input_is_not_modified():
    messages = user("One. Two.", "b")
    before = json.dumps(messages)

    def run(case):
        found = any("Two." in t for t in texts(case))
        case.messages.clear()
        for m in case.messages:
            m["content"] = "changed"
        return found

    result = shrink(messages, run, deterministic=True)
    assert json.dumps(messages) == before and texts(result.case) == ["Two."]


# tool calls ---------------------------------------------------------------------
def openai_call(*ids):
    calls = [
        {"id": i, "type": "function", "function": {"name": "f", "arguments": json.dumps({"x": i})}}
        for i in ids
    ]
    results = [{"role": "tool", "tool_call_id": i, "content": f"result {i}"} for i in ids]
    return [{"role": "assistant", "content": None, "tool_calls": calls}, *results]


def anthropic_call(*ids):
    return [
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": i, "name": "f", "input": {"x": i}} for i in ids],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": i, "content": f"result {i}"} for i in ids
            ],
        },
    ]


def assert_paired(messages):
    text = json.dumps(messages)
    for m in messages:
        blocks = m["content"] if isinstance(m.get("content"), list) else []
        ids = [c["id"] for c in m.get("tool_calls") or []]
        ids += [b["id"] for b in blocks if b.get("type") == "tool_use"]
        assert m.get("tool_calls") != []
        for i in ids:
            assert f'"tool_call_id": "{i}"' in text or f'"tool_use_id": "{i}"' in text


@pytest.mark.parametrize("make", [openai_call, anthropic_call])
def test_calls_and_results_stay_together(make):
    messages = [*user("go"), *make("a", "b", "c"), *make("d"), *user("end")]

    def run(case):
        assert_paired(case.messages)  # an AssertionError would show up in result.errors
        return "result b" in json.dumps(case.messages)

    result = shrink(messages, run, deterministic=True)
    assert result.errors == {}
    small = json.dumps(result.case.messages)
    assert "result b" in small and len(result.case) == 2
    assert not any(f"result {x}" in small for x in "acd")


@pytest.mark.parametrize("make", [openai_call, anthropic_call])
def test_replay_tools(make):
    tools = Case.from_messages([*make("a"), *make("b")]).tools()
    assert tools("f", x="a") == "result a"
    assert tools("f", '{"x": "b"}') == "result b"
    assert tools.calls == [("f", {"x": "a"}), ("f", '{"x": "b"}')]
    with pytest.raises(MissingRecording):
        tools("f", x="zzz")


def test_replay_tools_repeats_in_order():
    call = openai_call("a")
    second = json.loads(json.dumps(openai_call("a")).replace("result a", "later"))
    second[0]["tool_calls"][0]["id"] = second[1]["tool_call_id"] = "a2"
    tools = Case.from_messages([*call, *second]).tools()
    assert [tools("f", x="a") for _ in range(3)] == ["result a", "later", "later"]
