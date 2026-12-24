import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
from agenttrace import AgentTrace
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agentshrink import Case, NotReproducible, assert_fixed, export_pytest, load_agenttrace, shrink
from agentshrink.cli import main
from examples.refund_agent import recorded_run, run

RUNNER = """
def run(case):
    print("noise on stdout")
    return "boom" if any("BAD" in str(m["content"]) for m in case.messages) else None

def fixed(case):
    return None
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runner.py").write_text(RUNNER)
    msgs = [{"role": "user", "content": c} for c in ("one", "BAD", "three")]
    (tmp_path / "chat.json").write_text(json.dumps(msgs))
    return tmp_path


def test_save_and_load(tmp_path):
    case = recorded_run()
    loaded = Case.load(case.save(tmp_path / "x" / "c.json"))
    assert loaded == case and loaded.key() == case.key()
    with pytest.raises(ValueError, match="version"):
        Case.from_dict({"version": 99, "steps": []})


def test_demo_reduces_47_steps_to_4():
    result = shrink(recorded_run(), run)
    assert (len(result.original), len(result.case)) == (47, 4)
    assert result.complete and result.verified


def test_cli_and_exported_test(project, capsys):
    args = ["shrink", "chat.json", "--target", "runner.py:run", "--deterministic", "--pytest", "t"]
    assert main(args) == 0
    assert "3 steps -> 1 steps" in capsys.readouterr().out
    assert Case.load("chat.min.json").messages == [{"role": "user", "content": "BAD"}]
    pytest_cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "t"]
    failed = subprocess.run(pytest_cmd, capture_output=True, text=True)
    assert failed.returncode == 1 and "agent failed with 'boom'" in failed.stdout
    Path("runner.py").write_text(RUNNER.replace('return "boom"', "return None"))
    assert subprocess.run(pytest_cmd, capture_output=True).returncode == 0
    assert main(["show", "chat.min.json"]) == 0
    assert main(["shrink", "chat.json", "--target", "runner.py:fixed"]) == 2
    assert main(["show", "missing.json"]) == 2


@pytest.mark.parametrize("target", ["x", 'a:b"', "a\n:b", 'm"+x:run', "m:run;x", "C:\\a.py:run"])
def test_target_cannot_inject_code(tmp_path, target):
    with pytest.raises(ValueError, match="bad target"):
        export_pytest(recorded_run(), tmp_path, target)


def test_assert_fixed():
    case = Case.from_messages([{"role": "user", "content": "x"}])
    assert_fixed(case, lambda c: None, runs=3)
    with pytest.raises(AssertionError, match="run 1 of 3"):
        assert_fixed(case, lambda c: True, runs=3)


@pytest.fixture
def trace_db(tmp_path):
    db = tmp_path / "traces.db"
    tracer = AgentTrace("shop", store=str(db))
    with pytest.raises(RuntimeError):
        with tracer.trace("sales run", input="Analyse sales"):
            for i in range(6):
                with tracer.tool("lookup", input={"id": i}) as tool:
                    tool.set_output({"id": i, "value": None if i == 3 else i})
            with tracer.llm("plan", model="m") as llm:
                llm.set_output("I will add the values")
            raise RuntimeError("cannot add None")
    tracer.shutdown()
    return db


def test_real_agenttrace_recording(trace_db):
    case = load_agenttrace(db=trace_db)
    assert [s.kind for s in case.steps] == ["message", *["tool"] * 6, "llm"]
    assert case.meta["status"] == "error" and case.meta["truncated"] == 0
    assert case.tools()("lookup", id=2) == '{"id": 2, "value": 2}'

    def replay(c):
        rows = [json.loads(s.data["output"]) for s in c.steps if s.kind == "tool"]
        return any("value" in r and r["value"] is None for r in rows)

    result = shrink(case, replay, deterministic=True)
    assert [s.data.get("output") for s in result.case.steps] == [None, '{"value": null}']
    assert load_agenttrace(case.meta["trace_id"][:8], trace_db) == case
    with pytest.raises(LookupError):
        load_agenttrace("abcdef123", trace_db)
    with pytest.raises(ValueError):
        load_agenttrace("%%%%%%", trace_db)
    with pytest.raises(FileNotFoundError):
        load_agenttrace(db=trace_db.with_name("no.db"))


def test_agenttrace_never_failed(trace_db):
    with pytest.raises(NotReproducible):
        shrink(load_agenttrace(db=trace_db), lambda c: False)


def test_mcp_server_end_to_end(project, trace_db):
    """Talks to the real server process over stdio."""

    async def session():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "agentshrink", "mcp", "--root", str(project), "--target", "runner.py:run"],
            env={"AGENTTRACE_DB": str(trace_db)},
            cwd=str(project.parent),
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {t.name for t in (await client.list_tools()).tools}
            assert tools == {"import_trace", "inspect_case", "shrink_case", "export_test"}

            async def call(name, **args):
                return json.loads((await client.call_tool(name, args)).content[0].text)

            imported = await call("import_trace", output_path="run.json")
            assert imported["ok"] and imported["steps"] == 8
            small = await call("shrink_case", path="chat.json", output_path="min.json")
            assert small["ok"] and small["steps_after"] == 1 and small["verified"]
            assert (await call("inspect_case", path="min.json"))["count"] == 1
            assert (await call("export_test", path="min.json"))["saved"] == "tests/test_chat.py"
            again = await call("export_test", path="min.json")
            assert "already exists" in again["error"]
            for bad in ("../secret.json", "/etc/passwd"):
                assert not (await call("inspect_case", path=bad))["ok"]
            clash = await call("shrink_case", path="chat.json", output_path="chat.json")
            assert "already exists" in clash["error"]

    asyncio.run(session())


def test_mcp_needs_a_target(project):
    from agentshrink.mcp_server import build

    content = asyncio.run(
        build(project).call_tool("shrink_case", {"path": "chat.json", "output_path": "o.json"})
    )
    assert "no runner configured" in str(content)
