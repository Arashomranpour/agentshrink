"""Import runs recorded by AgentTrace (pip install agenttrace-mcp).

Reads its SQLite file directly, so AgentTrace does not need to be installed here.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .case import Case, Step

_TOOL_TYPES = ("tool", "retriever")
_SUPPORTED_SCHEMA = "1"


def default_db() -> Path:
    env = os.getenv("AGENTTRACE_DB")
    return Path(env).expanduser() if env else Path.home() / ".agenttrace" / "traces.db"


def load_agenttrace(trace_id: str | None = None, db: str | Path | None = None) -> Case:
    """Load one trace as a Case. Without an id: the newest failed run.

    The trace input becomes a pinned user message. Tool and retriever calls become
    "tool" steps and model calls become "llm" steps, in the order they started.
    AgentTrace masks secrets and cuts long values; ``case.meta["truncated"]`` counts
    the values that were cut.
    """
    path = Path(db).expanduser() if db else default_db()
    if not path.exists():
        raise FileNotFoundError(f"no AgentTrace database at {path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
        conn.row_factory = sqlite3.Row
        version = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if version is None or version["value"] != _SUPPORTED_SCHEMA:
            found = version["value"] if version else None
            raise ValueError(f"unsupported AgentTrace schema version {found!r}")
        tid = _resolve(conn, trace_id)
        rows = conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_ns, rowid", (tid,)
        ).fetchall()

    steps: list[Step] = []
    root = next((r for r in rows if r["parent_span_id"] is None), rows[0])
    is_leaf = root["span_type"] in (*_TOOL_TYPES, "llm")
    if root["input"] and not is_leaf:
        message = {"role": "user", "content": root["input"]}
        steps.append(Step("message", message, pinned=True))
    for row in rows:
        if row["span_type"] in _TOOL_TYPES:
            data = {"name": row["name"], "input": row["input"], "output": row["output"]}
            if row["status"] == "error":
                data["error"] = row["status_message"]
            steps.append(Step("tool", data))
        elif row["span_type"] == "llm":
            steps.append(Step("llm", {"name": row["name"], "output": row["output"]}))
    if not steps:
        raise ValueError(f"trace {tid} has no input, tool or model spans to shrink")
    cut = sum("... [truncated " in (r[c] or "") for r in rows for c in ("input", "output"))
    meta = {
        "source": "agenttrace",
        "trace_id": tid,
        "status": root["status"],
        "status_message": root["status_message"],
        "truncated": cut,
    }
    return Case(tuple(steps), name=f"{root['name']}_{tid[:8]}", meta=meta)


def _resolve(conn: sqlite3.Connection, trace_id: str | None) -> str:
    if trace_id is None:
        row = conn.execute(
            "SELECT trace_id FROM spans WHERE parent_span_id IS NULL AND status = 'error'"
            " ORDER BY start_ns DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise LookupError("no failed trace found; pass a trace id")
        return row["trace_id"]
    tid = trace_id.strip().lower()
    if len(tid) < 6 or not all(c in "0123456789abcdef" for c in tid):
        raise ValueError("a trace id is at least 6 hexadecimal characters")
    found = conn.execute(
        "SELECT DISTINCT trace_id FROM spans WHERE trace_id LIKE ? LIMIT 2", (tid + "%",)
    ).fetchall()
    if len(found) != 1:
        raise LookupError(f"{'no' if not found else 'more than one'} trace matches {trace_id!r}")
    return found[0]["trace_id"]
