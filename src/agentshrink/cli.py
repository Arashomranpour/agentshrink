"""Command line: agentshrink shrink | import | show | mcp"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .agenttrace import load_agenttrace
from .case import Case
from .engine import shrink
from .export import load_target
from .oracle import NotReproducible, RunnerError
from .reduce import LEVELS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentshrink",
        description="Turn a long failing agent run into the shortest one that still fails.",
    )
    parser.add_argument("--version", action="version", version=f"agentshrink {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("shrink", help="shrink a failing case")
    p.add_argument("case", help="case file, or a JSON list of chat messages")
    p.add_argument("--target", required=True, help="runner, as module:function or file.py:function")
    p.add_argument("-o", "--output", help="where to save the minimal case")
    p.add_argument("--pytest", metavar="DIR", help="also write a regression test here")
    p.add_argument("--signature", help="which failure to keep (default: the most common)")
    p.add_argument("--deterministic", action="store_true", help="one replay per candidate")
    p.add_argument("--content", choices=[*LEVELS, "none"], default="sentences")
    p.add_argument("--max-runs", type=int, default=1000)
    p.add_argument("--max-seconds", type=float)
    p.add_argument("--max-cost", type=float)
    p.add_argument("--quiet", action="store_true", help="no progress lines")

    p = sub.add_parser("import", help="import a run recorded by AgentTrace")
    p.add_argument("trace_id", nargs="?", help="trace id or prefix (default: newest failed run)")
    p.add_argument("--db", help="AgentTrace database (default: $AGENTTRACE_DB or ~/.agenttrace)")
    p.add_argument("-o", "--output", required=True)

    p = sub.add_parser("show", help="print the steps of a case")
    p.add_argument("case")

    p = sub.add_parser("mcp", help="run the MCP server (stdio)")
    p.add_argument("--root", help="only read and write files here (default: current folder)")
    p.add_argument("--target", help="the runner that shrink_case may execute")
    return parser


def describe(case: Case, width: int = 100) -> list[str]:
    lines = []
    for i, step in enumerate(case.steps):
        d = step.data
        if step.kind == "tool":
            text = f"tool {d.get('name')}({d.get('input')}) -> {d.get('output')}"
        elif step.kind == "llm":
            text = f"llm {d.get('name')} -> {d.get('output')}"
        else:
            body = d.get("content") or ""
            calls = [
                f"{c.get('function', {}).get('name')}({c.get('function', {}).get('arguments')})"
                for c in d.get("tool_calls") or []
            ]
            text = f"{d.get('role')}: {body}{' calls ' + ', '.join(calls) if calls else ''}"
        text = " ".join(text.split())
        text = text if len(text) <= width else text[: width - 3] + "..."
        lines.append(f"{i:>3}{'*' if step.pinned else ' '} {text}")
    return lines


def _shrink(args: argparse.Namespace) -> int:
    case = Case.load(args.case)
    last = len(case)

    def progress(smaller: Case, runs: int) -> None:
        nonlocal last
        if len(smaller) != last:
            last = len(smaller)
            print(f"  {last} steps left after {runs} replays", file=sys.stderr)

    result = shrink(
        case,
        load_target(args.target),
        signature=args.signature,
        deterministic=args.deterministic,
        content=None if args.content == "none" else args.content,
        max_runs=args.max_runs,
        max_seconds=args.max_seconds,
        max_cost=args.max_cost,
        on_progress=None if args.quiet else progress,
    )
    source = Path(args.case)
    saved = result.save(args.output or source.with_name(f"{source.name.split('.')[0]}.min.json"))
    print(result.summary())
    print("\n".join(["", *describe(result.case), "", f"saved {saved}"]))
    if args.pytest:
        print(f"saved {result.export_pytest(args.pytest, args.target)}")
    return 0 if result.verified else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may not be UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    if args.command == "mcp":
        from .mcp_server import serve

        serve(args.root, args.target)
        return 0
    try:
        if args.command == "shrink":
            return _shrink(args)
        if args.command == "import":
            case = load_agenttrace(args.trace_id, args.db)
            print(f"saved {case.save(args.output)} ({len(case)} steps)")
            if case.meta.get("truncated"):
                print(
                    f"NOTE: AgentTrace had cut {case.meta['truncated']} long value(s)",
                    file=sys.stderr,
                )
            return 0
        print("\n".join(describe(Case.load(args.case))))
        return 0
    except (NotReproducible, RunnerError, LookupError, ValueError, OSError, ImportError) as exc:
        print(f"agentshrink: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
