"""Serve recorded tool results, so replays are repeatable and touch nothing real."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .case import Case


class MissingRecording(LookupError):
    """The agent made a call that is not in the (reduced) recording."""


class ReplayTools:
    """Looks tool results up by name and arguments.

    Repeated identical calls get their recorded results in order, then the last
    one again. An unknown call raises MissingRecording, which agentshrink counts
    as "did not reproduce". A real tool is never called.
    """

    def __init__(self, records: list[tuple[str, Any, Any]]) -> None:
        from .case import canonical

        self._canonical = canonical
        self._results: dict[tuple[str, str], list[Any]] = {}
        self._used: dict[tuple[str, str], int] = {}
        self.calls: list[tuple[str, Any]] = []
        for name, args, output in records:
            self._results.setdefault((name, canonical(args)), []).append(output)

    @classmethod
    def from_case(cls, case: Case) -> ReplayTools:
        records: list[tuple[str, Any, Any]] = []
        pending: dict[str, tuple[str, Any]] = {}
        for step in case.steps:
            data = step.data
            if step.kind == "tool":
                records.append((data.get("name", "tool"), data.get("input"), data.get("output")))
                continue
            if step.kind != "message":
                continue
            for call in data.get("tool_calls") or []:
                fn = call.get("function", {})
                pending[call.get("id", "")] = (fn.get("name", ""), fn.get("arguments", "{}"))
            if data.get("tool_call_id") in pending:
                name, args = pending[data["tool_call_id"]]
                records.append((name, args, data.get("content")))
            content = data.get("content")
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    pending[block.get("id", "")] = (block.get("name", ""), block.get("input", {}))
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in pending:
                    name, args = pending[block["tool_use_id"]]
                    records.append((name, args, block.get("content")))
        return cls(records)

    def __call__(self, name: str, arguments: Any = None, /, **kwargs: Any) -> Any:
        """``tools("search", {"q": "x"})`` or ``tools("search", q="x")``."""
        args = kwargs if arguments is None else arguments
        self.calls.append((name, args))
        key = (name, self._canonical(args))
        results = self._results.get(key)
        if not results:
            raise MissingRecording(f"no recorded result for {name}({key[1]})")
        used = self._used.get(key, 0)
        self._used[key] = used + 1
        return results[min(used, len(results) - 1)]
