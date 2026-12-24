"""The thing being shrunk: a recorded agent run as a list of removable steps."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .replay import ReplayTools

FORMAT_VERSION = 1
KINDS = ("message", "tool", "llm")


def canonical(value: Any) -> str:
    """Stable text form of a JSON-like value. JSON strings equal their parsed form."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)


@dataclass(frozen=True)
class Step:
    """One recorded step.

    kind "message": ``data`` is a chat message (OpenAI or Anthropic shape).
    kind "tool":    ``data`` is {"name", "input", "output"}, a recorded tool call.
    kind "llm":     ``data`` is {"name", "output"}, a recorded model answer.

    Steps with the same ``group`` are only ever removed together (a tool call and
    its result). A ``pinned`` step is never removed or edited.
    """

    kind: str
    data: dict[str, Any]
    group: str | None = None
    pinned: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown step kind {self.kind!r}; expected one of {KINDS}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "data": self.data}
        if self.group is not None:
            out["group"] = self.group
        if self.pinned:
            out["pinned"] = True
        return out


@dataclass(frozen=True)
class Case:
    """A recorded run. Immutable: every reduction makes a new Case."""

    steps: tuple[Step, ...]
    name: str = "case"
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    # construction -----------------------------------------------------------
    @classmethod
    def from_messages(
        cls,
        messages: Iterable[dict[str, Any]],
        *,
        name: str = "case",
        pin: Callable[[dict[str, Any]], bool] | None = None,
    ) -> Case:
        """Build a case from a chat history (OpenAI or Anthropic message shape).

        System and developer messages are pinned by default. Removing "never
        refund without approval" would make the failure trivial to reproduce and
        the result useless. Pass ``pin`` to choose yourself.
        """
        msgs = [copy.deepcopy(dict(m)) for m in messages]
        should_pin = pin or (lambda m: m.get("role") in ("system", "developer"))
        # A tool result belongs to the message that made the call.
        owner: dict[str, str] = {}
        groups: list[str | None] = []
        for i, msg in enumerate(msgs):
            calls, results = _call_ids(msg), _result_ids(msg)
            group = next((owner[r] for r in results if r in owner), None)
            if calls:
                group = group or f"calls-{i}"
                owner.update(dict.fromkeys(calls, group))
            groups.append(group)
        pinned = [bool(should_pin(m)) for m in msgs]
        # Pinning half of a call/result pair pins the pair.
        pinned_groups = {g for g, p in zip(groups, pinned, strict=True) if p and g}
        steps = tuple(
            Step("message", m, group=g, pinned=p or g in pinned_groups)
            for m, g, p in zip(msgs, groups, pinned, strict=True)
        )
        return cls(steps, name=name)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Case:
        version = raw.get("version")
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported case version {version!r} (expected {FORMAT_VERSION})")
        steps = tuple(
            Step(s["kind"], s["data"], s.get("group"), bool(s.get("pinned", False)))
            for s in raw["steps"]
        )
        return cls(steps, name=raw.get("name", "case"), meta=raw.get("meta", {}))

    @classmethod
    def load(cls, path: str | Path) -> Case:
        """Read a saved case, or a plain JSON list of chat messages."""
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return cls.from_messages(raw, name=p.name.split(".")[0])
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FORMAT_VERSION,
            "name": self.name,
            "meta": self.meta,
            "steps": [s.to_dict() for s in self.steps],
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=repr)
        p.write_text(text + "\n", encoding="utf-8")
        return p

    # views ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.steps)

    @property
    def chars(self) -> int:
        """Size of the recorded data, used to report how much text was removed."""
        return sum(len(json.dumps(s.data, ensure_ascii=False, default=repr)) for s in self.steps)

    def key(self) -> str:
        body = json.dumps(
            [[s.kind, s.data] for s in self.steps], sort_keys=True, ensure_ascii=False, default=repr
        )
        return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The case as chat messages, safe to mutate and send to a model.

        Recorded tool steps become an assistant tool call plus its result
        (OpenAI shape). Recorded model answers become assistant messages.
        """
        out: list[dict[str, Any]] = []
        for i, step in enumerate(self.steps):
            if step.kind == "message":
                out.append(copy.deepcopy(step.data))
            elif step.kind == "llm":
                out.append({"role": "assistant", "content": _text(step.data.get("output"))})
            else:
                call_id = f"call_{i}"
                fn = {
                    "name": step.data.get("name", "tool"),
                    "arguments": _text(step.data.get("input")),
                }
                call = {"id": call_id, "type": "function", "function": fn}
                out.append({"role": "assistant", "content": None, "tool_calls": [call]})
                result = _text(step.data.get("output"))
                out.append({"role": "tool", "tool_call_id": call_id, "content": result})
        return out

    def tools(self) -> ReplayTools:
        """Recorded tool results, to re-run an agent without touching real systems."""
        return ReplayTools.from_case(self)

    # reductions ---------------------------------------------------------------
    def removable_units(self) -> list[tuple[int, ...]]:
        """Step indexes that must be removed together, without the pinned ones."""
        units: dict[str, list[int]] = {}
        for i, step in enumerate(self.steps):
            if not step.pinned:
                units.setdefault(f"g:{step.group}" if step.group else f"s:{i}", []).append(i)
        return [tuple(u) for u in units.values()]

    def keep_units(self, units: Sequence[tuple[int, ...]]) -> Case:
        keep = {i for unit in units for i in unit}
        steps = tuple(s for i, s in enumerate(self.steps) if s.pinned or i in keep)
        return replace(self, steps=steps)

    def with_data(self, index: int, data: dict[str, Any]) -> Case:
        steps = list(self.steps)
        steps[index] = replace(steps[index], data=data)
        return replace(self, steps=tuple(steps))

    def parallel_calls(self) -> list[str]:
        """Ids of calls that were made next to other calls in the same message."""
        ids: list[str] = []
        for step in self.steps:
            if step.kind == "message" and not step.pinned:
                calls = _call_ids(step.data)
                if len(calls) > 1:
                    ids.extend(calls)
        return ids

    def without_call(self, call_id: str) -> Case:
        """Drop one tool call and its result, keeping its siblings."""
        steps: list[Step] = []
        for step in self.steps:
            if step.kind != "message" or step.pinned:
                steps.append(step)
                continue
            data = _drop_call(step.data, call_id)
            if data is not None:
                steps.append(step if data is step.data else replace(step, data=data))
        return replace(self, steps=tuple(steps))


# message shapes ---------------------------------------------------------------
def _blocks(msg: dict[str, Any]) -> list[dict[str, Any]]:
    content = msg.get("content")
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _call_ids(msg: dict[str, Any]) -> list[str]:
    ids = [c["id"] for c in msg.get("tool_calls") or [] if c.get("id")]
    ids += [b["id"] for b in _blocks(msg) if b.get("type") == "tool_use" and b.get("id")]
    return ids


def _result_ids(msg: dict[str, Any]) -> list[str]:
    ids = [msg["tool_call_id"]] if msg.get("tool_call_id") else []
    ids += [
        b["tool_use_id"]
        for b in _blocks(msg)
        if b.get("type") == "tool_result" and b.get("tool_use_id")
    ]
    return ids


def _drop_call(msg: dict[str, Any], call_id: str) -> dict[str, Any] | None:
    """The message without this call or result. None if nothing is left of it."""
    if msg.get("tool_call_id") == call_id:
        return None
    if any(c.get("id") == call_id for c in msg.get("tool_calls") or []):
        return {**msg, "tool_calls": [c for c in msg["tool_calls"] if c.get("id") != call_id]}
    if call_id in _call_ids(msg) or call_id in _result_ids(msg):
        content = [
            b
            for b in msg["content"]
            if not (isinstance(b, dict) and call_id in (b.get("id"), b.get("tool_use_id")))
        ]
        return {**msg, "content": content} if content else None
    return msg


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=repr)
