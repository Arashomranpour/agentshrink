"""Reducers: ddmin over lists, and structure-aware shrinking of recorded text."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from typing import Any, TypeVar

T = TypeVar("T")
LEVELS = ("lines", "sentences", "words")


def ddmin(items: Sequence[T], test: Callable[[list[T]], bool]) -> list[T]:
    """Delta debugging (Zeller & Hildebrandt): a 1-minimal sublist that passes ``test``.

    1-minimal: removing any single remaining item makes the failure go away.
    The caller guarantees that the full list passes.
    """
    current = list(items)
    if not current:
        return current
    if test([]):
        return []
    n = 2
    while len(current) >= 2:
        n = min(n, len(current))
        for chunk in range(n):
            lo = chunk * len(current) // n
            hi = (chunk + 1) * len(current) // n
            rest = current[:lo] + current[hi:]
            if test(rest):
                current = rest
                n = max(n - 1, 2)
                break
        else:
            if n == len(current):
                break
            n *= 2
    return current


_SENTENCE = re.compile(r".+?(?:[.!?؟。]+(?=\s|$)\s*|$)", re.S)


def split(text: str, level: str) -> list[str]:
    """Pieces that join back to exactly the same text."""
    if level == "lines":
        return text.splitlines(keepends=True)
    if level == "sentences":
        return _SENTENCE.findall(text)
    return re.findall(r"\s*\S+\s*$|\s*\S+", text) or ([text] if text else [])


def _json_container(text: str) -> Any:
    if text.lstrip()[:1] not in ("{", "["):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def shrink_value(value: Any, test: Callable[[Any], bool], levels: Sequence[str]) -> Any:
    """Shrink text, lists and dicts. JSON inside a string stays valid JSON."""
    if isinstance(value, str):
        parsed = _json_container(value)
        if parsed is not None:
            small = shrink_value(parsed, lambda v: test(json.dumps(v, ensure_ascii=False)), levels)
            return value if small == parsed else json.dumps(small, ensure_ascii=False)
        for level in levels:
            pieces = split(value, level)
            if len(pieces) > 1 or level == levels[0]:
                value = "".join(ddmin(pieces, lambda p: test("".join(p))))
        return value
    if isinstance(value, list):
        items = ddmin(value, test)

        def test_item(i: int, v: Any) -> bool:
            return test([*items[:i], v, *items[i + 1 :]])

        for i in range(len(items)):
            items[i] = shrink_value(items[i], partial(test_item, i), levels)
        return items
    if isinstance(value, dict):
        kept = dict(ddmin(list(value.items()), lambda pairs: test(dict(pairs))))

        def test_field(k: Any, v: Any) -> bool:
            return test({**kept, k: v})

        for k in list(kept):
            kept[k] = shrink_value(kept[k], partial(test_field, k), levels)
        return kept
    return value


Path = tuple[Any, ...]


def text_paths(kind: str, data: dict[str, Any]) -> Iterator[Path]:
    """Where a step holds free text that is safe to shorten.

    Tool call arguments are left alone: they must keep matching the recording.
    """
    if kind in ("tool", "llm"):
        if data.get("output") is not None:
            yield ("output",)
        return
    yield from _content_paths(data.get("content"), ("content",))


def _content_paths(content: Any, path: Path) -> Iterator[Path]:
    if isinstance(content, str):
        yield path
    elif isinstance(content, list):
        for i, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str):
                yield (*path, i, "text")
            elif block.get("type") == "tool_result":
                yield from _content_paths(block.get("content"), (*path, i, "content"))


def get_path(data: Any, path: Path) -> Any:
    for key in path:
        data = data[key]
    return data


def set_path(data: Any, path: Path, value: Any) -> Any:
    """Copy of ``data`` with one nested value replaced."""
    if not path:
        return value
    clone = dict(data) if isinstance(data, dict) else list(data)
    clone[path[0]] = set_path(clone[path[0]], path[1:], value)
    return clone
