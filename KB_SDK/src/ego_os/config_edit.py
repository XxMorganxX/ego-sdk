"""Edits of a TOML file a person wrote: one key at a time, every other byte kept.

`kb init --update` changes a few keys of a `kb.toml` that holds tables, comments and an
order that are not its own. The standard library reads TOML and does not write it, so the
edits here are made on the text, line by line, by a deliberately small set of patterns,
and **no edit is trusted**: the text before and after is parsed, and an edit counts only
when the new data is the old data with exactly the intended change. That is also how the
right line is found. Every line that could be the one is tried in turn, and a line that
belongs to another table, or that only looks like a table inside a multi-line string,
changes something else and is passed over.

What the patterns do not cover (an inline table, a dotted key, a value over several
lines) is not guessed at: `CannotEdit` says what to set by hand.
"""
from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from typing import Any

# A value that begins and ends on one line and holds no other table.
_VALUE = r""""(?:[^"\\]|\\.)*"|'[^']*'|\{[^{}#]*\}|[^\s#"'{\[]+"""
_TAIL = r"\s*(?:#.*)?"

# Where a value is: table and key names, and the index of an entry of a `[[table]]`.
Path = tuple[str | int, ...]


class CannotEdit(Exception):
    """The file's layout is not one these edits handle. The text names what to set by
    hand, and holds nothing of the file but a source's name."""


def set_key(text: str, path: Path, written: str) -> str:
    """`text` with the key at `path` set to `written`, a value as TOML spells it.

    A key that is there has its value replaced, and what follows on its line (a comment)
    stays. A key that is not there becomes the first line of its table, and a table that
    is not there is added at the end. Raises `CannotEdit`."""
    old = tomllib.loads(text)
    value = tomllib.loads(f"value = {written}")["value"]
    table, key = path[:-1], str(path[-1])
    holder = _at(old, table)
    if holder is None and len(table) == 1:
        return append(text, f"[{table[0]}]\n{key} = {written}\n")
    if holder is not None:
        lines = text.split("\n")
        there = key in holder
        candidates = (_replaced(lines, key, written) if there
                      else _inserted(lines, table, f"{key} = {written}"))
        wanted = _with(old, path, value)
        for candidate in candidates:
            if _parsed(candidate) == wanted:
                return candidate
    raise CannotEdit(f"{_place(old, table)}, set {key} = {written}")


def append(text: str, block: str) -> str:
    """`text` with the tables of `block` added at the end, after an empty line. Each is a
    table the file does not have, or another entry of a `[[table]]`. Raises
    `CannotEdit`."""
    old, added = tomllib.loads(text), tomllib.loads(block)
    end = "\r\n" if "\r\n" in text else "\n"
    before = text if not text or text.endswith("\n") else text + end
    gap = end if before and not before.endswith(("\n\n", "\n\r\n")) else ""
    new = before + gap + block.replace("\n", end)
    wanted = {**old, **{name: [*old.get(name, []), *value] if isinstance(value, list) else value
                        for name, value in added.items()}}
    if any(name in old and not isinstance(added[name], list) for name in added) or (
            _parsed(new) != wanted):
        raise CannotEdit("add " + " ".join(line for line in block.splitlines() if line))
    return new


def _parsed(text: str) -> dict[str, Any] | None:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None


def _at(data: Any, path: Path) -> Any:
    """What is at `path`, or None when there is nothing."""
    for step in path:
        try:
            data = data[step]
        except (KeyError, IndexError, TypeError):
            return None
    return data


def _with(data: Any, path: Path, value: Any) -> Any:
    """`data` with the one value at `path` changed, and `data` itself left alone."""
    if not path:
        return value
    step, rest = path[0], path[1:]
    if isinstance(data, list):
        return [_with(item, rest, value) if n == step else item for n, item in enumerate(data)]
    return {**data, step: _with(data.get(step), rest, value)}


def _spelt(name: str) -> str:
    """A pattern for a key's name, bare or in quotes."""
    name = re.escape(name)
    return f"""(?:{name}|"{name}"|'{name}')"""


def _replaced(lines: list[str], key: str, written: str) -> Iterable[str]:
    """The text once for every line that gives `key` a one-line value, with that value
    replaced there."""
    pattern = re.compile(rf"(\s*{_spelt(key)}\s*=\s*)(?:{_VALUE})({_TAIL})")
    for n, line in enumerate(lines):
        found = pattern.fullmatch(line)
        if found:
            yield "\n".join([*lines[:n], found[1] + written + found[2], *lines[n + 1:]])


def _inserted(lines: list[str], table: Path, line: str) -> Iterable[str]:
    """The text once for every header `table` could be under, with `line` after it."""
    dotted = r"\s*\.\s*".join(_spelt(step) for step in table if isinstance(step, str))
    entry = isinstance(table[-1], int)
    opened, closed = (r"\[\[", r"\]\]") if entry else (r"\[", r"\]")
    pattern = re.compile(rf"\s*{opened}\s*{dotted}\s*{closed}{_TAIL}")
    for n, header in enumerate(lines):
        if pattern.fullmatch(header):
            if n == len(lines) - 1:             # the last line, with nothing after it
                end = "\r" if any(other.endswith("\r") for other in lines) else ""
                yield "\n".join([*lines[:n], header + end, line + end, ""])
            else:
                end = "\r" if header.endswith("\r") else ""
                yield "\n".join([*lines[:n + 1], line + end, *lines[n + 1:]])


def _place(data: dict[str, Any], table: Path) -> str:
    """Where a person finds `table` in the file, in words."""
    names = [step for step in table if isinstance(step, str)]
    entry = next((n for n, step in enumerate(table) if isinstance(step, int)), None)
    if entry is None:
        return f"under [{'.'.join(names)}]"
    name = _at(data, (*table[:entry + 1], "name"))
    header = f"[[{names[0]}]]" if len(names) == 1 else f"[{'.'.join(names)}]"
    return f"under {header} of the {names[0]} named {name}"
