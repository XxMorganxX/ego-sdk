"""Logging for the engine: what a host routes, and what a shipped command sets up.

**Library code never prints.** Every module of the engine logs through a logger named
after itself (`logging.getLogger(__name__)`), so each package is one root a host can
route and set levels under: `kb_core`, `kb_retrieval`, `kb_connectors`, `kb_mcp`, `ego_os`
and `dashboard`. The roots are stable; the names below them follow the modules and are
not. A module that is also started with `python -m` names its logger with its dotted path
written out, because its `__name__` is `"__main__"` there.

**Importing the engine installs nothing.** No handler, not a `NullHandler` either, and no
level: a host that configures nothing still sees WARNING and above on stderr through
Python's last-resort handler, and a host that configures logging gets every record under
the loggers it chose:

    logging.getLogger("kb_core").addHandler(my_handler)
    logging.getLogger("kb_core").setLevel(logging.INFO)
    logging.getLogger("kb_core.sync").setLevel(logging.DEBUG)

`JsonFormatter` is for a host that wants one JSON object per line from its own handler.

**A shipped command calls `configure_entry_point()`** first thing in its `main()`. With
neither variable below set, it changes nothing it does not own: each logger named in
`LEGACY_STREAMS` (the modules whose lines were printed before they were logged) gets one
handler that writes the message and a newline to the stream that line always went to, and
is set to INFO with `propagate` off. The root logger and the package roots are not
touched, so every other logger keeps the route it has in that command (the last-resort
handler in a daemon, the root handler the MCP library installs in `kb-mcp`, the gateway's
own format). The stream is looked up when a record is written, so a redirect of
`sys.stdout` or `sys.stderr` is honoured, as it was by `print`.

Two environment variables change that, in every shipped command:

- `KB_LOG_FORMAT`: `text` (the default) or `json`. With `json` no line is written in the
  old shape: each package root gets one handler that writes a `JsonFormatter` line to
  stderr, with `propagate` off, at INFO unless `KB_LOG_LEVEL` says otherwise. Nothing the
  engine logs goes to stdout. A command's own answer (a listing, a result, a usage or
  refusal line) is not a log record and is printed as before.
- `KB_LOG_LEVEL`: `LEVEL`, or a comma-separated list of `logger=LEVEL`, or both (one
  `LEVEL` at most). A level is one of `LEVELS`; a logger is a package root or a name
  under one. In text mode this keeps the old lines where they are and adds one plain
  handler (the message only, on stderr) on each package root, with `propagate` off, so
  that a level asked for is a level seen, once: the roots are at the bare level when one
  is given and at WARNING otherwise, a bare level also replaces INFO on the
  `LEGACY_STREAMS` loggers, and each `logger=LEVEL` sets that logger and every
  `LEGACY_STREAMS` logger under it (the nearest pair wins). The cost: a record
  that used to reach a handler on the root logger (the gateway's, with its time, name and
  level; the MCP library's) is written by the plain handler instead, as its message only.

A value that cannot be read ends the command with one line that names the variable and
never repeats the value, and exit status 1.

Standard library only: every command imports this module, including the ones that must
not load the database driver.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from collections.abc import Mapping
from datetime import datetime, timezone

ENV_FORMAT = "KB_LOG_FORMAT"
ENV_LEVEL = "KB_LOG_LEVEL"

FORMATS = ("text", "json")
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

# The two variables a shipped command reads, with the values each takes and what an unset
# one means. The public-surface test holds this table to the README and the changelog.
ENVIRONMENT: dict[str, dict[str, object]] = {
    ENV_FORMAT: {"values": FORMATS, "default": "text"},
    ENV_LEVEL: {"values": LEVELS, "default": None},
}

# One root per package of the engine. Stable: a host may name them.
ENGINE_ROOTS = ("kb_core", "kb_retrieval", "kb_connectors", "kb_mcp", "ego_os", "dashboard")

# The loggers whose records were lines printed by the commands, with the stream each line
# went to. This table is closed: a line added since is an ordinary log record, at WARNING
# or above or at DEBUG, and is not listed here.
LEGACY_STREAMS: dict[str, str] = {
    "kb_core.engine": "stderr",
    "kb_core.knowledge_base": "stderr",
    "kb_core.embedder": "stderr",
    "kb_core.policy": "stderr",
    "kb_core.tenants": "stderr",
    "kb_core.backup": "stderr",
    "kb_core.ingest.daemon": "stdout",
    "kb_core.analysis.daemon": "stdout",
    "kb_core.analysis.reanalysis": "stdout",
    "kb_core.consolidate_daemon": "stdout",
    "kb_core.entity_resolve_daemon": "stdout",
    "kb_core.ingest.enrichment": "stdout",
    "kb_core.inference_routing": "stdout",
    "kb_core.inference_limits": "stdout",
}


class JsonFormatter(logging.Formatter):
    """One JSON object per record, on one line, with a fixed set of keys:

    - `time`: when the record was made, UTC, ISO-8601 with milliseconds.
    - `level`: the level's name.
    - `logger`: the logger's name.
    - `message`: the record's message, with its arguments merged in.
    - `exc`: the traceback as text. Present only for a record that carries an exception.

    Nothing else is written: a field passed with `extra=` and the record's other
    attributes are never read, so what a line can hold is what the message holds."""

    def __init__(self) -> None:
        super().__init__()

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, timezone.utc)
                            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            line["exc"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False)


class _LegacyHandler(logging.Handler):
    """Writes what `print` wrote: the message and a newline on the stream the line always
    went to, flushed, and the traceback, when the record carries one, on stderr."""

    def __init__(self, stream: str) -> None:
        super().__init__()
        self._stream = stream

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stream = getattr(sys, self._stream)
            stream.write(record.getMessage() + "\n")
            stream.flush()
            if record.exc_info:
                traceback.print_exception(*record.exc_info, file=sys.stderr)
        except Exception:
            self.handleError(record)


class _StderrHandler(logging.Handler):
    """Writes the formatted record and a newline to whatever `sys.stderr` is when the
    record is written."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stream = sys.stderr
            stream.write(self.format(record) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)


# What the last call changed, so that the next one starts from where the first began:
# (logger, the level and the propagate flag it had, the handler it was given if any).
_applied: list[tuple[logging.Logger, int, bool, logging.Handler | None]] = []


def _undo() -> None:
    while _applied:
        logger, level, propagate, handler = _applied.pop()
        if handler is not None:
            logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


def _attach(name: str, handler: logging.Handler, level: int) -> None:
    logger = logging.getLogger(name)
    _applied.append((logger, logger.level, logger.propagate, handler))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False


def _set_level(name: str, level: int) -> None:
    logger = logging.getLogger(name)
    _applied.append((logger, logger.level, logger.propagate, None))
    logger.setLevel(level)


def _is_engine_logger(name: str) -> bool:
    return any(name == root or name.startswith(root + ".") for root in ENGINE_ROOTS)


def _legacy_level(name: str, bare: int | None, pairs: dict[str, int]) -> int:
    """The level of a `LEGACY_STREAMS` logger: the pair that names it or, failing that, the
    pair on the nearest package or module above it (so `kb_core=WARNING` quiets every
    legacy line under `kb_core`), then the bare level, then INFO."""
    covering = [p for p in pairs if name == p or name.startswith(p + ".")]
    if covering:
        return pairs[max(covering, key=len)]
    return bare if bare is not None else logging.INFO


def _format(env: Mapping[str, str]) -> str:
    value = env.get(ENV_FORMAT, "").strip().lower() or "text"
    if value not in FORMATS:
        raise SystemExit(f"{ENV_FORMAT} must be {' or '.join(FORMATS)}")
    return value


def _levels(env: Mapping[str, str]) -> tuple[int | None, dict[str, int]] | None:
    """(the bare level or None, {logger: level}) from KB_LOG_LEVEL; None when it is unset."""
    raw = env.get(ENV_LEVEL, "").strip()
    if not raw:
        return None
    refusal = (f"{ENV_LEVEL} must be a level ({', '.join(LEVELS)}), or a comma-separated "
               f"list of logger=LEVEL whose loggers are under {', '.join(ENGINE_ROOTS)}; "
               "at most one level stands without a logger")
    bare: int | None = None
    pairs: dict[str, int] = {}
    for item in raw.split(","):
        name, equals, level = item.strip().rpartition("=")
        level = level.strip().upper()
        if level not in LEVELS:
            raise SystemExit(refusal)
        number = getattr(logging, level)
        if not equals:
            if bare is not None:
                raise SystemExit(refusal)
            bare = number
        elif _is_engine_logger(name.strip()):
            pairs[name.strip()] = number
        else:
            raise SystemExit(refusal)
    return bare, pairs


def configure_entry_point(env: Mapping[str, str] | None = None) -> None:
    """Set up logging for a shipped command, from `KB_LOG_FORMAT` and `KB_LOG_LEVEL` in
    `env` (the process environment when None). See the module docstring for what each
    setting does. Called a second time it replaces what the first call set up, so a
    command that hands over to another command's `main()` writes each line once."""
    env = os.environ if env is None else env
    form = _format(env)
    levels = _levels(env)
    bare, pairs = levels if levels is not None else (None, {})
    _undo()
    if form == "json":
        for root in ENGINE_ROOTS:
            handler = _StderrHandler()
            handler.setFormatter(JsonFormatter())
            _attach(root, handler, bare if bare is not None else logging.INFO)
    else:
        for name, stream in LEGACY_STREAMS.items():
            _attach(name, _LegacyHandler(stream), _legacy_level(name, bare, pairs))
        if levels is not None:
            for root in ENGINE_ROOTS:
                handler = _StderrHandler()
                handler.setFormatter(logging.Formatter("%(message)s"))
                _attach(root, handler, bare if bare is not None else logging.WARNING)
    for name, level in pairs.items():
        _set_level(name, level)
