"""`kb_core.logs`: what a shipped command's logging writes, and what importing the
engine leaves alone.

The lines a command writes by default are held byte for byte by the output goldens
(`test_entry_point_output.py`). Here is everything about the module that those cannot
show: the two variables, a second call, a redirect, a host that configures logging
itself, and an interpreter that only imports the engine.
"""
from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout

import pytest

from kb_core import logs

STDERR_LOGGER = "kb_core.policy"            # its lines were always printed on stderr
STDOUT_LOGGER = "kb_core.ingest.daemon"     # and this one's on stdout
PLAIN_LOGGER = "kb_core.db"                 # never printed: not in LEGACY_STREAMS


def _state(name: str | None) -> tuple:
    logger = logging.getLogger(name)
    return (list(logger.handlers), logger.level, logger.propagate)


def _isolated(code: str, **env: str) -> subprocess.CompletedProcess:
    """`code` in an interpreter of its own, with nothing of this process's logging and
    none of its `KB_LOG_*` variables but those given."""
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", **env}, timeout=120)


# ---- the tables ---------------------------------------------------------------------------

def test_the_tables_name_loggers_of_the_engine():
    assert logs.ENGINE_ROOTS == ("kb_core", "kb_retrieval", "kb_connectors", "kb_mcp",
                                 "ego_os", "dashboard")
    assert set(logs.LEGACY_STREAMS.values()) == {"stdout", "stderr"}
    assert all(name.startswith("kb_core.") for name in logs.LEGACY_STREAMS)
    assert PLAIN_LOGGER not in logs.LEGACY_STREAMS
    assert logs.LEGACY_STREAMS[STDERR_LOGGER] == "stderr"
    assert logs.LEGACY_STREAMS[STDOUT_LOGGER] == "stdout"
    assert logs.ENVIRONMENT == {
        "KB_LOG_FORMAT": {"values": ("text", "json"), "default": "text"},
        "KB_LOG_LEVEL": {"values": ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
                         "default": None},
    }


# ---- with neither variable set ------------------------------------------------------------

def test_by_default_a_line_is_its_message_on_the_stream_it_always_went_to(capsys):
    logs.configure_entry_point(env={})
    logging.getLogger(STDERR_LOGGER).info("policy: shipped defaults (no policy.toml)")
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] scheduler up — 3 jobs")
    logging.getLogger(STDOUT_LOGGER).warning("[ingestd] WARNING: a lane failed")
    logging.getLogger(STDERR_LOGGER).debug("not shown: the level is INFO")
    captured = capsys.readouterr()
    assert captured.err == "policy: shipped defaults (no policy.toml)\n"
    assert captured.out == "[ingestd] scheduler up — 3 jobs\n[ingestd] WARNING: a lane failed\n"


def test_by_default_a_message_is_never_formatted_a_second_time(capsys):
    """The text is passed whole. A `%` in it is not a placeholder, and nothing is added."""
    logs.configure_entry_point(env={})
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] 50% of %s done")
    assert capsys.readouterr().out == "[ingestd] 50% of %s done\n"


def test_by_default_the_stream_is_the_one_in_place_when_the_record_is_written(capsys):
    """A command that redirects a stream around a call (`kb-mcp` does, to keep its
    protocol stream clean) redirects these lines with it, as it redirected `print`."""
    logs.configure_entry_point(env={})
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        logging.getLogger(STDOUT_LOGGER).info("to stdout")
        logging.getLogger(STDERR_LOGGER).info("to stderr")
    assert (out.getvalue(), err.getvalue()) == ("to stdout\n", "to stderr\n")
    with redirect_stdout(sys.stderr):
        logging.getLogger(STDOUT_LOGGER).info("moved")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "moved\n")


def test_a_second_call_does_not_write_a_line_twice(capsys):
    """`kb serve` and `kb sync` hand over to another command's `main()`, which configures
    again."""
    logs.configure_entry_point(env={})
    logs.configure_entry_point(env={})
    logs.configure_entry_point(env={})
    logging.getLogger(STDERR_LOGGER).info("once")
    logging.getLogger(STDOUT_LOGGER).info("once too")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("once too\n", "once\n")
    for name in logs.LEGACY_STREAMS:
        assert len(logging.getLogger(name).handlers) == 1, name


def test_a_later_call_replaces_what_the_earlier_one_set_up(capsys):
    logs.configure_entry_point(env={"KB_LOG_FORMAT": "json", "KB_LOG_LEVEL": "kb_core.db=DEBUG"})
    logs.configure_entry_point(env={})
    assert logging.getLogger("kb_core").handlers == []
    assert logging.getLogger("kb_core").propagate is True
    assert logging.getLogger(PLAIN_LOGGER).level == logging.NOTSET
    logging.getLogger(STDERR_LOGGER).info("text again")
    assert capsys.readouterr().err == "text again\n"


def test_by_default_a_traceback_follows_the_message_on_stderr(capsys):
    logs.configure_entry_point(env={})
    for name in (STDOUT_LOGGER, STDERR_LOGGER):
        try:
            raise RuntimeError("the lane fell over")
        except RuntimeError:
            logging.getLogger(name).warning("[lane] failed, carrying on", exc_info=True)
        captured = capsys.readouterr()
        trace = captured.err
        if name == STDOUT_LOGGER:
            assert captured.out == "[lane] failed, carrying on\n"
        else:
            assert captured.out == ""
            first, _, trace = captured.err.partition("\n")
            assert first == "[lane] failed, carrying on"
        assert trace.startswith("Traceback (most recent call last):\n")
        assert trace.endswith("RuntimeError: the lane fell over\n")


def test_by_default_the_root_logger_and_the_package_roots_are_not_touched():
    """What is not one of the old lines keeps the route it has in that command: the
    last-resort handler, or whatever the command or a library gave the root logger."""
    watched = (None, *logs.ENGINE_ROOTS, PLAIN_LOGGER)
    before = {name: _state(name) for name in watched}
    logs.configure_entry_point(env={})
    assert {name: _state(name) for name in watched} == before
    for name in logs.LEGACY_STREAMS:
        logger = logging.getLogger(name)
        assert (logger.level, logger.propagate) == (logging.INFO, False), name
    # An unset variable and an empty one are the same thing.
    logs.configure_entry_point(env={"KB_LOG_FORMAT": "", "KB_LOG_LEVEL": " "})
    assert {name: _state(name) for name in watched} == before


def test_by_default_a_warning_that_was_never_a_printed_line_goes_where_it_went(capsys, caplog):
    """A logger outside the table propagates as before: here, to the handlers this test
    run has on the root logger, and in a daemon to the last-resort handler."""
    logs.configure_entry_point(env={})
    logging.getLogger(PLAIN_LOGGER).warning("pool is slow")
    assert [(r.name, r.getMessage()) for r in caplog.records] == [(PLAIN_LOGGER, "pool is slow")]
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_the_environment_is_read_when_no_mapping_is_given(monkeypatch, capsys):
    monkeypatch.setenv("KB_LOG_FORMAT", "json")
    monkeypatch.delenv("KB_LOG_LEVEL", raising=False)
    logs.configure_entry_point()
    logging.getLogger(STDERR_LOGGER).info("from the environment")
    assert json.loads(capsys.readouterr().err)["message"] == "from the environment"


# ---- KB_LOG_FORMAT=json -------------------------------------------------------------------

def test_json_is_one_object_a_line_on_stderr_and_nothing_on_stdout(capsys):
    logs.configure_entry_point(env={"KB_LOG_FORMAT": "json"})
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] scheduler up — 3 jobs")
    logging.getLogger(STDERR_LOGGER).info("policy: %s", "shipped defaults")
    logging.getLogger(PLAIN_LOGGER).warning("pool is slow", extra={"dsn": "never written"})
    logging.getLogger("kb_retrieval.hybrid").error("a line\nof two")
    logging.getLogger(PLAIN_LOGGER).debug("not shown: the level is INFO")
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 4
    records = [json.loads(line) for line in lines]
    for record in records:
        assert list(record) == ["time", "level", "logger", "message"]
        assert record["time"].endswith("+00:00") and len(record["time"]) == 29, record["time"]
    assert [(r["level"], r["logger"], r["message"]) for r in records] == [
        ("INFO", STDOUT_LOGGER, "[ingestd] scheduler up — 3 jobs"),
        ("INFO", STDERR_LOGGER, "policy: shipped defaults"),
        ("WARNING", PLAIN_LOGGER, "pool is slow"),
        ("ERROR", "kb_retrieval.hybrid", "a line\nof two"),
    ]
    assert "never written" not in captured.err


def test_json_carries_a_traceback_in_the_record_and_writes_none_beside_it(capsys):
    logs.configure_entry_point(env={"KB_LOG_FORMAT": "JSON"})
    try:
        raise RuntimeError("the lane fell over")
    except RuntimeError:
        logging.getLogger(STDOUT_LOGGER).warning("[lane] failed", exc_info=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = captured.err.splitlines()
    record = json.loads(line)
    assert list(record) == ["time", "level", "logger", "message", "exc"]
    assert record["exc"].startswith("Traceback (most recent call last):\n")
    assert record["exc"].endswith("RuntimeError: the lane fell over")


def test_json_takes_every_package_root_out_of_the_root_loggers_hands(capsys):
    """Each record is written once, also in a command whose root logger has a handler."""
    seen = io.StringIO()
    root_handler = logging.StreamHandler(seen)
    logging.getLogger().addHandler(root_handler)
    try:
        logs.configure_entry_point(env={"KB_LOG_FORMAT": "json", "KB_LOG_LEVEL": "WARNING"})
        for root in logs.ENGINE_ROOTS:
            logging.getLogger(f"{root}.module").warning("from %s", root)
            logging.getLogger(f"{root}.module").info("below the level")
    finally:
        logging.getLogger().removeHandler(root_handler)
    assert seen.getvalue() == ""
    captured = capsys.readouterr()
    assert [json.loads(line)["message"] for line in captured.err.splitlines()] == [
        f"from {root}" for root in logs.ENGINE_ROOTS]
    assert captured.out == ""


def test_the_formatter_is_a_hosts_to_use_on_its_own_handler():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logs.JsonFormatter())
    logger = logging.getLogger("kb_core.sync")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.info("pulled %d records", 4)
    record = json.loads(stream.getvalue())
    assert list(record) == ["time", "level", "logger", "message"]
    assert (record["level"], record["logger"], record["message"]) == (
        "INFO", "kb_core.sync", "pulled 4 records")


# ---- KB_LOG_LEVEL -------------------------------------------------------------------------

def test_a_level_for_one_logger_is_seen_once_on_stderr(capsys):
    logs.configure_entry_point(env={"KB_LOG_LEVEL": "kb_core.sync=DEBUG"})
    logging.getLogger("kb_core.sync").debug("d")
    logging.getLogger(PLAIN_LOGGER).debug("no")
    logging.getLogger(PLAIN_LOGGER).info("no")
    logging.getLogger(PLAIN_LOGGER).warning("pool is slow")
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] up")
    captured = capsys.readouterr()
    assert captured.err == "d\npool is slow\n"
    assert captured.out == "[ingestd] up\n"
    assert logging.getLogger("kb_core.sync").level == logging.DEBUG
    for root in logs.ENGINE_ROOTS:
        logger = logging.getLogger(root)
        assert (logger.level, logger.propagate, len(logger.handlers)) == (
            logging.WARNING, False, 1), root


def test_a_level_is_seen_once_where_the_root_logger_has_a_handler_of_its_own(capsys):
    """`kb-mcp` is such a command: the MCP library gives the root logger a handler at
    INFO. The record is written by this module's handler and not a second time by that."""
    seen = io.StringIO()
    root = logging.getLogger()
    root_handler = logging.StreamHandler(seen)
    level = root.level
    root.addHandler(root_handler)
    root.setLevel(logging.INFO)
    try:
        logs.configure_entry_point(env={"KB_LOG_LEVEL": "kb_core.sync=DEBUG"})
        logging.getLogger("kb_core.sync").debug("d")
        logging.getLogger("kb_mcp.server").warning("a tool failed")
        logging.getLogger("kb_mcp.server").info("below the roots' level")
        logging.getLogger("uvicorn.error").info("not the engine's")
    finally:
        root.removeHandler(root_handler)
        root.setLevel(level)
    assert capsys.readouterr().err == "d\na tool failed\n"
    assert seen.getvalue() == "not the engine's\n"


def test_a_bare_level_reaches_the_old_lines_and_the_package_roots(capsys):
    logs.configure_entry_point(env={"KB_LOG_LEVEL": "debug"})
    logging.getLogger(STDOUT_LOGGER).debug("[ingestd] detail")
    logging.getLogger(STDERR_LOGGER).debug("policy: detail")
    logging.getLogger(PLAIN_LOGGER).debug("pool detail")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("[ingestd] detail\n", "policy: detail\npool detail\n")

    logs.configure_entry_point(env={"KB_LOG_LEVEL": "ERROR"})
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] up")
    logging.getLogger(STDOUT_LOGGER).warning("[ingestd] WARNING: a lane failed")
    logging.getLogger(PLAIN_LOGGER).warning("pool is slow")
    logging.getLogger(STDOUT_LOGGER).error("[ingestd] refused")
    logging.getLogger(PLAIN_LOGGER).error("pool is gone")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("[ingestd] refused\n", "pool is gone\n")


def test_a_level_and_pairs_are_applied_together(capsys):
    logs.configure_entry_point(env={
        "KB_LOG_LEVEL": " WARNING , kb_core.sync = debug,kb_core.policy=ERROR,kb_retrieval=INFO "})
    assert logging.getLogger("kb_core").level == logging.WARNING
    assert logging.getLogger("kb_core.sync").level == logging.DEBUG
    assert logging.getLogger(STDERR_LOGGER).level == logging.ERROR
    assert logging.getLogger(STDOUT_LOGGER).level == logging.WARNING
    assert logging.getLogger("kb_retrieval").level == logging.INFO
    logging.getLogger("kb_retrieval.hybrid").info("ranked")
    logging.getLogger(STDERR_LOGGER).warning("policy: below its own level")
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] below the bare level")
    assert capsys.readouterr() == ("", "ranked\n")


def test_a_level_on_a_package_root_quiets_the_old_lines_under_it(capsys):
    """`kb_core=WARNING` covers every module of the package, the `LEGACY_STREAMS` ones
    included; a pair that names a module (or a package nearer to it) wins."""
    logs.configure_entry_point(env={"KB_LOG_LEVEL": "kb_core=WARNING"})
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] quiet")
    logging.getLogger(STDERR_LOGGER).info("policy: quiet")
    logging.getLogger(STDOUT_LOGGER).warning("[ingestd] loud")
    assert capsys.readouterr() == ("[ingestd] loud\n", "")
    logs.configure_entry_point(env={"KB_LOG_LEVEL": f"kb_core=WARNING,{STDOUT_LOGGER}=INFO"})
    logging.getLogger(STDOUT_LOGGER).info("[ingestd] named")
    logging.getLogger(STDERR_LOGGER).info("policy: quiet")
    assert capsys.readouterr() == ("[ingestd] named\n", "")


def test_json_with_levels(capsys):
    logs.configure_entry_point(env={"KB_LOG_FORMAT": "json",
                                    "KB_LOG_LEVEL": "ERROR,kb_core.sync=DEBUG"})
    logging.getLogger("kb_core.sync").debug("d")
    logging.getLogger(STDOUT_LOGGER).warning("below")
    logging.getLogger(STDOUT_LOGGER).error("refused")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert [(r["level"], r["message"]) for r in map(json.loads, captured.err.splitlines())] == [
        ("DEBUG", "d"), ("ERROR", "refused")]


# ---- a value that cannot be read ----------------------------------------------------------

BAD = [
    ("KB_LOG_FORMAT", "yaml"),
    ("KB_LOG_FORMAT", "text,json"),
    ("KB_LOG_LEVEL", "LOUD"),
    ("KB_LOG_LEVEL", "kb_core.sync=LOUD"),
    ("KB_LOG_LEVEL", "requests=DEBUG"),            # not a logger of the engine
    ("KB_LOG_LEVEL", "kb_core_other=DEBUG"),       # a root is a whole name
    ("KB_LOG_LEVEL", "=DEBUG"),
    ("KB_LOG_LEVEL", "INFO,DEBUG"),                # two levels without a logger
    ("KB_LOG_LEVEL", "INFO,"),
    ("KB_LOG_LEVEL", "10"),
]


@pytest.mark.parametrize("variable,value", BAD, ids=[f"{v}={x}" for v, x in BAD])
def test_a_value_that_cannot_be_read_is_one_line_that_names_the_variable(variable, value):
    watched = (None, *logs.ENGINE_ROOTS, *logs.LEGACY_STREAMS)
    logs.configure_entry_point(env={})
    before = {name: _state(name) for name in watched}
    with pytest.raises(SystemExit) as stop:
        logs.configure_entry_point(env={variable: value})
    line = stop.value.code
    assert isinstance(line, str) and "\n" not in line
    assert line.startswith(f"{variable} must be ")
    # The value is never repeated: a variable is a place a secret ends up by mistake. The
    # line is the same whatever the value was.
    with pytest.raises(SystemExit) as other:
        logs.configure_entry_point(env={variable: "SECRET-WORD"})
    assert line == other.value.code and "SECRET-WORD" not in line
    # And what was set up before stays as it was.
    assert {name: _state(name) for name in watched} == before


def test_a_bad_value_ends_a_command_with_one_line_and_status_1():
    done = _isolated("from kb_core import logs; logs.configure_entry_point(); print('ran')",
                     KB_LOG_FORMAT="yaml-SECRET")
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr == "KB_LOG_FORMAT must be text or json\n"


# ---- a host, and an interpreter that only imports ------------------------------------------

def test_a_hosts_own_handler_and_levels_are_honoured_where_no_command_ran(tmp_path):
    """An application that imports the engine and configures logging itself: a handler on
    the package root, a level there and another on one module. The engine's own code is
    what logs here (the policy loader's notice), and nothing is written to a stream."""
    code = f"""
import io, logging, os, sys
os.chdir({str(tmp_path)!r})
from kb_core.policy import load_policy

seen = io.StringIO()
handler = logging.StreamHandler(seen)
handler.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
logging.getLogger("kb_core").addHandler(handler)
logging.getLogger("kb_core").setLevel(logging.INFO)
load_policy({{}})
logging.getLogger("kb_core.db").debug("below the root's level")
logging.getLogger("kb_core.sync").setLevel(logging.DEBUG)
logging.getLogger("kb_core.sync").debug("asked for on this module")
logging.getLogger("kb_core.policy").setLevel(logging.WARNING)
load_policy({{}})
sys.stdout.write(seen.getvalue())
"""
    done = _isolated(code)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout.splitlines() == [
        "kb_core.policy INFO policy: shipped defaults (no policy.toml)",
        "kb_core.sync DEBUG asked for on this module",
    ]


def test_a_host_that_configures_nothing_sees_warnings_only(tmp_path):
    """No handler anywhere: Python's last-resort handler writes WARNING and above to
    stderr, and the engine's notices are not shown."""
    code = f"""
import logging, os
os.chdir({str(tmp_path)!r})
from kb_core.policy import load_policy
load_policy({{}})
logging.getLogger("kb_core.db").warning("pool is slow")
"""
    done = _isolated(code)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "pool is slow\n")


def test_importing_the_engine_installs_no_handler_and_sets_no_level():
    """Every module of the engine, imported in an interpreter of its own. The three
    modules that only say where a connector moved to raise on import, by design."""
    code = """
import importlib, logging, pkgutil
import kb_core
from kb_core import logs

moved = []
names = [module.name for module in pkgutil.walk_packages(kb_core.__path__, "kb_core.")]
for name in names:
    try:
        importlib.import_module(name)
    except ImportError as exc:
        assert "moved to kb_connectors" in str(exc), (name, exc)
        moved.append(name)
assert len(names) > 100 and "kb_core.ingest.daemon" in names, len(names)
print(sorted(moved))
print(logging.root.handlers, logging.root.level == logging.WARNING)
changed = []
for name, logger in sorted(logging.root.manager.loggerDict.items()):
    if not isinstance(logger, logging.Logger):
        continue
    if not any(name == root or name.startswith(root + ".") for root in logs.ENGINE_ROOTS):
        continue
    if logger.handlers or logger.level != logging.NOTSET or not logger.propagate or logger.filters:
        changed.append(name)
print(changed, len([n for n in logging.root.manager.loggerDict if n.startswith("kb_core.")]) > 10)
"""
    done = _isolated(code)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout.splitlines() == [
        "['kb_core.adapters.git', 'kb_core.adapters.obsidian', 'kb_core.adapters.vault']",
        "[] True",
        "[] True",
    ]


def test_the_module_imports_the_standard_library_only():
    """Every command imports it first, the ones that must not load the database driver
    among them."""
    code = """
import sys
before = set(sys.modules)
import kb_core.logs
print(sorted(name for name in set(sys.modules) - before
             if name.split(".")[0] not in sys.stdlib_module_names))
"""
    done = _isolated(code)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "['kb_core', 'kb_core.logs']\n"
