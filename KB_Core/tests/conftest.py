import os

import pytest

from kb_core.db import disposable_db_refusal, migrate_pool, open_pool
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from tests.legacy_policy import LEGACY_POLICY

TEST_DATABASE_URL = os.environ.get(
    "KB_TEST_DATABASE_URL", "postgresql://kb_test:kb_test@localhost:5433/kb_mcp_test"
)


def tenant_login(url: str | None = None) -> dict:
    """`db_role`/`db_password` for a test Tenant: the test cluster's own login (from `url`,
    default TEST_DATABASE_URL). Production tenants each get their own role from
    `kb-tenant create`, and Registry.dsn_for refuses a tenant without one, so every test
    Tenant that reaches dsn_for says which login it uses."""
    from urllib.parse import unquote, urlsplit
    parts = urlsplit(url or TEST_DATABASE_URL)
    return {"db_role": unquote(parts.username or ""), "db_password": unquote(parts.password or "")}


def pytest_configure(config):
    """The fixtures below TRUNCATE their database: refuse a DSN that isn't a test database
    (or is the live KB_DATABASE_URL) before anything connects."""
    for url in (TEST_DATABASE_URL, *filter(None, [os.environ.get("KB_TEST_DATABASE_URL_B")])):
        refusal = disposable_db_refusal(url)
        if refusal:
            raise pytest.UsageError(refusal)


# What stands where the real `claude` would be found. It never answers: being run at all
# is the fault, so it records the call and exits with a status no real command uses.
_CLAUDE_TRIPWIRE = """#!/bin/sh
echo "claude $*" >> "$(dirname "$0")/calls.log"
exit 97
"""


@pytest.fixture(scope="session")
def claude_tripwire(tmp_path_factory):
    """The path of an executable named `claude`, in a directory of its own, that records
    every time it is run in `calls.log` beside it. One per session."""
    directory = tmp_path_factory.mktemp("claude-tripwire")
    stub = directory / "claude"
    stub.write_text(_CLAUDE_TRIPWIRE)
    stub.chmod(0o755)
    (directory / "calls.log").write_text("")
    return stub


@pytest.fixture(autouse=True)
def _no_real_claude(claude_tripwire, monkeypatch):
    """No test runs the `claude` installed on this machine: it is somebody's signed-in,
    paid login. The tripwire's directory is first on PATH for every test, so the bare
    name resolves to it both for the sign-in check and for the provider's default binary,
    and a test during which it was run fails, naming the calls.

    A test that needs a `claude` brings its own: a runner, KB_CLAUDE_CLI_BIN, or an
    environment mapping with its own PATH. KB_CLAUDE_CLI_BIN is deliberately not set
    here: it would not cover code that runs the bare name. It is removed, though: a
    shell that exported it would otherwise name the command for every test that reads
    the process environment, and that command would be run with nothing recorded here.
    A test that needs the variable sets it itself, after this."""
    log = claude_tripwire.with_name("calls.log")
    before = len(log.read_text())
    monkeypatch.setenv(
        "PATH", f"{claude_tripwire.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.delenv("KB_CLAUDE_CLI_BIN", raising=False)
    yield
    calls = log.read_text()[before:]
    if calls:
        pytest.fail("this test ran the `claude` found on PATH, which outside the suite is "
                    "a real, signed-in command line. Give the test its own stub (a runner, "
                    "KB_CLAUDE_CLI_BIN, or an environment with its own PATH). Calls:\n"
                    + calls)


# ---- a `claude` a test hands to the code under test ----------------------------------------

# The token, and the two keys, of every test that needs them: plainly not credentials, and
# of no shape a secret scanner looks for.
FAKE_CLAUDE_TOKEN = "fake-oauth-token-for-tests-0000"
FAKE_API_KEY = "fake-api-key-for-tests-0000"
FAKE_AUTH_TOKEN = "fake-auth-token-for-tests-0000"
# The address the stub's report carries, as the real report carries the account's.
STUB_CLAUDE_EMAIL = "dev@example.com"

# The stub: standard library only. It answers `auth status` and `-p` with what the test
# set in `stub.json` beside it, and appends one JSON line per run to `calls.log`: the
# mode, the names (never the values) of the ANTHROPIC_* variables it was given, whether
# CLAUDE_CODE_OAUTH_TOKEN was absent, the expected value (held as a digest) or another,
# and whether `--bare` was passed. `{env:NAME}` in an answer is replaced by the value of
# that variable in the stub's own environment, so a failure can repeat what it was handed.
_STUB_CLAUDE = r"""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def filled(text):
    out, rest = "", text
    while "{env:" in rest:
        before, _, after = rest.partition("{env:")
        name, _, rest = after.partition("}")
        out += before + os.environ.get(name, "")
    return out + rest


def main():
    with open(os.path.join(HERE, "stub.json"), encoding="utf-8") as handle:
        conf = json.load(handle)
    argv = sys.argv[1:]
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    if token is None:
        seen = "absent"
    elif hashlib.sha256(token.encode()).hexdigest() == conf["token_sha256"]:
        seen = "expected"
    else:
        seen = "other"
    mode = ("auth status" if argv[:2] == ["auth", "status"]
            else "-p" if "-p" in argv else "other")
    record = {"mode": mode, "token": seen, "bare": "--bare" in argv,
              "anthropic": sorted(name for name in os.environ
                                  if name.startswith("ANTHROPIC_"))}
    with open(os.path.join(HERE, "calls.log"), "a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")
    spec = conf.get({"auth status": "auth", "-p": "print"}.get(mode, ""))
    if spec is None:
        return 2
    if mode == "-p":
        sys.stdin.read()
    time.sleep(spec.get("sleep", 0))
    sys.stdout.write(filled(spec.get("stdout", "")))
    sys.stderr.write(filled(spec.get("stderr", "")))
    return spec.get("exit", 0)


sys.exit(main())
"""


class StubClaude:
    """A stand-in `claude` in a directory of its own: `path` is the executable and
    `directory` is what a test puts first on a PATH it builds."""

    def __init__(self, directory, name: str = "claude") -> None:
        import hashlib
        import json
        import sys

        self.directory = directory
        self.path = directory / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "stub.json").write_text(json.dumps({
            "token_sha256": hashlib.sha256(FAKE_CLAUDE_TOKEN.encode()).hexdigest(),
            "print": {"stdout": "ok\n"}}))
        (directory / "calls.log").write_text("")
        script = directory / "stub_claude_main.py"
        script.write_text(_STUB_CLAUDE)
        # A shell script, not a `#!python` line: a test environment's interpreter can sit
        # at a path longer than a kernel reads from one.
        self.path.write_text(f"#!/bin/sh\nexec '{sys.executable}' -I -S '{script}' \"$@\"\n")
        self.path.chmod(0o755)
        self.signed_in()

    def _set(self, key: str, **spec) -> None:
        import json

        conf_path = self.directory / "stub.json"
        conf = json.loads(conf_path.read_text())
        conf[key] = spec
        conf_path.write_text(json.dumps(conf))

    def auth(self, stdout: str, *, exit_status: int = 0, sleep: float = 0.0) -> None:
        """What `auth status` prints and exits with, as the test spells it."""
        self._set("auth", stdout=stdout, exit=exit_status, sleep=sleep)

    def signed_in(self, *, method: str = "claude.ai", **more) -> None:
        """`auth status` reports a signed-in command, as the real one prints it. Pass
        `loginExpiresAt=` to report an end of sign-in; left out, the key is absent."""
        import json

        self.auth(json.dumps({"loggedIn": True, "authMethod": method,
                              "apiProvider": "firstParty", "email": STUB_CLAUDE_EMAIL,
                              **more}, indent=2) + "\n")

    def signed_out(self) -> None:
        """`auth status` reports nobody signed in: exit status 1, as the real one."""
        import json

        self.auth(json.dumps({"loggedIn": False, "authMethod": "none"}) + "\n",
                  exit_status=1)

    def print_answers(self, stdout: str = "", *, stderr: str = "",
                      exit_status: int = 0) -> None:
        """What every `-p` prints and exits with."""
        self._set("print", stdout=stdout, stderr=stderr, exit=exit_status)

    def calls(self, mode: "str | None" = None) -> list:
        import json

        records = [json.loads(line) for line in
                   (self.directory / "calls.log").read_text().splitlines() if line.strip()]
        return [r for r in records if mode is None or r["mode"] == mode]


@pytest.fixture
def stub_claude(tmp_path):
    """A stand-in `claude` of this test's own, signed in by a browser login. The test
    hands it over itself: `stub_claude.directory` first on a PATH, or `stub_claude.path`
    as KB_CLAUDE_CLI_BIN. It is never put on the process's PATH for the test."""
    return StubClaude(tmp_path / "stub-claude")


@pytest.fixture(scope="session")
def pool():
    pool = open_pool(TEST_DATABASE_URL)
    migrate_pool(pool)
    yield pool
    pool.close()


@pytest.fixture(scope="session")
def schema_db():
    """An engine that keeps its tables in the schema `kb` of a database of its own:
    `.url` is that database and `.pool` a pool on the engine's search path, migrated.

    One per session, because building it runs every migration. A test that needs clean
    rows cleans them itself. Where the suite's role cannot build the database (it may not
    create the `vector` extension, say), every test that asks for this is skipped with
    that reason."""
    from types import SimpleNamespace

    # Not at the top of this file: that module imports TEST_DATABASE_URL from here.
    from tests.schema_db import scratch_database

    with scratch_database("schema") as url:
        pool = open_pool(url, max_size=4, schema="kb")
        try:
            migrate_pool(pool, schema="kb")
            yield SimpleNamespace(url=url, pool=pool)
        finally:
            pool.close()


@pytest.fixture(scope="session")
def stale_install(tmp_path_factory):
    """The template of `stale_db`: an engine install in `public` that an earlier version
    of the code migrated, so it lacks the newest migrations. `.name` is the database and
    `.missing` the versions it lacks, in order. Built once per session, because building
    it runs every older migration; no test connects to it."""
    from types import SimpleNamespace

    from tests.schema_db import stale_template

    with stale_template(tmp_path_factory.mktemp("older-migrations")) as (name, missing):
        yield SimpleNamespace(name=name, missing=missing)


@pytest.fixture
def stale_db(stale_install):
    """A database of this test's own whose engine lacks the newest migrations: `.url` is
    its conninfo and `.missing` the versions it lacks, in order. A copy of
    `stale_install`, dropped when the test ends."""
    from types import SimpleNamespace

    from tests.schema_db import clone_database

    with clone_database(stale_install.name) as url:
        yield SimpleNamespace(url=url, missing=list(stale_install.missing))


@pytest.fixture
def kb(pool):
    with pool.connection() as conn:
        conn.execute("TRUNCATE nodes CASCADE")
        conn.execute("TRUNCATE ingest_log")
        conn.execute("TRUNCATE ingest_inbox")
        conn.execute("TRUNCATE mcp_trace CASCADE")   # CASCADE clears retrieval_judgment
        # mcp_tool_state has no FK to nodes, so it survives TRUNCATE nodes CASCADE.
        conn.execute("TRUNCATE mcp_tool_state")
        # entity_instance_blocks has no FK to nodes, so it survives TRUNCATE nodes CASCADE —
        # clear it explicitly for per-test isolation.
        conn.execute("TRUNCATE entity_instance_blocks")
        # concept_runs/concepts have no FK to nodes, so they survive TRUNCATE nodes
        # CASCADE — clear the whole derived concept layer explicitly (like blocks above).
        # concept_run_requests and concept_lobes reference concept_runs, so they must be
        # truncated in the SAME statement or Postgres refuses the parent.
        conn.execute("TRUNCATE concept_runs, concept_run_requests, concepts, "
                     "concept_members, concept_constraints, "
                     "concept_member_overrides, concept_separations, concept_lobes, "
                     "concept_lobe_members, concept_partition")
        # provider_pause has no FK to nodes, so it survives TRUNCATE nodes CASCADE —
        # clear it so one test's outage can't gate another test's enrichment lane.
        conn.execute("TRUNCATE provider_pause")
        # The tenancy tables have no FK to nodes either: sync_state holds per-source
        # cursors (a vault manifest generation would otherwise leak between tests and make
        # later manifests stale), llm_jobs the agent queue, agent_state one heartbeat row.
        conn.execute("TRUNCATE sync_state, llm_jobs")
        conn.execute("UPDATE agent_state SET last_seen_at = NULL, agent_version = NULL, "
                     "hostname = NULL")
        # age_decay_state has no FK to nodes — reset the master switch so one test's
        # flip can't leak decay-off behavior into another.
        conn.execute("UPDATE age_decay_state SET enabled = true")
        # The skill registry has no FK to nodes: clear it so one test's skills (and
        # their immutable revisions) never leak into another test's library.
        conn.execute("TRUNCATE skills CASCADE")
        # embedding_identity has no FK to nodes, so it survives TRUNCATE nodes CASCADE:
        # clear it, or the embedder one test recorded becomes the next test's mismatch.
        conn.execute("TRUNCATE embedding_identity")
        # llm_call_attempts has no FK to nodes, so it survives TRUNCATE nodes CASCADE:
        # clear it, or a subject one test held back stays held in the next.
        conn.execute("TRUNCATE llm_call_attempts")
        # llm_usage has no FK to nodes either: clear it, or the tokens one test's calls
        # recorded count toward the next test's day, and its ceiling.
        conn.execute("TRUNCATE llm_usage")
    return KnowledgeBase(pool, default_registry(), policy=LEGACY_POLICY)


@pytest.fixture(autouse=True)
def _reset_llm_usage():
    """What kb_core.llm_usage remembers for the life of a process (records it could not
    write, databases it stopped recording to, ceilings it announced) is forgotten before
    and after every test, so no test's log lines depend on the tests before it."""
    from kb_core import llm_usage
    llm_usage.reset()
    yield
    llm_usage.reset()


@pytest.fixture(autouse=True)
def _reset_inference_limits():
    """No test may inherit another test's provider-limit registry state (see
    kb_core.inference_limits): reset before AND after every test in the process."""
    from kb_core.inference_limits import reset_limits
    reset_limits()
    yield
    reset_limits()


@pytest.fixture(autouse=True)
def _reset_reply_streaks():
    """No test may inherit another test's count of bad replies in a row per route (see
    kb_core.reply.watch), or one test's nine would trip another's brake: reset before AND
    after every test in the process."""
    from kb_core.reply import reset_streaks
    reset_streaks()
    yield
    reset_streaks()


@pytest.fixture(autouse=True)
def _no_ambient_kb_config(monkeypatch):
    """No test reads a developer's own kb.toml: Engine.open() and the daemons look at
    KB_CONFIG in the process environment. A test that wants a kb.toml names it itself."""
    monkeypatch.delenv("KB_CONFIG", raising=False)


@pytest.fixture
def routing_toml(tmp_path):
    """A complete inference.toml (all registered tasks) for router-based wiring tests:
    claude-cli everywhere except the tasks pinned local in the repo file. Returns the
    path string, ready for KB_INFERENCE_ROUTING or InferenceRouter(path=...)."""
    from kb_core.inference_routing import TASKS
    local = {"doc_kind", "describe_entity", "merge_judge", "embed"}
    p = tmp_path / "inference.toml"
    p.write_text(
        '[provider.claude-cli]\nmodel = "claude-sonnet-5"\n'
        + "".join(f'[task.{n}]\nprovider = "{"local" if n in local else "claude-cli"}"\n'
                  for n in TASKS))
    return str(p)


# ---- the engine's log ------------------------------------------------------------------------
#
# Library code logs and never prints (kb_core.logs). Under pytest a log record goes to the
# logging plugin's handler on the root logger: not to capsys, and not to Python's
# last-resort handler. So a test says which of three things it is about:
#
# 1. A test that runs a command's `main()` reads capsys as before: `main()` sets up the
#    command's logging, which writes each line to the stream it was always printed to.
# 2. A test that calls a helper of a command's module directly takes `entry_point_logging`
#    and reads capsys as before.
# 3. A test of library code reads `caplog`: the logger's name, the level, the message.
#
# A test that some text is NOT written takes `never_logged`: a capsys assertion alone
# would pass on nothing, because the line it guards against no longer goes there.

import logging
import traceback

from kb_core import logs


def _engine_loggers() -> list:
    names = [name for name in logging.root.manager.loggerDict
             if any(name == root or name.startswith(root + ".") for root in logs.ENGINE_ROOTS)]
    return [logging.getLogger(name) for name in {*logs.ENGINE_ROOTS, *names}]


@pytest.fixture(autouse=True)
def _engine_logging_restored():
    """Every engine logger has, after each test, the handlers, level and propagate flag it
    had before it. A test that ran a command's `main()` set that command's logging up for
    the whole process; left in place, a later test would look for its records in caplog
    and find none, because a logger that writes its own lines does not propagate."""
    before = {logger.name: (list(logger.handlers), logger.level, logger.propagate)
              for logger in _engine_loggers()}
    yield
    logs._applied.clear()
    for logger in _engine_loggers():
        handlers, level, propagate = before.get(logger.name, ([], logging.NOTSET, True))
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture
def entry_point_logging(_engine_logging_restored):
    """The engine's log as a shipped command sets it up with neither `KB_LOG_FORMAT` nor
    `KB_LOG_LEVEL`: each line is written to the stream it was always printed to, so capsys
    holds it. For a test that calls a helper of a command's module without its `main()`."""
    logs.configure_entry_point(env={})


@pytest.fixture
def engine_log(caplog, _engine_logging_restored):
    """`engine_log(name)`: the (level name, message) of every record the logger `name` has
    written since this fixture was set up, in order. Every level is kept (the root logger
    is at DEBUG for the test), so "one WARNING and nothing else" can be asserted as
    equality. `caplog.clear()` forgets what was written up to there."""
    caplog.set_level(logging.DEBUG)

    def records(name: str) -> list:
        return [(record.levelname, record.getMessage())
                for record in caplog.records if record.name == name]

    return records


@pytest.fixture
def never_logged(caplog, capsys, _engine_logging_restored):
    """`never_logged(*texts)`: none of `texts` was written anywhere, and nothing at all was
    printed. Request it before the code under test runs.

    Every record of every logger is kept from the moment the fixture is set up (the root
    logger at DEBUG, and no command's logging in the way). The call asserts that no
    record carries one of the texts in its message or in the text of its exception, that
    neither captured stream does, and that both streams are empty: library code prints
    nothing, so a test that expects output of its own reads it before calling this.
    Returns the records, for a test that goes on to say what was logged."""
    caplog.set_level(logging.DEBUG)

    def check(*texts: str) -> list:
        quiet = [logger.name for logger in _engine_loggers()
                 if not logger.propagate or logger.level > logging.DEBUG]
        assert not quiet, f"records of {quiet} would not have been captured"
        for record in caplog.records:
            written = record.getMessage()
            if record.exc_info:
                written += "\n" + "".join(traceback.format_exception(*record.exc_info))
            if record.exc_text:
                written += "\n" + record.exc_text
            for text in texts:
                assert text not in written, (
                    f"{text!r} was logged by {record.name} at {record.levelname}: {written}")
        captured = capsys.readouterr()
        for text in texts:
            assert text not in captured.out and text not in captured.err, captured
        assert captured.out == "" and captured.err == "", captured
        return list(caplog.records)

    return check


@pytest.fixture
def never_written(caplog, capsys, _engine_logging_restored):
    """`never_written(*texts)`: none of `texts` was written by a command that ran in this
    test, on either stream or in any log record. Request it before the command runs.

    A command's `main()` writes its own answer and the engine's older lines to the two
    streams, which capsys holds; every other record goes to the logging plugin, which
    keeps it from the moment this fixture is set up (the root logger at DEBUG). The call
    asserts that none of the texts is in either place and returns what capsys held, so
    the test goes on to say what the command did write."""
    caplog.set_level(logging.DEBUG)

    def check(*texts: str):
        for record in caplog.records:
            written = record.getMessage()
            if record.exc_info:
                written += "\n" + "".join(traceback.format_exception(*record.exc_info))
            if record.exc_text:
                written += "\n" + record.exc_text
            for text in texts:
                assert text not in written, (
                    f"{text!r} was logged by {record.name} at {record.levelname}: {written}")
        captured = capsys.readouterr()
        for text in texts:
            assert text not in captured.out and text not in captured.err, captured
        return captured

    return check
