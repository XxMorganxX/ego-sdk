"""The helpers that start and stop the processes of this suite, held to their own rule:
every process a test starts is stopped by the test, even when the test fails.

`kb serve` puts each service in a session of its own, so the signal that stops the
supervisor's group reaches the supervisor alone. While the supervisor handles that signal
it stops its services itself. These tests are about the other case, a supervisor that has
to be killed: the stand-in below starts a child in a session of its own, as the real one
does, and then ignores the request to stop.
"""
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest

from tests import conftest, processes
from tests.processes import clean_env, running, stop

# A supervisor that will not leave: it starts one child in a session of its own, writes
# the child's process id where the test can read it, and ignores SIGTERM.
_STUBBORN = '''\
import signal
import subprocess
import sys
import time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"],
                         start_new_session=True)
with open(sys.argv[1], "w", encoding="utf-8") as out:
    out.write(str(child.pid))
time.sleep(600)
'''


def _start(tmp_path: Path) -> tuple[list[str], Path]:
    script = tmp_path / "stubborn.py"
    script.write_text(_STUBBORN, encoding="utf-8")
    return [sys.executable, str(script), str(tmp_path / "child.pid")], tmp_path / "child.pid"


def _child_pid(pid_file: Path) -> int:
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if pid_file.is_file() and pid_file.read_text(encoding="utf-8").strip():
            return int(pid_file.read_text(encoding="utf-8"))
        time.sleep(0.05)
    raise AssertionError("the stand-in supervisor never started its child")


def _gone(pid: int, within: float = 10) -> bool:
    """Whether no process has that id any more, asked for up to `within` seconds."""
    end = time.monotonic() + within
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)


def test_stop_kills_the_children_of_a_supervisor_it_had_to_kill(tmp_path):
    argv, pid_file = _start(tmp_path)
    with running(argv, env=clean_env(tmp_path / "home"), cwd=tmp_path) as run:
        child = _child_pid(pid_file)
        assert processes._descendants(run.proc.pid) == [child]

        with pytest.raises(AssertionError, match="did not leave"):
            stop(run, timeout=1)

        assert run.proc.poll() is not None
        assert _gone(child), "the child outlived the supervisor the helper killed"


def test_the_end_of_the_block_kills_them_too(tmp_path, monkeypatch):
    # The grace a process is given to leave, shortened: this one never will.
    monkeypatch.setattr(processes, "_GRACE", 1.0)
    argv, pid_file = _start(tmp_path)

    with running(argv, env=clean_env(tmp_path / "home"), cwd=tmp_path) as run:
        child = _child_pid(pid_file)

    assert run.proc.poll() is not None
    assert _gone(child), "the child outlived the block that started its supervisor"


def test_a_supervisor_killed_outright_does_not_leave_its_children(tmp_path):
    argv, pid_file = _start(tmp_path)
    with running(argv, env=clean_env(tmp_path / "home"), cwd=tmp_path) as run:
        child = _child_pid(pid_file)

        assert stop(run, signal.SIGKILL) == -signal.SIGKILL

        assert _gone(child)


# --- dropping a scratch database --------------------------------------------------------

class _Server:
    """Stands in for the server a drop connects to: it refuses the first `refusals`
    drops with `error`, and counts every attempt."""

    def __init__(self, refusals: int, error: Exception) -> None:
        self.refusals, self.error, self.attempts = refusals, error, 0

    def connect(self, *_args, **_kwargs) -> "_Server":
        return self

    def __enter__(self) -> "_Server":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, _statement) -> None:
        self.attempts += 1
        if self.attempts <= self.refusals:
            raise self.error


_WORKER_IN_THE_WAY = psycopg.errors.InsufficientPrivilege(
    "permission denied to terminate process\nDETAIL:  Only roles with privileges of the "
    "role whose process is being terminated may terminate this process.")


def _drop_on(server: _Server, monkeypatch) -> list[float]:
    """Run `drop_database` against the stand-in with a clock that only moves when the
    drop sleeps; returns the sleeps it took."""
    slept: list[float] = []
    monkeypatch.setattr(conftest.psycopg, "connect", server.connect)
    monkeypatch.setattr(conftest, "time", SimpleNamespace(monotonic=lambda: sum(slept),
                                                         sleep=slept.append))
    conftest.drop_database("kb_sdk_test_orchard_1")
    return slept


def test_a_drop_waits_for_a_session_it_may_not_end(monkeypatch):
    """A role that is not a superuser cannot end the server's autovacuum worker, so a
    forced drop is refused while one is in the database. The worker leaves by itself:
    the drop is tried again, and a test whose body passed does not fail in teardown."""
    server = _Server(2, _WORKER_IN_THE_WAY)
    assert _drop_on(server, monkeypatch) == [1.0, 1.0]
    assert server.attempts == 3


def test_a_drop_gives_up_when_the_session_stays(monkeypatch):
    server = _Server(10**6, _WORKER_IN_THE_WAY)
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _drop_on(server, monkeypatch)
    assert server.attempts == int(conftest.DROP_PATIENCE) + 1


def test_a_drop_raises_any_other_refusal_at_once(monkeypatch):
    """Only the one refusal is waited out. A database that belongs to another role will
    not become droppable, and the fixture's skip must not take half a minute."""
    server = _Server(1, psycopg.errors.InsufficientPrivilege("must be owner of database"))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        _drop_on(server, monkeypatch)
    assert server.attempts == 1
