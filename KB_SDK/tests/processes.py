"""Starting and stopping the processes these tests run, and the environment each gets.

Three rules, kept here so that no test has to restate them:

- **An environment built from nothing.** `clean_env` never copies the environment the
  suite was started in. A process under test sees a search path that holds only the
  system's own tools, a home directory inside the test's own directory, and addresses
  that reach nothing for every service it might otherwise find by default: the database
  port a missing DSN falls back to, the inference server, the tenant registry file.
- **A port nobody else has.** `free_port` picks one below the range the system gives to
  outgoing connections. No test names a fixed port, because a fixed port may belong to an install running on the same machine.
- **Stopped whatever happens.** `running` starts a process in a session of its own and
  stops the whole group when the block ends, pass or fail: SIGTERM, a wait, then SIGKILL.
  A test never signals a process it did not start.

  The group is not everything `kb serve` started. Its supervisor puts each service in a
  session of its own, so a signal to the supervisor's group reaches the supervisor
  alone, and the services are stopped because the supervisor handles SIGTERM and stops
  them. A supervisor that has to be killed stops nobody. So whenever the process ends by
  a signal it did not handle, every process below it, listed while it was still alive,
  is killed as well (`_descendants`, `_kill_groups`). A process that left by itself is
  taken to have stopped its own children, and nothing further is signalled.
"""
from __future__ import annotations

import os
import random
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

# How long a process is given to leave after SIGTERM before it is killed.
_GRACE = 15.0


# Below every system's ephemeral range (Linux starts at 32768, macOS and Windows at
# 49152), so the port a connection made meanwhile is given cannot be this one.
_PORT_LOW, _PORT_HIGH = 20000, 30000
_handed_out: set[int] = set()


def free_port() -> int:
    """A loopback port nothing listens on right now, outside the range the system gives
    to outgoing connections. It is released before this returns, so the caller's process
    can bind it. Asking the system for port 0 and closing the socket would hand back a
    port from that range, which a connection another process opens in the gap can take;
    here the only thing that can is another caller, and none gets the same port twice."""
    for _ in range(200):
        port = random.randrange(_PORT_LOW, _PORT_HIGH)
        if port in _handed_out:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        _handed_out.add(port)
        return port
    raise RuntimeError("no free loopback port between %d and %d" % (_PORT_LOW, _PORT_HIGH))


def clean_env(home: Path, **extra: str) -> dict[str, str]:
    """The whole environment of a process a test starts. `home` is created.

    - `PATH` holds the system directories only, so no model command-line tool installed
      for the developer is found.
    - `HOME` is the test's own directory: nothing reads or writes the developer's.
    - `DB_HOST_PORT=1`: a process that is given no `KB_DATABASE_URL` builds the owner's
      DSN on this port, and port 1 reaches nothing.
    - `KB_INFERENCE_URL` names a port nothing listens on, unless the test passes the
      address of a fake it started.
    - `KB_TENANTS_CONFIG` names a file that does not exist, so the process has the owner
      and no tenants, whatever registry lies in a working directory.

    `extra` is laid over these, so a test states exactly what it adds."""
    home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "DB_HOST_PORT": "1",
        "KB_INFERENCE_URL": "http://127.0.0.1:1",
        "KB_TENANTS_CONFIG": str(home / "no-tenants.toml"),
    }
    env.update(extra)
    return env


@dataclass
class Running:
    """A process a test started, with what it has written so far.

    Its two streams go to files that live as long as the `running` block. When the block
    ends the files are removed and their last contents are kept here, so `output` and
    `errors` answer afterwards too."""

    proc: subprocess.Popen
    stdout_path: Path
    stderr_path: Path
    _kept: tuple[str, str] | None = field(default=None, repr=False)

    def output(self) -> str:
        """Everything written to stdout up to now."""
        return self._kept[0] if self._kept is not None else _read(self.stdout_path)

    def errors(self) -> str:
        """Everything written to stderr up to now."""
        return self._kept[1] if self._kept is not None else _read(self.stderr_path)

    def keep(self) -> None:
        """Remember both streams as they stand; the files may be removed afterwards."""
        self._kept = (_read(self.stdout_path), _read(self.stderr_path))


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _signal_group(run: Running, sig: int) -> None:
    """Signal the process's own session: the process, and whatever it started without
    giving it a session of its own. A group that is already gone is not an error."""
    try:
        os.killpg(run.proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _descendants(pid: int) -> list[int]:
    """Every process below `pid` that is alive right now, children first, found by
    asking the system for the children of each level in turn.

    Only a living process has children to list: once it is gone they belong to the
    system's first process and nothing ties them to the test any more. So this is asked
    before the process is signalled, and again before it is killed. An answer that cannot
    be had (no such tool, no such process) is an empty list."""
    found: list[int] = []
    level = [pid]
    while level:
        try:
            listed = subprocess.run(["pgrep", "-P", ",".join(map(str, level))],
                                    capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            break
        level = [int(item) for item in listed.split()
                 if item.isdigit() and int(item) not in found]
        found += level
    return found


def _kill_groups(pids: list[int]) -> None:
    """Kill each of these processes with its group. A supervisor's child leads a group
    of its own; one that does not is killed by itself. Gone already is not an error."""
    for pid in pids:
        for kill in (os.killpg, os.kill):
            try:
                kill(pid, signal.SIGKILL)
                break
            except (ProcessLookupError, PermissionError):
                continue


def stop(run: Running, sig: int = signal.SIGTERM, timeout: float = 20) -> int:
    """Signal the process's group and return its exit status.

    A process that has not left after `timeout` seconds is killed, and that is a failure
    of the test: a caller that asserts on the status would otherwise read the status of
    the kill.

    A process that ends by a signal, because `sig` is one it cannot handle or because it
    had to be killed, stopped none of the processes it started. Those are killed here."""
    below = _descendants(run.proc.pid) if run.proc.poll() is None else []
    if run.proc.poll() is None:
        _signal_group(run, sig)
    try:
        status = run.proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        below = list(dict.fromkeys([*below, *_descendants(run.proc.pid)]))
        _signal_group(run, signal.SIGKILL)
        run.proc.wait(timeout=_GRACE)
        _kill_groups(below)
        raise AssertionError(
            f"the process did not leave within {timeout:g}s of signal {sig}\n"
            f"--- stdout ---\n{run.output()}\n--- stderr ---\n{run.errors()}") from None
    if status < 0:
        _kill_groups(below)
    return status


@contextmanager
def running(argv: list[str], *, env: dict[str, str], cwd: Path) -> Iterator[Running]:
    """Start `argv` in `cwd` and stop it when the block ends, whether or not the test
    passed.

    The process leads a session of its own, so the signal that stops it reaches no
    process the test did not start. A supervisor's services are in sessions of their
    own: they are stopped by the supervisor when it handles the signal, and by this
    block, one by one, when the supervisor had to be killed instead. Its stdout and
    stderr go to two files (never a pipe: a pipe nobody reads fills, and the process
    stops writing), read back through `Running.output` and `Running.errors`. The files
    are kept out of `cwd`, which is the directory under test and holds only what the
    test put there."""
    cwd = Path(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="kb-sdk-process-") as streams:
        stdout_path, stderr_path = Path(streams) / "stdout", Path(streams) / "stderr"
        with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
            proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                    stdout=out, stderr=err, start_new_session=True)
        # The child holds its own copies of the two descriptors; ours are closed above.
        run = Running(proc=proc, stdout_path=stdout_path, stderr_path=stderr_path)
        try:
            yield run
        finally:
            # Listed while the process can still be asked: a supervisor that is killed
            # outright leaves its services running, each in a session this block's
            # signals do not reach.
            below = _descendants(proc.pid) if proc.poll() is None else []
            _signal_group(run, signal.SIGTERM)
            try:
                proc.wait(timeout=_GRACE)
            except subprocess.TimeoutExpired:
                below = list(dict.fromkeys([*below, *_descendants(proc.pid)]))
            _signal_group(run, signal.SIGKILL)
            if proc.wait(timeout=_GRACE) < 0:
                # It did not leave by itself, so it stopped nobody.
                _kill_groups(below)
            run.keep()


def wait_for_port(port: int, run: Running | None = None, deadline: float = 90) -> None:
    """Return once something accepts a connection on the loopback `port`.

    Fails, with what the process wrote, when `run` exits first or `deadline` seconds
    pass: a test that waited for a listener which never came should say why it did not."""
    end = time.monotonic() + deadline
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            pass
        if run is not None and run.proc.poll() is not None:
            raise AssertionError(
                f"the process exited with status {run.proc.returncode} before port {port} "
                f"answered\n--- stdout ---\n{run.output()}\n--- stderr ---\n{run.errors()}")
        if time.monotonic() >= end:
            detail = ("" if run is None else
                      f"\n--- stdout ---\n{run.output()}\n--- stderr ---\n{run.errors()}")
            raise AssertionError(f"nothing answered on port {port} within {deadline:g}s{detail}")
        time.sleep(0.1)
