"""What the output goldens are captured and compared with, for this package's entry points
and for the `kb` and `kb-mcp` commands of the sibling package (whose tests load this file
by path).

An entry point's default output is a contract with whoever reads it: an operator's log
files, a script that greps one, a shell that evaluates a command's stdout. A golden pins
that output per scenario, as four files in `output_goldens/`:

    <scenario>.stdout   what the run wrote to stdout, on a pipe of its own
    <scenario>.stderr   what it wrote to stderr, on a pipe of its own
    <scenario>.exit     its exit status
    <scenario>.merged   both streams on one pipe, unbuffered, in the order written

A scenario is run in a process of its own by the driver beside the test
(`output_scenarios.py <scenario>`), three ways: the two pipes; one pipe; and one file that
both streams share, buffered as Python buffers a file, which is how a service manager
that points both at one log file runs a daemon. The last is compared with `.merged` as a
sorted list of lines: buffering moves lines, it must not change or lose one.

**Environment.** Every run gets the same small environment and nothing of the shell's:
`COLUMNS=80`, `NO_COLOR=1`, `TZ=UTC`, `LC_ALL=C`, `PYTHONHASHSEED=0`, a `HOME` and a
working directory inside the test's temporary directory, `PATH`, and an inference server
address on a loopback port nothing listens on.

**Normalised before comparing** (`normalise`): the temporary directory, the database
address, clock times and dates, loopback ports, `[Errno N]` numbers, the file stem of the
newest migration, and traceback frames (the `Traceback (most recent call last):` line and
the exception line are kept; the frames between differ between Python versions).

**Dropped**: lines a third party writes, by the patterns a scenario declares in `drop`
(`UVICORN_LINES`, `MCP_LINES`): their text follows the locked version of that package.

**argparse.** A scenario whose output argparse formats (`--help`, a usage error) is
compared byte for byte only on the Python minor version the goldens were recorded with
(`output_goldens/RECORDED_WITH`); on another version the exit status and which streams
were written to are compared.

**Recording.** `KB_RECORD_GOLDENS=1` writes the files instead of comparing them. A golden
with no scenario, or a scenario with no golden, fails. A golden is re-recorded only when
its scenario is in the driver's `SURFACE_SCENARIOS` (output that follows the public
surface by design), in the commit that changes that surface.

The second half of this file is what a driver uses inside the scenario's process: how an
entry point is started, and the stand-ins that end a daemon by a clean exit raised from
inside it, never by a signal. A process that is killed loses whatever it had buffered,
and a daemon that prints without flushing would then lose lines in one capture only.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import runpy
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RECORD_SWITCH = "KB_RECORD_GOLDENS"
RECORDED_WITH = "RECORDED_WITH"
SUFFIXES = ("stdout", "stderr", "merged", "exit")

BASE_ENV = {"COLUMNS": "80", "NO_COLOR": "1", "TZ": "UTC", "LC_ALL": "C",
            "PYTHONHASHSEED": "0"}

# uvicorn's own lines: its level prefix is padded to nine characters, which no line of
# this code is ("WARNING: X is set" has one space after the colon).
UVICORN_LINES = (r"^INFO:     ", r"^WARNING:  ", r"^ERROR:    ")
# The mcp package's own log lines, as its root handler prints them (the message alone).
MCP_LINES = (r"^Processing request of type \w+$",
             r"^StreamableHTTP session manager (started|shutting down)$",
             r"^Created new transport with session ID: ",
             r"^Terminating session: ",
             r"^Starting MCP server ")

_TRACEBACK = "Traceback (most recent call last):"
_SUBSTITUTIONS = (
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}([.,]\d+)?)?"
                r"( ?(Z|[+-]\d{2}:?\d{2}))?"), "<date>"),
    (re.compile(r"\b\d{2}:\d{2}:\d{2}Z"), "<time>Z"),
    (re.compile(r"(127\.0\.0\.1|localhost):\d+"), r"\1:<port>"),
    (re.compile(r"\[Errno -?\d+\]"), "[Errno <n>]"),
)


@dataclass(frozen=True)
class Context:
    """What a scenario's `env` and `seed` are given: the run's own directory, a loopback
    port for a server the scenario starts, the database address (None for a scenario with
    none), and a second loopback port that nothing listens on."""
    tmp: Path
    port: int
    dsn: str | None = None
    dead_port: int = 0
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    """One pinned run.

    `run` is what the driver calls in the scenario's process. `env(context)` returns the
    variables the run adds to the base environment and may write the files they name.
    `seed(context, kb)` puts rows in the database first, in the test's process: nothing of
    the engine may run in the scenario's process before the entry point does. `drop` are
    the third-party line patterns, `subs` further (pattern, replacement) pairs, `argparse`
    marks output argparse formats, and `starts` names how the entry point is started
    ("module" for `python -m`, "main" for a console script)."""
    run: Callable[[], object]
    env: Callable[[Context], dict] | None = None
    seed: Callable[[Context, object], None] | None = None
    database: bool = False
    drop: tuple[str, ...] = ()
    subs: tuple[tuple[str, str], ...] = ()
    argparse: bool = False
    module: str | None = None
    starts: str | None = None


# ---- the test's side -----------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def environment(scenario: Scenario, context: Context) -> dict:
    """The whole environment of one run: the base, a home and a temporary directory of
    the run's own, PATH, and what the scenario adds."""
    home = context.tmp / "home"
    home.mkdir(exist_ok=True)
    env = {**BASE_ENV, "PATH": os.environ.get("PATH", ""), "HOME": str(home),
           "TMPDIR": str(context.tmp), "KB_OUTPUT_TMP": str(context.tmp),
           "KB_OUTPUT_PORT": str(context.port),
           # Never the inference server a developer may be running: a port nothing
           # listens on, unless the scenario starts a stand-in and names it instead.
           "KB_INFERENCE_URL": f"http://127.0.0.1:{context.dead_port}",
           # Without KB_DATABASE_URL the tenant registry builds the owner's address on
           # this port: port 1 reaches nothing.
           "DB_HOST_PORT": "1"}
    if scenario.database and context.dsn:
        env["KB_DATABASE_URL"] = context.dsn
    if scenario.env is not None:
        env.update(scenario.env(context))
    return env


def capture(driver: Path, name: str, env: dict, cwd: Path, mode: str) -> dict:
    """Run one scenario and return what it wrote: `{"stdout", "stderr", "exit"}` for mode
    "pipes", `{"merged", "exit"}` for "merged" (one pipe, unbuffered) and for "file" (one
    file both streams share, buffered as Python buffers a file)."""
    command = [sys.executable, str(driver), name]
    if mode == "pipes":
        done = subprocess.run(command, env=env, cwd=cwd, capture_output=True, timeout=120,
                              stdin=subprocess.DEVNULL)
        return {"stdout": done.stdout.decode(), "stderr": done.stderr.decode(),
                "exit": done.returncode}
    if mode == "merged":
        done = subprocess.run(command, env={**env, "PYTHONUNBUFFERED": "1"}, cwd=cwd,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
                              stdin=subprocess.DEVNULL)
        return {"merged": done.stdout.decode(), "exit": done.returncode}
    assert mode == "file", mode
    log = cwd / "service.log"
    with open(log, "wb") as handle:
        done = subprocess.run(command, env=env, cwd=cwd, stdout=handle, stderr=handle,
                              timeout=120, stdin=subprocess.DEVNULL)
    return {"merged": log.read_text(), "exit": done.returncode}


def normalise(text: str, scenario: Scenario, context: Context, newest: str) -> str:
    """`text` with everything that differs between two runs of the same code replaced or,
    for a third party's lines, dropped (see the module docstring)."""
    for found, shown in ((str(context.tmp.resolve()), "<tmp>"), (str(context.tmp), "<tmp>"),
                         (context.dsn, "<dsn>"), (newest, "<newest-migration>")):
        if found:
            text = text.replace(found, shown)
    dropped = [re.compile(pattern) for pattern in scenario.drop]
    out: list[str] = []
    in_frames = False
    for line in text.splitlines():
        if in_frames:
            if line.startswith(" ") or not line:
                continue
            in_frames = False
        if line.strip() == _TRACEBACK:
            in_frames = True
            out.append(line)
            continue
        for pattern, shown in _SUBSTITUTIONS:
            line = pattern.sub(shown, line)
        for pattern, shown in scenario.subs:
            line = re.sub(pattern, shown, line)
        if any(pattern.search(line) for pattern in dropped):
            continue
        out.append(line)
    return "".join(line + "\n" for line in out)


def recorded_with(goldens: Path) -> str:
    return (goldens / RECORDED_WITH).read_text().strip()


def this_python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def recording() -> bool:
    return os.environ.get(RECORD_SWITCH) == "1"


def compare(goldens: Path, name: str, scenario: Scenario, got: dict) -> None:
    """Hold `got` (normalised text per suffix, and the exit status) to the goldens of
    `name`, or write them when recording."""
    if recording():
        goldens.mkdir(exist_ok=True)
        (goldens / RECORDED_WITH).write_text(this_python() + "\n")
        for suffix, value in got.items():
            (goldens / f"{name}.{suffix}").write_text(
                f"{value}\n" if suffix == "exit" else value)
        return
    exact = not scenario.argparse or recorded_with(goldens) == this_python()
    for suffix, value in got.items():
        golden = (goldens / f"{name}.{suffix}").read_text()
        if suffix == "exit":
            assert value == int(golden), (
                f"{name}: exit status {value}, the golden says {golden.strip()}")
        elif exact:
            assert value == golden, f"{name}.{suffix} differs from its golden"
        else:
            # Another Python formats usage and help differently: which stream was
            # written to is still this code's.
            assert bool(value) == bool(golden), (
                f"{name}.{suffix}: written to on this Python and not in the golden, or "
                "the reverse")


def golden_files(goldens: Path) -> set[str]:
    return {path.name for path in goldens.iterdir()} if goldens.is_dir() else set()


def expected_files(names) -> set[str]:
    return {f"{name}.{suffix}" for name in names for suffix in SUFFIXES} | {RECORDED_WITH}


# ---- the driver's side ---------------------------------------------------------------------

def tmp() -> Path:
    return Path(os.environ["KB_OUTPUT_TMP"])


def port() -> int:
    return int(os.environ["KB_OUTPUT_PORT"])


def run_module(module: str, *args: str, name: str | None = None) -> None:
    """Start an entry point as `python -m <module>` starts it: the module is executed as
    `__main__`, so its `__name__` is not its dotted path. Leaves through SystemExit."""
    sys.argv = [name or module, *args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    raise SystemExit(0)


def run_main(module: str, *args: str, name: str | None = None) -> None:
    """Start an entry point as its console script starts it: import the module and
    `sys.exit(main())`. `name` is the script's name, which a command reads as its own
    from `sys.argv[0]`."""
    sys.argv = [name or module, *args]
    raise SystemExit(importlib.import_module(module).main())


def start(module: str, how: str, *args: str, name: str | None = None) -> None:
    """`run_module` for "module", `run_main` for "main": for a scenario whose body is
    shared by the two ways one daemon is started."""
    assert how in ("module", "main"), how
    (run_module if how == "module" else run_main)(module, *args, name=name)


_pools: list = []


def track_pools() -> None:
    """Remember every connection pool the scenario's process opens, so that
    `close_pools` can close them when the entry point has returned. A daemon is ended by
    a signal in real use and never reaches the end of the interpreter with a pool open;
    one that does waits five seconds per pool worker and psycopg_pool says so on stderr.
    Closing them here keeps that out of every capture and writes nothing."""
    import psycopg_pool

    made = psycopg_pool.ConnectionPool.__init__

    def init(self, *args, **kwargs):
        made(self, *args, **kwargs)
        _pools.append(self)

    psycopg_pool.ConnectionPool.__init__ = init


def close_pools() -> None:
    for pool in _pools:
        try:
            pool.close()
        except Exception:
            pass


def on_main_thread(stand_in: Callable, real: Callable) -> Callable:
    """`stand_in` for a call made on the main thread (the entry point's own), `real` for
    any other thread, such as a pool's workers."""
    def call(*args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            return stand_in(*args, **kwargs)
        return real(*args, **kwargs)
    return call


class _LaneIdle(BaseException):
    """Raised where a scheduler lane would wait for its next job: the lane has done one
    round of work."""


class _LaneEvent(threading.Event):
    def wait(self, timeout=None):
        raise _LaneIdle


class _LaneThread:
    """Stands where the ingest scheduler starts a thread per lane: the lane is kept and
    run later, on the main thread, one lane after another, so that the lines of three
    lanes come in one order."""
    held: list = []

    def __init__(self, *, target, daemon=None, name=None):
        self._target = target

    def start(self):
        self.held.append(self._target)


def one_round_of_lanes() -> None:
    """Make the ingest daemon do one round of each scheduler lane and then stop.

    The scheduler's own `run_lanes` and `IngestScheduler.run_forever` run unchanged, with
    two stand-ins in the scheduler module's namespace: a thread that is held instead of
    started, and an event whose wait says the lane is idle. Where the daemon's `main`
    parks its main thread (`threading.Event().wait()`), every held lane is run until its
    first idle wait, in the order the lanes were made, and `SystemExit(0)` is raised: a
    clean exit from inside the process, which flushes what was buffered."""
    import types

    import kb_core.ingest.scheduler as scheduler

    scheduler.threading = types.SimpleNamespace(Event=_LaneEvent, Thread=_LaneThread)
    real = threading.Event

    class Parked(real):
        def wait(self, timeout=None):
            caller = sys._getframe(1)
            if (timeout is None and caller.f_code.co_name == "main"
                    and caller.f_code.co_filename.endswith(
                        os.path.join("ingest", "daemon.py"))):
                run_held_lanes()
                raise SystemExit(0)
            return super().wait(timeout)

    threading.Event = Parked


def run_held_lanes() -> None:
    for lane in list(_LaneThread.held):
        try:
            lane()
        except _LaneIdle:
            pass


def serve_until(client: Callable[[object], None]) -> None:
    """End a uvicorn server from inside: when the next `uvicorn.Server` is made, a helper
    thread waits for it to have started, runs `client(server)` (the scenario's requests)
    and sets the server's `should_exit`, which is how uvicorn stops by itself."""
    import uvicorn

    made = uvicorn.Server.__init__

    def init(self, *args, **kwargs):
        made(self, *args, **kwargs)

        def drive():
            import time
            while not self.started:
                time.sleep(0.01)
            try:
                client(self)
            finally:
                self.should_exit = True

        threading.Thread(target=drive, daemon=True, name="scenario-client").start()

    uvicorn.Server.__init__ = init


def request(method: str, path: str, *, body: bytes | None = None,
            headers: dict | None = None, port_: int | None = None) -> tuple:
    """One HTTP request to the server under test on this run's port: `(status, headers,
    body)`. Standard library only, so nothing of a client library is logged."""
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port_ or port(), timeout=30)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        reply = conn.getresponse()
        return reply.status, dict(reply.getheaders()), reply.read()
    finally:
        conn.close()


class StubInference:
    """A loopback stand-in for the local inference server, inside the scenario's
    process: `/health` answers `health` (a dict, or an HTTP status to fail with) and
    `/embed` answers vectors `width` wide. It prints nothing."""

    def __init__(self, *, health=None, width: int = 1024, model: str = "example-embed"):
        stub = self
        self.health = {"ollama": "up", "model": "example-model",
                       "model_available": True} if health is None else health
        self.width = width
        self.model = model

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if isinstance(stub.health, int):
                    self._send(stub.health, {"detail": "unavailable"})
                else:
                    self._send(200, stub.health)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                texts = body.get("texts") or body.get("input") or []
                if isinstance(texts, str):
                    texts = [texts]
                vectors = [[1.0] + [0.0] * (stub.width - 1) for _ in texts]
                self._send(200, {"model": stub.model, "dim": stub.width,
                                 "count": len(vectors), "embeddings": vectors})

        class Quiet(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass

        self._server = Quiet(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
