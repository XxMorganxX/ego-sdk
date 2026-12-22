"""kb-run: host-native foreground supervisor — the supported cross-platform way
to run the service fleet (launchd/systemd are optional run-at-boot recipes).
Each service is `bash scripts/kb-svc.sh <name>`; kb-run adds restart-with-
backoff, line-prefixed output, and clean shutdown.

The supervising class, `Supervisor`, is shared with `kb serve`, which runs an
installed package where there is no checkout and so no kb-svc.sh: it passes its
own command and environment for each child, its own label, and asks for a child
that exits 0 to be left finished. Every default is what kb-run does.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from kb_core import logs

DEFAULT_SERVICES = (
    "backend", "frontend", "inference", "ingest",
    "reanalyze", "resolve", "consolidate", "mcp",
)
# `kb-run --tenant <slug>`: the per-tenant daemon set (matches kb-dev's TENANT_SERVICES).
TENANT_SERVICES = ("ingest", "reanalyze", "resolve", "consolidate")
_BACKOFF_START, _BACKOFF_CAP = 2, 30
_STOP_GRACE = 10   # seconds after a stop signal before escalating stragglers to SIGKILL
_FINAL_JOIN = 5    # seconds to let pump threads observe a SIGKILL'd child actually exit


def _repo_root() -> Path:
    # KB_Core/src/kb_core/run_stack.py -> parents[3] is the superproject root
    # (the directory holding KB_Core, KB_Frontend, KB_Inference, KB_MCP as
    # siblings), wherever this repo has actually been cloned.
    return Path(__file__).resolve().parents[3]


def _svc_script() -> str:
    override = os.environ.get("KB_RUN_SVC_SCRIPT")
    if override:
        return override
    return str(Path(__file__).resolve().parents[2] / "scripts" / "kb-svc.sh")


def _env_file_value(key: str) -> str | None:
    """Read a single `KEY=VALUE` line from `<repo_root>/KB_Core/.env`, if present.

    `.env` is normally sourced into the *children* kb-run spawns (kb-svc.sh does
    `set -a; source .env; set +a`), never into kb-run's own process — so
    `os.environ` alone can't see it here. This is a minimal, non-shell parse
    (strip quotes/whitespace, skip comments/blank lines) used only for the
    ollama preflight below; it deliberately does not source or evaluate the
    file.
    """
    env_path = _repo_root() / "KB_Core" / ".env"
    if not env_path.exists():
        return None
    try:
        lines = env_path.read_text().splitlines()
    except OSError:
        return None
    prefix = f"{key}="
    value: str | None = None
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or not line.startswith(prefix):
            continue
        value = line[len(prefix):].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
    return value


def _resolve_ollama_model() -> str:
    # Precedence: an explicit process env var beats KB_Core/.env, which beats
    # the hardcoded default — same order the README documents for kb-run.
    return (os.environ.get("OLLAMA_MODEL")
            or _env_file_value("OLLAMA_MODEL")
            or "gemma4:12b-it-q8_0")


def _child_env() -> dict[str, str]:
    """Env for each spawned `kb-svc.sh` child.

    KB_SUPERVISOR is always forced to "none" (healthcheck reads it). KB_REPO /
    KB_FRONTEND / KB_INFERENCE / KB_MCP_DIR are defaulted from this file's own
    on-disk location, but only when the caller hasn't already set them. kb-svc.sh
    derives the same defaults from its own location; passing them explicitly keeps
    every child on the checkout kb-run itself was started from.
    """
    root = _repo_root()
    env = {**os.environ, "KB_SUPERVISOR": "none"}
    for key, subdir in (
        ("KB_REPO", "KB_Core"),
        ("KB_FRONTEND", "KB_Frontend"),
        ("KB_INFERENCE", "KB_Inference"),
        ("KB_MCP_DIR", "KB_MCP"),
    ):
        if key not in os.environ:
            env[key] = str(root / subdir)
    return env


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _svc_command(name: str) -> list[str]:
    return ["bash", _svc_script(), name]


class Supervisor:
    """Run each named service as a child, prefix its output, restart it with
    backoff when it exits, and stop every child's process group on a signal.

    The keyword arguments are the seams another command needs to supervise
    children that are not kb-svc.sh services; left alone they give kb-run:

    - `command(name)` is the child's argv (default: `bash kb-svc.sh <name>`).
    - `env(name)` is the child's WHOLE environment (default: this process's own
      plus the checkout directories, see `_child_env`). Nothing is added to what
      it returns, so a caller that builds one decides everything the child sees.
    - `label` prefixes the supervisor's own lines.
    - `restart_clean_exit=False` treats a child that exits 0 as finished: it is
      not restarted, and `run()` returns once every child has finished. A daemon
      that exits 0 because it has nothing to do would otherwise be started again
      forever, and with no child left there would be nothing to wait for but a
      signal. A child that exits non-zero is restarted in both modes.

    A child that cannot be started at all (its interpreter is gone, the system
    is out of descriptors or memory) is reported and tried again with the same
    backoff as one that exited non-zero, in both modes.

    `run()` returns 0 after a stop signal. In the clean-exit mode it also
    returns 0 once every service has finished with status 0, and 1 when
    nothing is left running and some service did not finish that way.
    """

    def __init__(
        self,
        services: list[str],
        *,
        command: Callable[[str], list[str]] | None = None,
        env: Callable[[str], dict[str, str]] | None = None,
        label: str = "kb-run",
        restart_clean_exit: bool = True,
    ) -> None:
        self.services = services
        self.stopping = threading.Event()
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()
        # The services whose child exited 0 and was left finished. `run()` reads
        # it to tell "every child finished" from "every thread is gone".
        self.finished: set[str] = set()
        self._command = command if command is not None else _svc_command
        # Looked up at spawn time, not here, so a restart sees the environment as
        # it is then (and a test that replaces _child_env is honoured).
        self._env = env if env is not None else (lambda name: _child_env())
        self._label = label
        self._restart_clean_exit = restart_clean_exit

    def _pump(self, name: str) -> None:
        backoff = _BACKOFF_START
        while not self.stopping.is_set():
            try:
                proc = subprocess.Popen(
                    self._command(name),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    env=self._env(name), start_new_session=True,
                )
            except OSError as exc:
                # Nothing was started: the program is not there (a virtual
                # environment rebuilt under a running supervisor), or the system
                # has no descriptor or memory left for one more process. Left
                # unhandled this would end the thread, and the service with it,
                # without a line from the supervisor. It is a failed start like
                # any other: say so and try again.
                print(f"[{self._label}] cannot start {name}: {exc}; "
                      f"trying again in {backoff}s", flush=True)
                if self.stopping.wait(backoff):
                    return
                backoff = min(backoff * 2, _BACKOFF_CAP)
                continue
            with self.lock:
                self.procs[name] = proc
                # Close the race with _stop(): it sets `stopping` before taking
                # the lock, so if we registered after its signal sweep already
                # ran, self-signal here rather than leaking a process group
                # that nothing will ever signal again.
                if self.stopping.is_set():
                    _signal_group(proc, signal.SIGTERM)
            for line in proc.stdout:  # type: ignore[union-attr]
                print(f"[{name}] {line}", end="", flush=True)
            proc.wait()
            if self.stopping.is_set():
                return
            if proc.returncode == 0 and not self._restart_clean_exit:
                print(f"[{self._label}] {name} finished (exit 0); not restarting",
                      flush=True)
                with self.lock:
                    self.finished.add(name)
                return
            print(f"[{self._label}] restarting {name} in {backoff}s "
                  f"(exit {proc.returncode})", flush=True)
            if self.stopping.wait(backoff):
                return
            backoff = min(backoff * 2, _BACKOFF_CAP)

    def run(self) -> int:
        threads = [threading.Thread(target=self._pump, args=(s,), daemon=True)
                   for s in self.services]
        for t in threads:
            t.start()

        def _stop(signum, frame):
            # Signal handlers run on the main thread and can re-enter this
            # function mid-flight -- including while the main thread is
            # itself holding self.lock, here or in the straggler sweep
            # below (an impatient second Ctrl-C/kill is the most likely way
            # to land exactly there). threading.Lock is NOT reentrant, so a
            # naive re-entry would try to re-acquire a lock this same
            # thread already holds and hang forever, defeating the whole
            # point of a shutdown handler. `stopping` is only ever set here
            # (before the lock is touched), so once it's set every later
            # invocation is a guaranteed-safe no-op: the first pass already
            # signals every known proc. Do NOT remove this guard "to
            # simplify" -- it is load-bearing.
            if self.stopping.is_set():
                return
            self.stopping.set()
            with self.lock:
                for proc in self.procs.values():
                    if proc.poll() is None:
                        # Signal the whole process group, not just the direct
                        # child: kb-svc.sh's own TERM trap is installed only
                        # inside run(), so during its pre-run phases (uv sync,
                        # npm install/build) a plain proc.terminate() would
                        # only hit bash while an install-phase grandchild
                        # survives, holding the stdout pipe open forever.
                        _signal_group(proc, signal.SIGTERM)

        signal.signal(signal.SIGINT, _stop)
        signal.signal(signal.SIGTERM, _stop)
        if hasattr(signal, "SIGHUP"):
            # Without a controlling terminal (see start_new_session=True on
            # each child below), closing the terminal window/tab that
            # launched kb-run sends it SIGHUP, not SIGINT/SIGTERM. Handle it
            # the same way, or an ordinary "close the tab" orphans the whole
            # fleet. Guarded for platforms without SIGHUP (e.g. Windows).
            signal.signal(signal.SIGHUP, _stop)
        # With the default rule this is a plain wait for a stop signal: the thread
        # check is never evaluated, so kb-run waits exactly as it always has,
        # even with no service at all or a pump thread that died.
        while not self.stopping.is_set() and (
            self._restart_clean_exit or any(t.is_alive() for t in threads)
        ):
            time.sleep(0.2)
        if not self.stopping.is_set():
            # No thread is left (possible only when a clean exit is not
            # restarted), so no process is left to signal or to wait for. That
            # is a clean end only if every service finished with status 0. A
            # thread that ended any other way took its service with it, and
            # reporting that as success would call a dead fleet a clean stop.
            #
            # Read without the lock. Every pump thread is dead, so nothing else
            # writes `finished` any more. And `stopping` is still unset here: a
            # signal landing while this thread held the lock would pass `_stop`'s
            # guard, set `stopping` and then wait on the lock this same thread
            # holds, for ever (the hazard the `_stop` comment describes).
            lost = [s for s in self.services if s not in self.finished]
            if lost:
                print(f"[{self._label}] no service is running and {', '.join(lost)} "
                      "did not finish cleanly", flush=True)
                return 1
            return 0

        # Shared deadline across all threads, not `_STOP_GRACE` each — with N
        # services a per-thread timeout would let shutdown take up to N times
        # as long as intended.
        deadline = time.monotonic() + _STOP_GRACE
        for t in threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))

        stragglers = []
        with self.lock:
            for name, proc in self.procs.items():
                if proc.poll() is None:
                    stragglers.append(name)
                    _signal_group(proc, signal.SIGKILL)
        if stragglers:
            print(f"[{self._label}] escalating to SIGKILL: {', '.join(stragglers)}",
                  flush=True)
            for t in threads:
                t.join(timeout=_FINAL_JOIN)

        return 0


# kb-run's own name for the class, kept because main_with builds its supervisor
# through it and a test replaces it there.
_Runner = Supervisor


def main_with(argv: list[str] | None) -> int:
    ap = argparse.ArgumentParser(description="Run the KB service fleet in the foreground.")
    ap.add_argument("--only", help="comma-separated service subset")
    ap.add_argument("--except", dest="excluded", help="comma-separated services to skip")
    ap.add_argument("--tenant", help="run ONE tenant's daemon set (KB_TENANT=<slug>)")
    args = ap.parse_args(argv)
    if not Path(_svc_script()).is_file():
        # Installed from a wheel there is no scripts/ directory beside the
        # package, so every child would be a bash "No such file" error that the
        # supervisor restarts forever. Refuse before anything is started (or
        # pulled, or written to the environment) and name what runs the
        # services there.
        print("kb-run needs a repository checkout (it runs scripts/kb-svc.sh); "
              "from an installed package use `kb serve`", file=sys.stderr)
        return 2
    if args.tenant:
        # Children inherit it via _child_env(); kb-svc.sh's tenant mode does the rest.
        os.environ["KB_TENANT"] = args.tenant
        services = list(args.only.split(",")) if args.only else list(TENANT_SERVICES)
    else:
        services = list(args.only.split(",")) if args.only else list(DEFAULT_SERVICES)
    if args.excluded:
        skip = set(args.excluded.split(","))
        services = [s for s in services if s not in skip]
    if "inference" in services and not os.environ.get("KB_RUN_SKIP_PREFLIGHT"):
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        for model in (_resolve_ollama_model(), "qwen3-embedding:0.6b"):
            try:
                import json as _json
                import urllib.request

                tags = _json.load(urllib.request.urlopen(f"{base}/api/tags", timeout=5))
                names = {m.get("name") for m in tags.get("models", [])}
                if model not in names:
                    print(f"[kb-run] pulling ollama model {model} (first run only)")
                    subprocess.run(["ollama", "pull", model], check=False)
            except Exception as exc:  # ollama down: inference service will report it
                print(f"[kb-run] ollama preflight skipped: {exc}")
                break

    print(f"[kb-run] starting: {', '.join(services)} (Ctrl-C stops everything)")
    return _Runner(services).run()


def main() -> int:
    logs.configure_entry_point()
    return main_with(None)


if __name__ == "__main__":
    sys.exit(main())
