import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kb_core import run_stack

STUB = """#!/bin/bash
# stub kb-svc: 'flaky' exits once then runs; 'done' exits 0 every time;
# others run until killed
name="$1"
echo "start $name"
echo "envcheck KB_REPO=$KB_REPO KB_FRONTEND=$KB_FRONTEND KB_INFERENCE=$KB_INFERENCE KB_MCP_DIR=$KB_MCP_DIR"
echo "envcheck2 SERVICE=${SERVICE:-unset} KB_REPO=${KB_REPO:-unset}"
echo $$ > "$STUB_STATE/$name.pid"
if [[ "$name" == "flaky" && ! -f "$STUB_STATE/flaky-ran" ]]; then
  touch "$STUB_STATE/flaky-ran"; exit 1
fi
if [[ "$name" == "done" ]]; then exit 0; fi
trap 'exit 0' TERM INT
while true; do sleep 0.2; done
"""


def test_env_file_value_reads_key_ignores_comments_and_strips_quotes(tmp_path, monkeypatch):
    monkeypatch.setattr(run_stack, "_repo_root", lambda: tmp_path)
    (tmp_path / "KB_Core").mkdir()
    (tmp_path / "KB_Core" / ".env").write_text(
        "# a comment, ignored\n"
        "\n"
        "OTHER_VAR=not-this-one\n"
        "OLLAMA_MODEL=gemma4:26b\n"
        "QUOTED_VAR=\"has spaces\"\n"
    )
    assert run_stack._env_file_value("OLLAMA_MODEL") == "gemma4:26b"
    assert run_stack._env_file_value("QUOTED_VAR") == "has spaces"
    assert run_stack._env_file_value("MISSING_VAR") is None


def test_env_file_value_missing_file_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(run_stack, "_repo_root", lambda: tmp_path)
    assert run_stack._env_file_value("OLLAMA_MODEL") is None


def test_env_file_value_last_matching_line_wins(tmp_path, monkeypatch):
    # Mirrors `source`/`tail -1` semantics for a key set twice in one .env file.
    monkeypatch.setattr(run_stack, "_repo_root", lambda: tmp_path)
    (tmp_path / "KB_Core").mkdir()
    (tmp_path / "KB_Core" / ".env").write_text("OLLAMA_MODEL=first\nOLLAMA_MODEL=second\n")
    assert run_stack._env_file_value("OLLAMA_MODEL") == "second"


def test_resolve_ollama_model_env_var_overrides_env_file(tmp_path, monkeypatch):
    monkeypatch.setattr(run_stack, "_repo_root", lambda: tmp_path)
    (tmp_path / "KB_Core").mkdir()
    (tmp_path / "KB_Core" / ".env").write_text("OLLAMA_MODEL=from-env-file\n")
    monkeypatch.setenv("OLLAMA_MODEL", "from-process-env")
    assert run_stack._resolve_ollama_model() == "from-process-env"


def test_resolve_ollama_model_falls_back_to_env_file_then_default(tmp_path, monkeypatch):
    monkeypatch.setattr(run_stack, "_repo_root", lambda: tmp_path)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    (tmp_path / "KB_Core").mkdir()
    (tmp_path / "KB_Core" / ".env").write_text("OLLAMA_MODEL=from-env-file\n")
    assert run_stack._resolve_ollama_model() == "from-env-file"

    (tmp_path / "KB_Core" / ".env").unlink()
    assert run_stack._resolve_ollama_model() == "gemma4:12b-it-q8_0"


def _launch(tmp_path, services):
    stub = tmp_path / "stub-svc.sh"
    stub.write_text(STUB)
    stub.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "STUB_STATE": str(tmp_path),
           "KB_RUN_SVC_SCRIPT": str(stub),
           # None of these services is "inference", so the ollama preflight
           # never triggers today -- pin it off anyway so this suite stays
           # hermetic if that changes (no live /api/tags probe, no `ollama
           # pull` from a test run).
           "KB_RUN_SKIP_PREFLIGHT": "1"}
    return subprocess.Popen(
        [sys.executable, "-m", "kb_core.run_stack", "--only", services],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
        cwd=Path(__file__).parents[1],
    )


def _wait_for_pid(tmp_path, name, deadline_s=10):
    pid_file = tmp_path / f"{name}.pid"
    deadline = time.monotonic() + deadline_s
    while not pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert pid_file.exists(), f"stub never reported its pid for {name}"
    return int(pid_file.read_text().strip())


def test_prefixes_restarts_and_clean_shutdown(tmp_path):
    proc = _launch(tmp_path, "steady,flaky")
    time.sleep(4)  # enough for flaky's exit + first backoff restart
    proc.send_signal(signal.SIGINT)
    out, _ = proc.communicate(timeout=15)
    assert proc.returncode == 0
    assert "[steady] start steady" in out
    assert out.count("start flaky") >= 2          # restarted after exit
    assert "restarting flaky" in out
    # kb-run derives KB_REPO/KB_FRONTEND/KB_INFERENCE/KB_MCP_DIR from its own
    # on-disk location when the launching env hasn't already set them (a
    # clone can live anywhere). The env dict in _launch()
    # above deliberately omits them, so this exercises the "unset" path.
    root = Path(__file__).resolve().parents[2]
    assert (
        f"envcheck KB_REPO={root / 'KB_Core'} "
        f"KB_FRONTEND={root / 'KB_Frontend'} "
        f"KB_INFERENCE={root / 'KB_Inference'} "
        f"KB_MCP_DIR={root / 'KB_MCP'}"
    ) in out


def test_sigterm_exits_within_deadline_and_kills_children(tmp_path):
    proc = _launch(tmp_path, "steady")
    child_pid = _wait_for_pid(tmp_path, "steady")

    start = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=20)
    elapsed = time.monotonic() - start

    assert proc.returncode == 0
    assert elapsed <= 16, f"shutdown took {elapsed:.1f}s (expected within ~15s)"
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_double_sigterm_is_idempotent(tmp_path):
    """A second SIGTERM landing mid-shutdown must not hang kb-run.

    Review round 2 found a self-deadlock: _stop() is a signal handler that
    runs on (and can re-enter) the main thread, including while that same
    thread already holds self.lock (in _stop() itself, or in run()'s
    post-deadline straggler sweep) -- threading.Lock isn't reentrant, so an
    unguarded re-entry there would hang forever. The fix is an
    `if self.stopping.is_set(): return` guard as _stop()'s first statement.

    This test cannot deterministically land the second SIGTERM on the exact
    instant the main thread holds the lock -- Python signal delivery timing
    isn't controllable from here, so it doesn't prove the race is hit every
    run. What it does pin down: sending a second SIGTERM partway through an
    already-in-progress shutdown must still result in a clean exit with
    every child actually dead, on whatever timing this run happens to get.
    Before the guard, an unlucky run landing in the lock-held window would
    have hung this test at `communicate(timeout=20)` instead of passing.
    """
    proc = _launch(tmp_path, "steady")
    child_pid = _wait_for_pid(tmp_path, "steady")

    start = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    time.sleep(0.2)          # land the 2nd signal inside the shutdown window
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=20)
    elapsed = time.monotonic() - start

    assert proc.returncode == 0
    assert elapsed <= 16, f"shutdown took {elapsed:.1f}s (expected within ~15s)"
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="SIGHUP is POSIX-only")
def test_sighup_triggers_clean_shutdown(tmp_path):
    proc = _launch(tmp_path, "steady")
    child_pid = _wait_for_pid(tmp_path, "steady")

    start = time.monotonic()
    proc.send_signal(signal.SIGHUP)
    out, _ = proc.communicate(timeout=20)
    elapsed = time.monotonic() - start

    assert proc.returncode == 0
    assert elapsed <= 16, f"shutdown took {elapsed:.1f}s (expected within ~15s)"
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def test_run_stack_tenant_flag_selects_tenant_daemons_and_sets_env(monkeypatch):
    captured = {}

    class _FakeRunner:
        # Mirrors _Runner's real signature (services only). Each child's env is
        # _child_env(), built from os.environ at spawn time — capture it that way.
        def __init__(self, services):
            captured["services"] = list(services)
            captured["env"] = dict(run_stack._child_env())

        def run(self):
            return 0

    monkeypatch.setattr(run_stack, "_Runner", _FakeRunner)
    monkeypatch.setenv("KB_RUN_SKIP_PREFLIGHT", "1")
    # main_with writes os.environ["KB_TENANT"]; register the key so monkeypatch restores it.
    monkeypatch.setenv("KB_TENANT", "owner")
    assert run_stack.main_with(["--tenant", "alice"]) == 0
    assert captured["services"] == ["ingest", "reanalyze", "resolve", "consolidate"]
    assert captured["env"]["KB_TENANT"] == "alice"


# The supervisor as another command uses it: an argv and an environment of the
# caller's own for each child, the caller's label, and a child that exits 0
# treated as finished instead of restarted.
#
# Two service names stand for a child that never comes to exist: `ghost` is given a
# program that is not on disk, so starting it raises, and `broken` is given an
# environment whose builder raises, which ends its thread outright.
DRIVER = """
import sys
from kb_core.run_stack import Supervisor
stub, state, names = sys.argv[1], sys.argv[2], sys.argv[3].split(",")

def command(name):
    return [stub + ".absent", name] if name == "ghost" else ["bash", stub, name]

def env(name):
    if name == "broken":
        raise RuntimeError("no environment for broken")
    return {"PATH": "/usr/bin:/bin", "STUB_STATE": state, "SERVICE": name}

sys.exit(Supervisor(
    names, command=command, env=env,
    label="kb-serve", restart_clean_exit=False).run())
"""


def _supervise(tmp_path, services):
    stub = tmp_path / "stub-svc.sh"
    stub.write_text(STUB)
    stub.chmod(0o755)
    return subprocess.Popen(
        [sys.executable, "-c", DRIVER, str(stub), str(tmp_path), services],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={"PATH": "/usr/bin:/bin"}, cwd=Path(__file__).parents[1],
    )


def _kill_if_alive(proc):
    # A supervisor that outlives its test would otherwise keep running for the
    # rest of the session.
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=10)


def test_a_child_that_exits_zero_is_not_restarted(tmp_path):
    proc = _supervise(tmp_path, "done,steady")
    try:
        time.sleep(4)  # longer than the first backoff, so a restart would show
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=15)
    finally:
        _kill_if_alive(proc)
    assert proc.returncode == 0, out
    assert out.count("start done") == 1
    assert "[kb-serve] done finished (exit 0); not restarting" in out
    assert "restarting done" not in out
    assert "[steady] start steady" in out


def test_a_failed_child_is_restarted_under_the_given_label(tmp_path):
    proc = _supervise(tmp_path, "flaky,steady")
    try:
        time.sleep(4)  # enough for flaky's exit + first backoff restart
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=15)
    finally:
        _kill_if_alive(proc)
    assert out.count("start flaky") >= 2, out
    assert "[kb-serve] restarting flaky in 2s (exit 1)" in out
    assert "[kb-run]" not in out


def test_the_supervisor_returns_when_every_child_has_finished(tmp_path):
    # No signal is sent: once nothing is left to supervise there is nothing to
    # wait for, and waiting for a stop signal would hang the command forever.
    proc = _supervise(tmp_path, "done")
    try:
        assert proc.wait(timeout=10) == 0
    finally:
        _kill_if_alive(proc)


def test_a_child_that_cannot_be_started_is_reported_and_tried_again(tmp_path):
    # The program of `ghost` is not there, as an interpreter is not after its virtual
    # environment was rebuilt. That used to end the service's thread with a traceback
    # and no line from the supervisor; with `done` finished, no thread was then left
    # and the command exited 0, the status of a clean stop.
    proc = _supervise(tmp_path, "done,ghost")
    try:
        time.sleep(4)  # longer than the first backoff, so a second attempt shows
        still_running = proc.poll() is None
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=15)
    finally:
        _kill_if_alive(proc)
    assert still_running, out
    assert "[kb-serve] done finished (exit 0); not restarting" in out
    assert out.count("[kb-serve] cannot start ghost:") >= 2, out
    assert "trying again in 2s" in out and "trying again in 4s" in out
    assert "Traceback" not in out
    # Stopped by the signal, so this is the clean stop.
    assert proc.returncode == 0, out


def test_a_service_lost_without_finishing_is_not_a_clean_end(tmp_path):
    # `broken`'s thread ends on an error nothing handles. Once `done` has finished no
    # thread is left, and that is not "every child finished": one never ran.
    proc = _supervise(tmp_path, "done,broken")
    try:
        out, _ = proc.communicate(timeout=15)
    finally:
        _kill_if_alive(proc)
    assert proc.returncode == 1, out
    assert "[kb-serve] done finished (exit 0); not restarting" in out
    assert "[kb-serve] no service is running and broken did not finish cleanly" in out


# A supervisor whose only child finishes, with a stop signal sent to it at the moment it
# works out, on the main thread, which services did not finish: after every thread has
# ended and before `stopping` is set. The signal is raised from inside the membership
# test of `finished`, which only that check makes, and the handler runs before the test
# returns. Holding the (non-reentrant) lock across that check made the handler, which
# takes the same lock on the same thread, wait for itself for ever.
LATE_SIGNAL_DRIVER = """
import os, signal, sys, threading, time
from kb_core.run_stack import Supervisor

class Finished(set):
    raised = False

    def __contains__(self, name):
        if threading.current_thread() is threading.main_thread() and not Finished.raised:
            Finished.raised = True
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.2)  # the handler runs here, before this check returns
        return super().__contains__(name)

sup = Supervisor(["done"], command=lambda name: [sys.executable, "-c", "pass"],
                 env=lambda name: {"PATH": "/usr/bin:/bin"},
                 label="kb-serve", restart_clean_exit=False)
sup.finished = Finished()
code = sup.run()
print("raised" if Finished.raised else "not raised", flush=True)
sys.exit(code)
"""


def test_a_signal_while_the_finished_services_are_counted_does_not_hang(tmp_path):
    proc = subprocess.Popen(
        [sys.executable, "-c", LATE_SIGNAL_DRIVER],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={"PATH": "/usr/bin:/bin"}, cwd=Path(__file__).parents[1],
    )
    try:
        # A hang is the failure: the supervisor never returns.
        out, _ = proc.communicate(timeout=15)
    finally:
        _kill_if_alive(proc)
    assert "raised" in out and "not raised" not in out, out
    assert "[kb-serve] done finished (exit 0); not restarting" in out
    assert proc.returncode == 0, out


def test_each_child_gets_the_environment_built_for_it(tmp_path):
    proc = _supervise(tmp_path, "steady")
    try:
        _wait_for_pid(tmp_path, "steady")
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=20)
    finally:
        _kill_if_alive(proc)
    # The checkout directories kb-run hands its own children are not injected
    # when the caller builds the environment.
    assert "[steady] envcheck2 SERVICE=steady KB_REPO=unset" in out


def test_kb_run_still_restarts_a_child_that_exits_zero(tmp_path):
    proc = _launch(tmp_path, "done,steady")
    try:
        time.sleep(4)  # enough for done's exit + first backoff restart
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=15)
    finally:
        _kill_if_alive(proc)
    assert out.count("start done") >= 2, out
    assert "[kb-run] restarting done in 2s (exit 0)" in out


def test_kb_run_outside_a_checkout_names_kb_serve(tmp_path):
    # Without the service script every child is a bash error, which kb-run would
    # restart forever; the timeout is what ends this run in that case.
    result = subprocess.run(
        [sys.executable, "-m", "kb_core.run_stack", "--only", "steady"],
        capture_output=True, text=True, timeout=20, cwd=Path(__file__).parents[1],
        env={"PATH": "/usr/bin:/bin", "KB_RUN_SVC_SCRIPT": str(tmp_path / "absent.sh"),
             "KB_RUN_SKIP_PREFLIGHT": "1"},
    )
    assert result.returncode == 2
    assert "kb serve" in result.stderr
    assert "starting" not in result.stdout


def test_a_childs_json_records_reach_the_supervisors_stdout_with_the_services_prefix(
        tmp_path, capfd):
    """Documented in the logging recipe: the supervisor merges a child's stderr into its
    stdout, where each line is `[service] <line>`. With `KB_LOG_FORMAT=json` the child's
    records (on its stderr) therefore arrive on stdout, one per line, behind that prefix."""
    import json

    from kb_core.run_stack import Supervisor

    child = ("from kb_core import logs; import logging; logs.configure_entry_point(); "
             "logging.getLogger('kb_core.sync').info('pulled 4')")
    supervisor = Supervisor(
        ["ingest"], label="test",
        command=lambda name: [sys.executable, "-c", child],
        env=lambda name: {**os.environ, "KB_LOG_FORMAT": "json"},
        restart_clean_exit=False)
    assert supervisor.run() == 0
    out = capfd.readouterr()
    [line] = [ln for ln in out.out.splitlines() if ln.startswith("[ingest] ")]
    record = json.loads(line.removeprefix("[ingest] "))
    assert (record["level"], record["logger"], record["message"]) == (
        "INFO", "kb_core.sync", "pulled 4")
    assert "pulled 4" not in out.err
