"""kb-healthcheck's DB probe flags the silent-failure signals.

Regression guard: a provider outage stays hidden when nothing watches these signals.
"""
import json
import os
import sys

import psycopg
import pytest

from kb_core import healthcheck
from kb_core.domain import NodeRecord
from tests.schema_db import starting_in_public


def _test_dsn() -> str:
    return os.environ.get("KB_TEST_DATABASE_URL",
                          "postgresql://kb_test:kb_test@localhost:5433/kb_mcp_test")


def test_flags_stuck_failed_enrichment(kb):
    n = kb.upsert(NodeRecord(source="agent", external_id="f", type="note",
                             content="body", slug="f"))
    with kb._pool.connection() as c:
        c.execute("UPDATE nodes SET enrichment_status='failed' WHERE id=%s", (n.id,))
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["enrichment_failed"] >= 1
    assert any("enrichment_status='failed'" in p for p in problems)


def test_transient_failure_awaiting_auto_retry_is_not_a_problem(kb):
    # An inference timeout with attempts left is re-queued by the ingest daemon; paging
    # for it would be noise. It becomes a problem once retries are exhausted.
    n = kb.upsert(NodeRecord(source="agent", external_id="t", type="note",
                             content="body", slug="t"))
    kb.mark_enrichment_failed(n.id, error="InferenceError: inference call failed: timed out")
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["enrichment_failed"] == 1 and info["enrichment_retry_pending"] == 1
    assert not any("enrichment_status='failed'" in p for p in problems)

    for _ in range(2):
        kb.mark_enrichment_failed(n.id, error="InferenceError: inference call failed: timed out")
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["enrichment_retry_pending"] == 0
    assert any("1 node(s) stuck at enrichment_status='failed'" in p for p in problems)


def test_overdue_retry_candidate_counts_as_stuck(kb):
    # Past its backoff plus the grace period and still 'failed': the sweep is not running.
    n = kb.upsert(NodeRecord(source="agent", external_id="o", type="note",
                             content="body", slug="o"))
    kb.mark_enrichment_failed(n.id, error="InferenceError: inference call failed: timed out")
    with kb._pool.connection() as c:
        c.execute("UPDATE ingest_log SET at = at - interval '2 hours'")
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["enrichment_retry_pending"] == 0
    assert any("1 node(s) stuck at enrichment_status='failed'" in p for p in problems)


def test_last_hour_alarm_ignores_a_few_transient_failures_but_not_a_burst_or_other_errors(kb):
    def signals():
        problems, warnings, info = [], [], {}
        healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
        return [p for p in problems if "in the last hour" in p], info

    ids = [kb.upsert(NodeRecord(source="agent", external_id=f"b{i}", type="note",
                                content="body", slug=f"b{i}")).id for i in range(11)]
    for i in ids[:3]:
        kb.mark_enrichment_failed(i, error="InferenceError: inference call failed: timed out")
    paged, info = signals()
    assert paged == [] and info["enrichment_failed_transient_last_1h"] == 3

    for i in ids[3:10]:                                   # ten transient in the hour: a burst
        kb.mark_enrichment_failed(i, error="InferenceError: inference call failed: timed out")
    assert len(signals()[0]) == 1

    with kb._pool.connection() as c:
        c.execute("TRUNCATE ingest_log")
    kb.mark_enrichment_failed(ids[10], error="UniqueViolation: duplicate slug")
    assert len(signals()[0]) == 1                         # a structural failure still pages
    with kb._pool.connection() as c:
        c.execute("TRUNCATE ingest_log")
    kb.mark_enrichment_failed(ids[10])                    # and so does one with no reason
    assert len(signals()[0]) == 1


def test_clean_db_reports_no_problems(kb):
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["enrichment_failed"] == 0
    assert not any("enrichment_status='failed'" in p for p in problems)
    assert info["placeholder_concepts"] == 0


def _isolate_main(monkeypatch, tmp_path, notes: list) -> None:
    """Point main() at tmp files and stub EVERY probe that reads the machine it runs on:
    inference, launchd daemons, `claude auth status`, the tenant registry, and the log dir.
    Each test then supplies its own _db_signals. Stubbing only some of them made these
    tests pass on a dev Mac (claude logged in, inference up) and fail on CI, where the
    unstubbed claude-auth probe found no `claude` binary and reported a problem."""
    monkeypatch.setattr(healthcheck, "LOG_DIR", tmp_path)
    monkeypatch.setattr(healthcheck, "STATUS_FILE", tmp_path / "status.json")
    monkeypatch.setattr(healthcheck, "_notify", lambda t, m: notes.append((t, m)))
    monkeypatch.setattr(healthcheck, "_inference_signal", lambda p, i: None)
    monkeypatch.setattr(healthcheck, "_extension_signals", lambda p, i: None)
    monkeypatch.setattr(healthcheck, "_daemon_signals", lambda p, i: None)
    monkeypatch.setattr(healthcheck, "_claude_auth_signal", lambda p, w, i: None)
    monkeypatch.setattr(healthcheck, "_tenant_signals", lambda p, w, i: None)
    monkeypatch.setattr(healthcheck, "_log_signals", lambda p, i, r: None)


def test_warning_does_not_change_exit_code_and_notifies_once(tmp_path, monkeypatch):
    """A capacity warning is not a failure: exit stays 0, and it notifies only on the
    transition. Otherwise every scheduled run would re-alert for a corpus that cannot
    shrink, training Avery to ignore the notifications that mean something is down."""
    notes: list = []
    _isolate_main(monkeypatch, tmp_path, notes)
    monkeypatch.setattr(healthcheck, "_db_signals",
                        lambda p, w, i, dsn=None: w.append(("knn_slow", "kNN is slow")))
    monkeypatch.setattr(sys, "argv", ["kb-healthcheck"])

    healthcheck.main()                    # returns normally -> exit code 0
    assert len(notes) == 1

    status = json.loads((tmp_path / "status.json").read_text())
    assert status["verdict"] == "warnings"
    assert status["warnings"] == ["kNN is slow"]
    assert status["warning_keys"] == ["knn_slow"]
    assert status["problems"] == []

    healthcheck.main()                    # same warning, already in the status file
    assert len(notes) == 1                # still 1 -- no re-notification


def test_warning_message_change_with_same_key_does_not_renotify(tmp_path, monkeypatch):
    """The regression this fix exists to prevent: the kNN message embeds volatile numbers
    (duration, live eligible-vector count) that change on any ingest, so the rendered text
    differs run to run even when the underlying condition (the key) has not. Diffing on
    message text would re-notify every 15 minutes forever; diffing on the stable key must
    not."""
    notes: list = []
    _isolate_main(monkeypatch, tmp_path, notes)
    monkeypatch.setattr(sys, "argv", ["kb-healthcheck"])

    messages = iter([
        "concept kNN edge build is taking 5.2s (120 eligible vectors)",
        "concept kNN edge build is taking 5.4s (128 eligible vectors)",   # vector count moved
    ])
    monkeypatch.setattr(
        healthcheck, "_db_signals",
        lambda p, w, i, dsn=None: w.append(("knn_slow", next(messages))))

    healthcheck.main()
    assert len(notes) == 1

    healthcheck.main()                    # message text changed, key did not
    assert len(notes) == 1                # still 1 -- no re-notification

    status = json.loads((tmp_path / "status.json").read_text())
    assert status["warnings"] == ["concept kNN edge build is taking 5.4s (128 eligible vectors)"]


def test_problem_still_exits_nonzero_with_warnings_present(tmp_path, monkeypatch):
    """Both tiers firing in the same run is intentional (see main()'s comment): a fresh
    capacity warning must not be swallowed by an unrelated problem, so both notifications
    fire, and the status file's warnings must still be right for a file reader."""
    notes: list = []
    _isolate_main(monkeypatch, tmp_path, notes)
    monkeypatch.setattr(
        healthcheck, "_db_signals",
        lambda p, w, i, dsn=None: (w.append(("knn_slow", "slow")), p.append("broken")))
    monkeypatch.setattr(sys, "argv", ["kb-healthcheck"])

    try:
        healthcheck.main()
        raised = None
    except SystemExit as exc:
        raised = exc.code
    assert raised == 1
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["verdict"] == "problems"
    assert status["warnings"] == ["slow"]                      # the reader needs this right

    titles = [t for t, _ in notes]
    assert "KB capacity" in titles and "KB health: problems detected" in titles


def _seed_runs(kb, *knn_ms_values, status="done"):
    """Insert concept_runs rows oldest-first. A value of None writes a stats blob with no
    knn_ms key — the pre-change schema every existing row has."""
    with kb._pool.connection() as c:
        for v in knn_ms_values:
            stats = "{}" if v is None else json.dumps({"knn_ms": v})
            c.execute("INSERT INTO concept_runs (params, status, stats, finished_at) "
                      "VALUES ('{}'::jsonb, %s, %s::jsonb, now())", (status, stats))


def _probe(kb):
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    return problems, warnings, info


def test_fast_knn_build_is_silent(kb):
    _seed_runs(kb, 150.0, 162.0, 171.0)
    problems, warnings, info = _probe(kb)
    assert info["knn_ms"] == 162.0
    assert not any("kNN" in m for m in warnings + problems)


def test_slow_knn_build_warns_without_becoming_a_problem(kb):
    _seed_runs(kb, 6000.0, 7000.0, 8000.0)
    problems, warnings, info = _probe(kb)
    assert len(warnings) == 1
    key, msg = warnings[0]
    assert key == "knn_slow"
    assert "memory_knn_edges is O(n" in msg
    assert "7.0s" in msg
    assert not any("kNN" in p for p in problems)


def test_very_slow_knn_build_escalates_to_a_problem(kb):
    _seed_runs(kb, 61_000.0, 62_000.0, 63_000.0)
    problems, warnings, info = _probe(kb)
    assert any("memory_knn_edges is O(n" in p for p in problems)
    assert warnings == []


def test_runs_without_knn_ms_never_warn(kb):
    """Every concept_runs row predates this change. A missing key must stay silent --
    a capacity alarm that really means 'old schema' is the failure to avoid."""
    _seed_runs(kb, None, None, None)
    problems, warnings, info = _probe(kb)
    assert "knn_ms" not in info
    assert not any("kNN" in m for m in warnings + problems)


def test_a_single_slow_run_cannot_trip_the_warning(kb):
    """Median of 3, not the latest: a run slow because the machine was busy must not fire
    a notification that cannot be un-sent."""
    _seed_runs(kb, 200.0, 200.0, 90_000.0)
    problems, warnings, info = _probe(kb)
    assert info["knn_ms"] == 200.0
    assert warnings == [] and not any("kNN" in p for p in problems)


def test_failed_runs_are_ignored(kb):
    _seed_runs(kb, 90_000.0, status="failed")
    problems, warnings, info = _probe(kb)
    assert "knn_ms" not in info


def test_notify_does_not_emit_unicode_escapes_to_osascript(monkeypatch):
    """AppleScript has no \\u escape, so json.dumps' default ensure_ascii=True turns any
    non-ASCII character into a hard `syntax error (-2741)` and the notification silently
    never displays — osascript exits 0 and subprocess.run has no check=True, so nothing
    reports the failure. Most real alert text carries an em-dash, so this killed the
    macOS channel for exactly the messages that matter.

    _notify only shells osascript when sys.platform == "darwin" (KB_SUPERVISOR/platform
    portability) — pin the platform so this test exercises that path regardless
    of the runner OS; CI runs on ubuntu-latest, where the branch would otherwise be
    skipped and `calls` would stay empty."""
    monkeypatch.setattr(healthcheck.sys, "platform", "darwin")
    calls: list = []
    monkeypatch.setattr(healthcheck.subprocess, "run",
                        lambda argv, **kw: calls.append(argv))
    monkeypatch.delenv("KB_PUSHOVER_TOKEN", raising=False)
    monkeypatch.delenv("KB_PUSHOVER_USER", raising=False)

    healthcheck._notify("KB capacity", 'kNN build 6.2s — O(n^2) "q" back\\slash')

    script = calls[0][2]
    assert "\\u" not in script                    # the bug: — breaks AppleScript
    assert "—" in script                          # the literal character survives
    assert '\\"q\\"' in script                    # quotes still escaped for AppleScript
    assert "back\\\\slash" in script              # backslashes still escaped


def _auth_signal(monkeypatch, level, days_left=None):
    from kb_core import healthcheck
    monkeypatch.setattr(healthcheck, "claude_auth_status",
                        lambda: {"level": level, "logged_in": level != "out",
                                 "days_left": days_left,
                                 "expires_at": "2026-09-07T19:32:44+00:00",
                                 "email": "m@example.com"})
    problems, warnings, info = [], [], {}
    healthcheck._claude_auth_signal(problems, warnings, info)
    return problems, warnings, info


def test_signed_out_is_a_problem(monkeypatch):
    problems, warnings, _ = _auth_signal(monkeypatch, "out")
    assert problems and not warnings          # problems notify every run


def test_critical_is_a_problem(monkeypatch):
    problems, warnings, _ = _auth_signal(monkeypatch, "critical", 1.2)
    assert problems and not warnings


def test_warn_is_a_warning_keyed_without_digits(monkeypatch):
    problems, warnings, _ = _auth_signal(monkeypatch, "warn", 6.4)
    assert not problems and len(warnings) == 1
    key, message = warnings[0]
    assert key == "claude_auth_expiring"
    # A key carrying the day count would mint a new key daily and re-notify forever
    # — the bug healthcheck's own kNN comment documents.
    assert not any(c.isdigit() for c in key)
    assert "6.4" in message                    # the number belongs in the message


def test_ok_is_silent(monkeypatch):
    problems, warnings, info = _auth_signal(monkeypatch, "ok", 20.0)
    assert not problems and not warnings
    assert info["claude_auth"]["level"] == "ok"


def _signal_from_the_cli(monkeypatch, stub_claude):
    """The signal with nothing replaced but the `claude` it asks: the stand-in, named the
    way an operator names the provider's command. The routing is the shipped one, which
    sends the completion tasks to claude-cli."""
    from kb_core import healthcheck
    monkeypatch.delenv("KB_INFERENCE_ROUTING", raising=False)
    monkeypatch.setenv("KB_CLAUDE_CLI_BIN", str(stub_claude.path))
    problems, warnings, info = [], [], {}
    healthcheck._claude_auth_signal(problems, warnings, info)
    return problems, warnings, info


def _in(days: float) -> str:
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()


def test_the_signal_reads_the_end_of_the_sign_in_from_the_cli(monkeypatch, stub_claude):
    """End to end over `claude auth status`: the key and the wording are the ones the
    notification has always had, and the date is the one the CLI reported."""
    stub_claude.signed_in(loginExpiresAt=_in(5.04))
    problems, warnings, info = _signal_from_the_cli(monkeypatch, stub_claude)
    assert not problems and len(warnings) == 1
    key, message = warnings[0]
    assert key == "claude_auth_expiring"
    assert message.startswith("claude auth expires in 5.0 days (")
    assert message.endswith(") — run `claude auth login`")
    assert _in(5.04)[:10] in message
    assert info["claude_auth"]["level"] == "warn"

    stub_claude.signed_in(loginExpiresAt=_in(1.5))
    problems, warnings, info = _signal_from_the_cli(monkeypatch, stub_claude)
    assert not warnings and len(problems) == 1
    assert problems[0].startswith("claude auth expires in 1.5 days (")
    assert info["claude_auth"]["level"] == "critical"

    stub_claude.signed_out()
    problems, warnings, info = _signal_from_the_cli(monkeypatch, stub_claude)
    assert problems == ["claude auth is signed out — enrichment will strand until "
                        "`claude auth login`"] and not warnings
    assert info["claude_auth"] == {"level": "out", "days_left": None}
    assert [call["mode"] for call in stub_claude.calls()] == ["auth status"] * 3


@pytest.mark.parametrize("report", [
    {"loginExpiresAt": None}, {}, {"method": "oauth_token"},
], ids=["null", "absent", "a-token"])
def test_the_signal_is_silent_for_an_unknown_end_of_sign_in(
        monkeypatch, stub_claude, report):
    """A signed-in CLI that gives no end of sign-in (a token install has none): no
    problem and no warning, on every run."""
    stub_claude.signed_in(**report)
    problems, warnings, info = _signal_from_the_cli(monkeypatch, stub_claude)
    assert not problems and not warnings
    assert info["claude_auth"] == {"level": "ok", "days_left": None}


@pytest.mark.parametrize("days", [0.5, -0.1], ids=["twelve-hours-ahead", "past"])
def test_an_end_within_a_day_is_a_warning_under_the_same_key_and_never_a_problem(
        monkeypatch, stub_claude, days):
    """A signed-in CLI whose date is hours ahead, or past. That is a login in its last
    day, or what the field would always say if it were the access token's. So it is
    never a problem, which notifies on every run and would repeat for ever under the
    second reading; and it is not silence, which under the first would call a login
    about to end healthy. It is the warning, under the key the seven-day notice has, so
    it notifies on the run where it first appears."""
    stub_claude.signed_in(loginExpiresAt=_in(days))
    problems, warnings, info = _signal_from_the_cli(monkeypatch, stub_claude)
    assert not problems and len(warnings) == 1
    key, message = warnings[0]
    assert key == "claude_auth_expiring"
    assert message.startswith(
        "claude auth status gives an end of sign-in less than a day ahead, or past (")
    assert message.endswith(") — run `claude auth login`")
    assert _in(days)[:10] in message
    assert info["claude_auth"]["level"] == "warn"
    assert info["claude_auth"]["days_left"] == pytest.approx(days, abs=0.01)


def test_provider_pause_is_a_warning_not_a_problem(kb):
    from datetime import datetime, timedelta, timezone
    kb.pause_provider("claude-cli",
                      until=datetime.now(timezone.utc) + timedelta(hours=2),
                      reason="session limit")
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert not any("paused" in p for p in problems)
    assert any(key == "provider_paused_claude-cli" for key, _ in warnings)
    [p] = info["provider_pauses"]
    assert p["provider"] == "claude-cli" and "session limit" in p["reason"]


def test_stale_processing_keys_on_activity_not_queue_age(kb, pool):
    from kb_core.domain import NodeRecord
    # A note of an ingested source, which has no node_processing row until queued (a note
    # an agent writes is queued, and so given that row, by the write itself).
    n = kb.upsert(NodeRecord(source="notes", external_id="sp1", type="note",
                             content="c", slug="sp1", parent_path=""))
    # Re-driven pile shape (a past false alarm): queued days ago, touched now.
    with pool.connection() as conn:
        conn.execute(
            """INSERT INTO node_processing (node_id, task, status, queued_at, updated_at)
               VALUES (%s, 'enrichment', 'processing',
                       now() - interval '2 days', now())""", (n.id,))
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["stale_processing"] == 0
    assert not any("stuck 'processing'" in p for p in problems)
    # The genuinely-stuck shape — updated_at ALSO old — must still fire.
    with pool.connection() as conn:
        conn.execute("UPDATE node_processing SET updated_at = now() - interval '2 days' "
                     "WHERE node_id = %s AND task = 'enrichment'", (n.id,))
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["stale_processing"] == 1


def test_daemon_signals_skipped_without_launchd(monkeypatch):
    """_SUPERVISOR is read at import time from KB_SUPERVISOR, so proving 'none' is honored
    requires reloading the module after setting it -- same hazard as _LABEL_PREFIX (see
    test_label_prefix_env). The first reload must stay inside the try: if the assertion
    below it fails, the finally still restores the launchd-default module for every later
    test in the process."""
    monkeypatch.setenv("KB_SUPERVISOR", "none")
    import importlib

    from kb_core import healthcheck
    try:
        importlib.reload(healthcheck)
        problems, info = [], {}
        called = []
        monkeypatch.setattr(healthcheck.subprocess, "run",
                            lambda *a, **k: called.append(a) or type("R", (), {"stdout": ""})())
        healthcheck._daemon_signals(problems, info)
        assert called == [] and problems == []
    finally:
        monkeypatch.undo()
        importlib.reload(healthcheck)


def test_notify_no_osascript_off_macos(monkeypatch):
    from kb_core import healthcheck
    monkeypatch.setattr(healthcheck.sys, "platform", "linux")
    monkeypatch.delenv("KB_PUSHOVER_TOKEN", raising=False)
    monkeypatch.delenv("KB_PUSHOVER_USER", raising=False)
    called = []
    monkeypatch.setattr(healthcheck.subprocess, "run", lambda *a, **k: called.append(a))
    healthcheck._notify("t", "m")
    assert called == []


def test_label_prefix_env(monkeypatch):
    """_LABEL_PREFIX is read at import time from KB_SERVICE_PREFIX, so proving the env
    var is honored requires reloading the module after setting it — the same hazard as
    dashboard/api/app.py's _ALLOWED_ORIGINS (see test_dashboard_csrf.py). The first
    reload must stay inside the try: if the assertion below it fails, the `finally`
    still restores the un-prefixed module for every later test in the process."""
    monkeypatch.setenv("KB_SERVICE_PREFIX", "com.example.kb")
    import importlib

    from kb_core import healthcheck
    try:
        importlib.reload(healthcheck)
        assert healthcheck._LABEL_PREFIX == "com.example.kb"
    finally:
        monkeypatch.undo()
        importlib.reload(healthcheck)


def _sized_log(tmp_path, name: str, size: int):
    """A log file of exactly `size` bytes. Sparse (truncate, not write) — the thresholds
    are tens of MB and only st_size is read."""
    log = tmp_path / name
    log.write_bytes(b"")
    os.truncate(log, size)
    return log


def test_a_log_big_enough_to_warn_is_one_that_rotate_can_actually_rotate(tmp_path,
                                                                        monkeypatch):
    """The warn threshold and the rotate cap must be the same number.

    If they differ (say 50 MB and 100 MB), a log in between nags on every run with
    "run `kb-healthcheck --rotate`" — naming a remedy that cannot touch it, because
    _log_signals only rotates ABOVE the cap. Whatever the numbers become, a log
    the check complains about has to be a log the advice it prints actually rotates.
    """
    monkeypatch.setattr(healthcheck, "LOG_DIR", tmp_path)
    monkeypatch.setattr(healthcheck, "_SUPERVISOR", "none")   # no launchctl kickstart
    _sized_log(tmp_path, "ingest.log", healthcheck.LOG_WARN_BYTES + 1)

    problems, info = [], {}
    healthcheck._log_signals(problems, info, rotate=True)

    assert info.get("rotated") == ["ingest.log"]
    assert problems == []
    assert (tmp_path / "ingest.log.1").exists()


def test_an_oversized_log_still_warns_when_rotate_is_not_asked_for(tmp_path, monkeypatch):
    """Lowering the cap must not silence the plain (no --rotate) run: that warning is the
    only thing that tells a human the log is growing. It must also not rotate behind their
    back — a rename here would restart the owning daemon without being asked."""
    monkeypatch.setattr(healthcheck, "LOG_DIR", tmp_path)
    monkeypatch.setattr(healthcheck, "_SUPERVISOR", "none")
    _sized_log(tmp_path, "ingest.log", healthcheck.LOG_WARN_BYTES + 1)

    problems, info = [], {}
    healthcheck._log_signals(problems, info, rotate=False)

    assert any("ingest.log" in p and "unrotated" in p for p in problems)
    assert "rotated" not in info
    assert not (tmp_path / "ingest.log.1").exists()


def test_claude_auth_is_not_checked_when_nothing_routes_to_claude_cli(monkeypatch, tmp_path):
    from kb_core import healthcheck
    from kb_core.inference_routing import TASKS
    p = tmp_path / "inference.toml"
    p.write_text("".join(f'[task.{n}]\nprovider = "local"\n' for n in TASKS))
    monkeypatch.setenv("KB_INFERENCE_ROUTING", str(p))
    monkeypatch.setattr(healthcheck, "claude_auth_status",
                        lambda: pytest.fail("probed claude auth with no claude-cli task"))
    problems, warnings, info = [], [], {}
    healthcheck._claude_auth_signal(problems, warnings, info)
    assert not problems and not warnings
    assert info["claude_auth"]["level"] == "unused"


# The inference signal follows the routing. Every address below is a loopback server this
# file started, or the address of one after it was closed ("nothing listens here"), and
# each is put in the environment before the signal runs, so the signal never asks a
# server the test did not start. The fake answers a GET with an error status, which is an
# answer: the endpoint is there.

def test_inference_is_not_probed_when_nothing_routes_to_the_local_server(monkeypatch,
                                                                         tmp_path):
    from tests.fake_embeddings import fake_embeddings
    from tests.test_inference_probe import remote_only
    with fake_embeddings() as remote:
        with fake_embeddings() as gone:
            closed = gone.url
        monkeypatch.setenv("KB_INFERENCE_ROUTING", remote_only(tmp_path, remote.openai_url))
        monkeypatch.setenv("KB_INFERENCE_URL", closed)
        monkeypatch.setenv("KB_EMBED_API_KEY", "not-a-real-key")
        problems, info = [], {}
        healthcheck._inference_signal(problems, info)
    assert problems == []
    assert info["inference"] == "unused"
    assert info["embedder"] == "ok"
    # Asking whether the endpoint is there sends it nothing to embed.
    assert remote.requests == []


def test_an_unreachable_remote_embedder_is_a_problem(monkeypatch, tmp_path):
    from tests.fake_embeddings import fake_embeddings
    from tests.test_inference_probe import remote_only
    with fake_embeddings() as gone:
        closed = gone.url
    monkeypatch.setenv("KB_INFERENCE_ROUTING", remote_only(tmp_path, closed + "/v1"))
    monkeypatch.setenv("KB_INFERENCE_URL", closed)
    monkeypatch.setenv("KB_EMBED_API_KEY", "not-a-real-key")
    problems, info = [], {}
    healthcheck._inference_signal(problems, info)
    (problem,) = problems
    assert problem.startswith("embedding endpoint")
    assert closed in problem and closed.startswith("http://127.0.0.1:")
    assert "not-a-real-key" not in problem
    assert info["inference"] == "unused"
    assert info["embedder"].startswith("error: ")
    assert "not-a-real-key" not in info["embedder"]


def test_a_remote_embedder_that_refuses_the_key_is_a_problem(monkeypatch, tmp_path):
    from tests.fake_embeddings import fake_embeddings
    # The fake answers every GET the same way, so the refusal comes from the probe tests'
    # own server, which answers a path with the status it was given.
    from tests.test_inference_probe import _Server, remote_only
    with _Server({"/v1/models": 401}) as remote:
        with fake_embeddings() as gone:
            closed = gone.url
        monkeypatch.setenv("KB_INFERENCE_ROUTING", remote_only(tmp_path, remote.url + "/v1"))
        monkeypatch.setenv("KB_INFERENCE_URL", closed)
        monkeypatch.setenv("KB_EMBED_API_KEY", "not-a-real-key")
        problems, info = [], {}
        healthcheck._inference_signal(problems, info)
    assert problems == [f"embedding endpoint {remote.url}/v1/models refused the key (HTTP 401)"]


@pytest.mark.parametrize("routing", ["shipped", "absent"])
def test_the_shipped_routing_and_an_unreadable_one_still_probe_the_local_server(
        monkeypatch, tmp_path, routing):
    from tests.fake_embeddings import fake_embeddings
    from tests.test_inference_probe import ROOT
    path = ROOT / "inference.toml" if routing == "shipped" else tmp_path / "absent.toml"
    with fake_embeddings() as gone:
        closed = gone.url
    monkeypatch.setenv("KB_INFERENCE_ROUTING", str(path))
    monkeypatch.setenv("KB_INFERENCE_URL", closed)
    problems, info = [], {}
    healthcheck._inference_signal(problems, info)
    (problem,) = problems
    assert problem.startswith("inference server unreachable at http://127.0.0.1:")
    assert closed in problem
    assert "embedder" not in info


def test_the_inference_signal_reads_the_routing_file_a_config_names(monkeypatch, tmp_path):
    """A `kb.toml` that relocates the routing file decides this signal as it decides the
    daemons'; one that cannot be read leaves the signal probing, as it did before."""
    from tests.fake_embeddings import fake_embeddings
    from tests.test_inference_probe import ROOT, remote_only
    with fake_embeddings() as remote:
        with fake_embeddings() as gone:
            closed = gone.url
        config = tmp_path / "kb.toml"
        config.write_text('[database]\nurl = { env = "HOST_DATABASE_URL" }\n[files]\n'
                          f'inference = "{remote_only(tmp_path, remote.openai_url)}"\n',
                          encoding="utf-8")
        # The variable names the shipped routing, which embeds locally; the config wins.
        monkeypatch.setenv("KB_INFERENCE_ROUTING", str(ROOT / "inference.toml"))
        monkeypatch.setenv("KB_INFERENCE_URL", closed)
        monkeypatch.setenv("KB_EMBED_API_KEY", "not-a-real-key")
        monkeypatch.setenv("KB_CONFIG", str(config))
        problems, info = [], {}
        healthcheck._inference_signal(problems, info)
        assert problems == [] and info == {"inference": "unused", "embedder": "ok"}

        monkeypatch.setenv("KB_CONFIG", str(tmp_path / "absent-kb.toml"))
        problems, info = [], {}
        healthcheck._inference_signal(problems, info)
    (problem,) = problems
    assert problem.startswith("inference server unreachable at http://127.0.0.1:")


def test_dsn_never_falls_back_to_a_literal_superuser_password():
    with pytest.raises(RuntimeError, match="no database credentials"):
        healthcheck._dsn({})
    with pytest.raises(RuntimeError):
        healthcheck._dsn({"POSTGRES_USER": "kb"})                 # no password: refuse


def test_dsn_prefers_the_url_then_the_app_role_like_kb_svc():
    from psycopg.conninfo import conninfo_to_dict
    assert healthcheck._dsn({"KB_DATABASE_URL": "postgresql://a:b@h/d"}) == \
        "postgresql://a:b@h/d"
    info = conninfo_to_dict(healthcheck._dsn({
        "KB_APP_USER": "kb_app", "KB_APP_PASSWORD": "p@ss/word",
        "POSTGRES_USER": "kb", "POSTGRES_PASSWORD": "super", "DB_HOST_PORT": "5544"}))
    assert info == {"host": "localhost", "port": "5544", "dbname": "kb_mcp",
                    "user": "kb_app", "password": "p@ss/word"}


# ---- KB_HEALTHCHECK_EXTENSIONS ----------------------------------------------------------

def test_extensions_run_in_order_and_report_problems(tmp_path, monkeypatch):
    a = tmp_path / "a.py"
    a.write_text("def signals(problems, info):\n"
                 "    info['ext_a'] = 'ran'\n"
                 "    problems.append('service x is not answering')\n")
    b = tmp_path / "b.py"
    b.write_text("def signals(problems, info):\n    info['ext_b'] = 'ran'\n")
    monkeypatch.setenv("KB_HEALTHCHECK_EXTENSIONS", f"{a}:{b}")
    problems, info = [], {}
    healthcheck._extension_signals(problems, info)
    assert problems == ["service x is not answering"]
    assert info == {"ext_a": "ran", "ext_b": "ran"}


def test_a_missing_or_broken_extension_is_a_problem_not_a_crash(tmp_path, monkeypatch):
    broken = tmp_path / "broken.py"
    broken.write_text("def signals(problems, info):\n    raise RuntimeError('boom')\n")
    ok = tmp_path / "ok.py"
    ok.write_text("def signals(problems, info):\n    info['ok'] = True\n")
    monkeypatch.setenv("KB_HEALTHCHECK_EXTENSIONS",
                       f"{tmp_path / 'missing.py'}:{broken}::{ok}")
    problems, info = [], {}
    healthcheck._extension_signals(problems, info)
    assert len(problems) == 2
    assert "missing.py failed" in problems[0] and "not found" in problems[0]
    assert "broken.py failed: boom" in problems[1]
    assert info == {"ok": True}                           # the next one still ran


def test_relative_extension_paths_resolve_against_the_checkout_root(monkeypatch):
    root = healthcheck.Path(healthcheck.__file__).resolve().parents[3]
    monkeypatch.setenv("KB_HEALTHCHECK_EXTENSIONS", "no/such/probe.py")
    problems, info = [], {}
    healthcheck._extension_signals(problems, info)
    assert str(root / "no/such/probe.py") in problems[0]


def test_no_extensions_configured_is_silent(monkeypatch):
    monkeypatch.delenv("KB_HEALTHCHECK_EXTENSIONS", raising=False)
    problems, info = [], {}
    healthcheck._extension_signals(problems, info)
    assert problems == [] and info == {}


# ---- the engine's schema ------------------------------------------------------------------

# Both tests below start their session in `public` (`starting_in_public`): the suite's role
# may be named like the engine schema, and would then find the engine's tables by accident,
# with or without the schema argument.

def test_db_signals_read_the_engine_schema(schema_db):
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=starting_in_public(schema_db.url),
                            schema="kb", mode="managed")
    assert info["enrichment_failed"] == 0 and info["stale_processing"] == 0
    assert not any("stuck" in p for p in problems)


def test_db_signals_without_the_schema_cannot_see_the_engine(schema_db):
    """The control for the test above: the same database, probed as a public install."""
    with pytest.raises(psycopg.errors.UndefinedTable):
        healthcheck._db_signals([], [], {}, dsn=starting_in_public(schema_db.url),
                                schema="public", mode="managed")


def test_db_signals_default_to_a_public_install(kb, monkeypatch):
    from kb_core import db
    seen = {}
    real = db.connect

    def recording(conninfo, **kwargs):
        seen.update(kwargs)
        return real(conninfo, **kwargs)
    monkeypatch.setattr(db, "connect", recording)
    healthcheck._db_signals([], [], {}, dsn=_test_dsn())
    assert seen == {"schema": "public", "mode": "managed", "connect_timeout": 5}


# ---- [database] migrate = "manual" ------------------------------------------------------

def _manual_install(monkeypatch, tmp_path, setting):
    """Point this process at a kb.toml that says `[database] migrate = <setting>` ("" for
    a file without the key), or at none for None."""
    monkeypatch.delenv("KB_TENANT", raising=False)
    monkeypatch.delenv("KB_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    if setting is not None:
        line = f'migrate = "{setting}"\n' if setting else ""
        config = tmp_path / "kb.toml"
        config.write_text(f'[database]\nschema = "public"\n{line}')
        monkeypatch.setenv("KB_CONFIG", str(config))


def test_under_manual_a_stale_schema_is_one_problem_that_names_the_migrations(
        stale_db, tmp_path, monkeypatch):
    """No service starts on this schema, so the health check says so in the words the
    services use: the missing versions and the command that applies them. It is the first
    thing the probe reports, whatever a later statement makes of the older tables, and
    the probe applies nothing."""
    from kb_core.db import MigrationsPending, applied_versions, connect
    _manual_install(monkeypatch, tmp_path, "manual")
    problems, warnings, info = [], [], {}
    try:
        healthcheck._db_signals(problems, warnings, info, dsn=stale_db.url)
    except psycopg.Error:
        pass            # a statement written for the current schema; main reports it too
    assert problems[0] == ("the services refuse to start: "
                           + str(MigrationsPending(stale_db.missing, "public")))
    assert all(version in problems[0] for version in stale_db.missing)
    assert "run kb migrate" in problems[0] and stale_db.url not in problems[0]
    assert sum("refuse to start" in p for p in problems) == 1
    with connect(stale_db.url) as conn:
        assert not applied_versions(conn, "public") & set(stale_db.missing)


def test_the_probe_takes_the_database_from_the_variable_the_kb_toml_names(tmp_path):
    """Pointed at a kb.toml whose `[database] url` names a variable of the host's own,
    with the engine's variable not set: the database probed is the one the services of
    that install open. With that variable unset the probe fails naming it, and never
    falls back to the address built from the other variables, which are set here."""
    config = tmp_path / "kb.toml"
    config.write_text('[database]\nurl = { env = "ORCHARD_KB_DATABASE_URL" }\n')
    built = {"KB_APP_USER": "kb_app", "KB_APP_PASSWORD": "pw", "DB_HOST_PORT": "1"}
    env = {**built, "KB_CONFIG": str(config)}
    url = "postgresql://orchard:secret@db.example.com:6543/orchard_kb"
    assert healthcheck._dsn({**env, "ORCHARD_KB_DATABASE_URL": url}) == url
    with pytest.raises(RuntimeError) as failed:
        healthcheck._dsn(env)
    assert "ORCHARD_KB_DATABASE_URL" in str(failed.value) and "pw" not in str(failed.value)
    # The engine's variable still wins, and an install with no kb.toml is as it was.
    assert healthcheck._dsn({**env, "KB_DATABASE_URL": "postgresql://u:p@h:1/d"}) == (
        "postgresql://u:p@h:1/d")
    assert "port=1" in healthcheck._dsn(built) and "user=kb_app" in healthcheck._dsn(built)


def test_under_manual_a_current_schema_adds_no_problem(kb, tmp_path, monkeypatch):
    _manual_install(monkeypatch, tmp_path, "manual")
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert not any("refuse to start" in p for p in problems)


@pytest.mark.parametrize("setting", [None, "", "auto"], ids=["no-kb-toml", "left-out", "auto"])
def test_without_manual_the_probe_reads_nothing_about_migrations(stale_db, tmp_path,
                                                                 monkeypatch, setting):
    """An install on `auto`, and one with no kb.toml, is probed with the statements it was
    always probed with: nothing asks what is pending, and a stale schema is not a problem
    of this kind (the next start applies the migrations)."""
    import kb_core.db as db
    _manual_install(monkeypatch, tmp_path, setting)
    monkeypatch.setattr(db, "pending_migrations",
                        lambda *a, **k: pytest.fail("looked for pending migrations"))
    if setting is None:
        import kb_core.config as config
        monkeypatch.setattr(config, "load_config",
                            lambda *a, **k: pytest.fail("read a config"))
    problems, warnings, info = [], [], {}
    try:
        healthcheck._db_signals(problems, warnings, info, dsn=stale_db.url, schema="public",
                                mode="managed")
    except psycopg.Error:
        pass
    assert not any("refuse to start" in p or "migrat" in p for p in problems)


def test_main_reports_the_pending_migrations_without_the_sign_in_probe(
        stale_db, tmp_path, monkeypatch, capsys):
    """Through `main`, with every probe of the machine stubbed: the run fails with the
    one line, and never asks `claude` whether it is signed in."""
    from kb_core.db import MigrationsPending
    notes: list = []
    _isolate_main(monkeypatch, tmp_path, notes)
    _manual_install(monkeypatch, tmp_path, "manual")
    monkeypatch.setenv("KB_DATABASE_URL", stale_db.url)
    monkeypatch.setattr(sys, "argv", ["kb-healthcheck"])
    with pytest.raises(SystemExit) as stop:
        healthcheck.main()
    assert stop.value.code == 1
    status = json.loads((tmp_path / "status.json").read_text())
    line = "the services refuse to start: " + str(MigrationsPending(stale_db.missing, "public"))
    assert line in status["problems"]
    assert line in capsys.readouterr().out
