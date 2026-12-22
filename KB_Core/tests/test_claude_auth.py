"""claude_auth: level derivation, and the degradation paths that must never raise.

The `claude` every test here asks is the stand-in of `conftest.stub_claude`, handed over
as the first directory of a PATH the test builds. No test reaches the `claude` on the
process's own PATH (the suite's tripwire), and none reads a login file: the module has no
code that does.
"""
import json
from datetime import datetime, timezone

import pytest

from kb_core import claude_auth
from tests.conftest import FAKE_API_KEY, FAKE_CLAUDE_TOKEN, STUB_CLAUDE_EMAIL

NOW = 1_800_000_000.0            # fixed clock so day maths is exact
DAY = 86_400.0
KEYS = {"level", "logged_in", "days_left", "expires_at", "email"}


def _iso(days_from_now: float) -> str:
    """The time `days_from_now` after NOW, as the CLI reports the end of a sign-in."""
    return datetime.fromtimestamp(NOW + days_from_now * DAY, timezone.utc).isoformat()


def _env(stub, **more) -> dict:
    return {"PATH": f"{stub.directory}:/usr/bin:/bin", **more}


def _status(stub, **more) -> dict:
    return claude_auth.claude_auth_status(now=NOW, env=_env(stub, **more))


@pytest.mark.parametrize("days,expected", [(10.0, "ok"), (5.0, "warn"), (1.5, "critical")])
def test_level_follows_days_remaining(stub_claude, days, expected):
    stub_claude.signed_in(loginExpiresAt=_iso(days))
    st = _status(stub_claude)
    assert st["level"] == expected
    assert st["days_left"] == pytest.approx(days)
    assert st["expires_at"] == _iso(days)
    assert st["logged_in"] is True


def test_the_thresholds_are_seven_and_two_days_and_the_readers_own():
    from kb_core.ingest import claude_cli_client

    assert (claude_auth.WARN_DAYS, claude_auth.CRITICAL_DAYS) == (7.0, 2.0)
    assert claude_auth.WARN_DAYS is claude_cli_client.LOGIN_WARN_DAYS
    assert claude_auth.CRITICAL_DAYS is claude_cli_client.LOGIN_CRITICAL_DAYS


@pytest.mark.parametrize("ahead", [12 / 24, 6 / 24, 0.99, -1 / 24, -3.0],
                         ids=["12-hours", "6-hours", "just-under-a-day", "an-hour-ago",
                              "three-days-ago"])
def test_an_end_within_a_day_is_a_warning_and_never_critical_or_ok(stub_claude, ahead):
    """The guard. If `loginExpiresAt` turned out to be the access token's expiry, it
    would always be about six hours ahead: a signed-in CLI with a date that close, or
    past, is never `critical`, which would then be shown for ever. It is not `ok`
    either, because under the documented reading this is a login in its last day: the
    level is `warn`, with the date and the days the CLI gave."""
    stub_claude.signed_in(loginExpiresAt=_iso(ahead))
    st = _status(stub_claude)
    assert st["level"] == "warn"
    assert st["logged_in"] is True
    assert st["days_left"] == pytest.approx(ahead)
    assert st["expires_at"] == _iso(ahead)
    assert set(st) == KEYS and st["email"] is None


def test_a_login_reads_warn_then_critical_then_warn_and_never_ok_before_it_ends(stub_claude):
    """The whole countdown of one login, at the levels the banner shows. From seven days
    before the end the CLI gives, no reading is `ok`: the last day is `warn`, where it
    was `ok` while the guard dropped the date."""
    levels = []
    for days in (8.0, 6.0, 3.0, 1.9, 1.01, 0.99, 0.5, 0.01):
        stub_claude.signed_in(loginExpiresAt=_iso(days))
        levels.append(_status(stub_claude)["level"])
    assert levels == ["ok", "warn", "warn", "critical", "critical", "warn", "warn", "warn"]


def test_a_date_that_is_always_hours_ahead_is_a_warning_at_every_reading(stub_claude):
    """What the guard costs under the reading it exists for. If `loginExpiresAt` were the
    access token's expiry, it would be about six hours ahead whenever it is read, for as
    long as the CLI is signed in. Every reading is then `warn`: never `critical`, which
    is what the guard is for, and never `ok` again. On such an install the banner stays
    up, the healthcheck keeps one warning and `kb serve` says its line at each start.
    Nobody has observed which reading holds; this is what the code does under that one."""
    levels = []
    for day in range(0, 40, 3):                  # longer than one login lasts
        now = NOW + day * DAY
        six_hours_on = datetime.fromtimestamp(now + 6 * 3600, timezone.utc).isoformat()
        stub_claude.signed_in(loginExpiresAt=six_hours_on)
        st = claude_auth.claude_auth_status(now=now, env=_env(stub_claude))
        assert st["days_left"] == pytest.approx(0.25) and st["expires_at"] == six_hours_on
        levels.append(st["level"])
    assert len(levels) == 14 and set(levels) == {"warn"}


def test_just_past_the_short_expiry_guard_the_level_is_critical(stub_claude):
    stub_claude.signed_in(loginExpiresAt=_iso(1.01))
    st = _status(stub_claude)
    assert st["level"] == "critical" and st["days_left"] == pytest.approx(1.01)


def test_signed_out_is_out_regardless_of_expiry(stub_claude):
    # A far-future date must not mask a signed-out CLI.
    stub_claude.auth(json.dumps({"loggedIn": False, "loginExpiresAt": _iso(30.0)}),
                     exit_status=1)
    st = _status(stub_claude)
    assert st == {"level": "out", "logged_in": False, "days_left": None,
                  "expires_at": None, "email": None}


@pytest.mark.parametrize("report", [
    {}, {"loginExpiresAt": None}, {"loginExpiresAt": "soon"}, {"loginExpiresAt": True},
    {"loginExpiresAt": []}, {"loginExpiresAt": -5},
], ids=["absent", "null", "not-a-date", "a-boolean", "a-list", "negative"])
def test_an_end_that_cannot_be_read_degrades_without_raising(stub_claude, report):
    stub_claude.signed_in(**report)
    st = _status(stub_claude)
    assert st["days_left"] is None and st["expires_at"] is None
    assert st["logged_in"] is True        # the CLI still answered
    assert st["level"] == "ok"            # cannot measure -> do not cry wolf


def test_a_token_install_is_ok_with_no_end_date(stub_claude):
    """Signed in with CLAUDE_CODE_OAUTH_TOKEN: the CLI reports no end, and there is no
    login file anywhere. The CLI got the token and not the API key beside it."""
    stub_claude.signed_in(method="oauth_token", loginExpiresAt=None)
    st = _status(stub_claude, CLAUDE_CODE_OAUTH_TOKEN=FAKE_CLAUDE_TOKEN,
                 ANTHROPIC_API_KEY=FAKE_API_KEY)
    assert st == {"level": "ok", "logged_in": True, "days_left": None,
                  "expires_at": None, "email": None}
    assert stub_claude.calls() == [
        {"mode": "auth status", "token": "expected", "bare": False, "anthropic": []}]


def test_cli_timeout_is_out_and_does_not_raise(stub_claude, monkeypatch):
    stub_claude.auth(json.dumps({"loggedIn": True, "loginExpiresAt": _iso(30.0)}),
                     sleep=5.0)
    monkeypatch.setattr(claude_auth, "_CLI_TIMEOUT", 0.3)
    st = _status(stub_claude)
    assert st["level"] == "out"           # a CLI that cannot answer is not healthy


@pytest.mark.parametrize("stdout, exit_status", [
    ("", 1), ("boom", 1), ("not json", 0), ("[]", 0), ('{"loggedIn": "yes"}', 0),
    ('{"loggedIn": true}', 1),
])
def test_a_cli_that_cannot_be_read_is_out(stub_claude, stdout, exit_status):
    stub_claude.auth(stdout, exit_status=exit_status)
    assert _status(stub_claude)["level"] == "out"


def test_a_missing_cli_is_out(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    st = claude_auth.claude_auth_status(now=NOW, env={"PATH": str(empty)})
    assert st["level"] == "out" and st["logged_in"] is False
    assert claude_auth.claude_auth_status(now=NOW, env={})["level"] == "out"


def test_the_cli_is_the_one_the_provider_runs(stub_claude, monkeypatch):
    """With no `env`, the process's own environment is used, and KB_CLAUDE_CLI_BIN names
    the command there as it does for the provider."""
    stub_claude.signed_in(loginExpiresAt=_iso(5.0))
    monkeypatch.setenv("KB_CLAUDE_CLI_BIN", str(stub_claude.path))
    st = claude_auth.claude_auth_status(now=NOW)
    assert st["level"] == "warn"
    assert [call["mode"] for call in stub_claude.calls()] == ["auth status"]


def test_result_never_contains_a_token_or_an_address(stub_claude):
    stub_claude.signed_in(loginExpiresAt=_iso(5.0), accessToken="SECRET-ACCESS",
                          refreshToken="SECRET-REFRESH")
    st = _status(stub_claude, CLAUDE_CODE_OAUTH_TOKEN=FAKE_CLAUDE_TOKEN)
    blob = json.dumps(st)
    assert "SECRET-ACCESS" not in blob and "SECRET-REFRESH" not in blob
    assert FAKE_CLAUDE_TOKEN not in blob and STUB_CLAUDE_EMAIL not in blob
    assert set(st) == KEYS and st["email"] is None
    assert set(claude_auth.NOT_IN_USE) == KEYS | {"in_use"}


def test_no_login_file_is_read(stub_claude, tmp_path):
    """A home directory whose login file says the sign-in ended long ago, and whose
    contents would break a reader: the answer is the CLI's alone."""
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    canary = home / ".claude" / ".credentials.json"
    canary.write_text(json.dumps({"claudeAiOauth": {
        "refreshTokenExpiresAt": int((NOW - 30 * DAY) * 1000)}}))
    canary.chmod(0o000)
    try:
        stub_claude.signed_in(loginExpiresAt=_iso(20.0))
        st = _status(stub_claude, HOME=str(home))
    finally:
        canary.chmod(0o600)
    assert st["level"] == "ok" and st["days_left"] == pytest.approx(20.0)
    assert not hasattr(claude_auth, "CREDENTIALS")
    assert not hasattr(claude_auth, "_refresh_expiry_ms")


def _routing(tmp_path, claude_tasks=()):
    from kb_core.inference_routing import TASKS
    p = tmp_path / "inference.toml"
    p.write_text("".join(
        f'[task.{n}]\nprovider = "{"claude-cli" if n in claude_tasks else "local"}"\n'
        for n in TASKS))
    return str(p)


def test_claude_cli_in_use_follows_the_routing(tmp_path):
    assert claude_auth.claude_cli_in_use(
        {"KB_INFERENCE_ROUTING": _routing(tmp_path)}) is False
    assert claude_auth.claude_cli_in_use(
        {"KB_INFERENCE_ROUTING": _routing(tmp_path, {"extract_entities"})}) is True


def test_claude_cli_in_use_fails_toward_watching(tmp_path):
    assert claude_auth.claude_cli_in_use(
        {"KB_INFERENCE_ROUTING": str(tmp_path / "missing.toml")}) is True
