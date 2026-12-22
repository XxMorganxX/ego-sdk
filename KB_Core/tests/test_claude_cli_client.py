import pytest

from kb_core.ingest.claude_cli_client import DEFAULT_CLI_MODEL, ClaudeCliInferenceClient
from kb_core.ingest.inference import InferenceClient, InferenceError, build_inference_client


class _Proc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeRunner:
    """Stands in for subprocess.run — records the argv + stdin, returns a scripted process."""
    def __init__(self, proc: "_Proc | None" = None, raise_exc: Exception | None = None) -> None:
        self.proc = proc or _Proc(stdout="ok")
        self.raise_exc = raise_exc
        self.calls: list[dict] = []

    def __call__(self, args, stdin, timeout, cwd, env):
        self.calls.append({"args": args, "stdin": stdin, "timeout": timeout, "cwd": cwd,
                           "env": env})
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.proc


def test_claude_cli_client_satisfies_inference_protocol():
    assert isinstance(ClaudeCliInferenceClient(runner=FakeRunner()), InferenceClient)


def test_complete_builds_print_invocation_user_via_stdin_returns_stdout():
    runner = FakeRunner(_Proc(stdout="  the reply \n"))
    client = ClaudeCliInferenceClient(model="sonnet", runner=runner)
    out = client.complete("SYS", "USER")
    assert out == "the reply"                                  # stdout, stripped
    args = runner.calls[0]["args"]
    assert args[0:2] == ["claude", "-p"]                       # default binary + print mode
    assert args[args.index("--model") + 1] == "sonnet"
    assert args[args.index("--system-prompt") + 1] == "SYS"    # schema-free: system verbatim
    assert runner.calls[0]["stdin"] == "USER"                  # user prompt piped on stdin


def test_complete_appends_schema_shape_to_system():
    runner = FakeRunner(_Proc(stdout="{}"))
    client = ClaudeCliInferenceClient(runner=runner)
    client.complete("SYS", "USER", schema={"type": "object", "required": ["entities"]})
    args = runner.calls[0]["args"]
    system = args[args.index("--system-prompt") + 1]
    assert "SYS" in system and "entities" in system and "schema" in system.lower()


def test_complete_strips_api_key_auth_from_subprocess_env(monkeypatch):
    # claude.ai login (subscription) is what we want; a set ANTHROPIC_API_KEY/AUTH_TOKEN — even
    # the empty string — outranks it and makes `claude -p` fail. The client must scrub both.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-placeholder")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    monkeypatch.setenv("HOME", "/Users/example")          # must be preserved (auth lives here)
    runner = FakeRunner(_Proc(stdout="ok"))
    ClaudeCliInferenceClient(runner=runner).complete("s", "u")
    env = runner.calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env
    assert env.get("HOME") == "/Users/example"            # rest of the environment is inherited


def test_nonzero_exit_raises_inference_error_with_stderr():
    runner = FakeRunner(_Proc(returncode=1, stderr="boom"))
    client = ClaudeCliInferenceClient(runner=runner)
    with pytest.raises(InferenceError, match="boom"):
        client.complete("s", "u")


def test_nonzero_exit_surfaces_stdout_where_claude_writes_errors():
    # `claude -p` writes its error to STDOUT and exits non-zero, leaving stderr empty
    # (e.g. a usage-limit hit mid-crawl, a 4xx api_error). The InferenceError must surface
    # that stdout text — otherwise every failure reads 'claude CLI exited 1:' with no cause.
    runner = FakeRunner(_Proc(returncode=1, stdout="Claude AI usage limit reached", stderr=""))
    client = ClaudeCliInferenceClient(runner=runner)
    with pytest.raises(InferenceError, match="usage limit reached"):
        client.complete("s", "u")


def test_missing_binary_raises_inference_error():
    runner = FakeRunner(raise_exc=FileNotFoundError("claude"))
    client = ClaudeCliInferenceClient(runner=runner)
    with pytest.raises(InferenceError):
        client.complete("s", "u")


def test_build_inference_client_selects_claude_cli_for_both_aliases():
    for provider in ("claude-cli", "claude-p"):
        client = build_inference_client({"KB_INFERENCE_PROVIDER": provider})
        assert isinstance(client, ClaudeCliInferenceClient)
        assert client.model == DEFAULT_CLI_MODEL == "claude-sonnet-5"


def test_build_inference_client_explicit_provider_and_model_override_environment():
    client = build_inference_client(
        {"KB_INFERENCE_PROVIDER": "local", "KB_CLAUDE_CLI_MODEL": "opus"},
        provider="claude-cli", model="claude-sonnet-5")
    assert isinstance(client, ClaudeCliInferenceClient)
    assert client.model == "claude-sonnet-5"


def test_build_inference_client_claude_cli_model_override():
    client = build_inference_client(
        {"KB_INFERENCE_PROVIDER": "claude-cli", "KB_CLAUDE_CLI_MODEL": "opus"})
    assert client.model == "opus"


def test_build_inference_client_claude_cli_blank_model_falls_back_to_default():
    # A launcher forwarding ${KB_CLAUDE_CLI_MODEL:-} sets the var to '' when the user didn't
    # override it; env.get(key, default) returns that '' (key present, not absent), so the model
    # must fall back to the default explicitly — else `claude -p --model ''` fails with
    # 400 'model: String should have at least 1 character'.
    client = build_inference_client(
        {"KB_INFERENCE_PROVIDER": "claude-cli", "KB_CLAUDE_CLI_MODEL": ""})
    assert client.model == DEFAULT_CLI_MODEL == "claude-sonnet-5"


def test_schema_reply_wrapped_in_markdown_fences_is_unwrapped():
    fenced = '```json\n{"ok": true}\n```'
    runner = FakeRunner(_Proc(stdout=fenced))
    client = ClaudeCliInferenceClient(runner=runner)
    out = client.complete("SYS", "USER", schema={"type": "object"})
    assert out == '{"ok": true}'                               # fence gone -> json.loads-able
    # Without a schema the reply is returned verbatim (prose is never mangled).
    runner2 = FakeRunner(_Proc(stdout=fenced))
    client2 = ClaudeCliInferenceClient(runner=runner2)
    assert client2.complete("SYS", "USER") == fenced


def test_unfenced_and_partially_fenced_replies_pass_through():
    runner = FakeRunner(_Proc(stdout='{"ok": true}'))
    client = ClaudeCliInferenceClient(runner=runner)
    assert client.complete("S", "U", schema={}) == '{"ok": true}'
    runner2 = FakeRunner(_Proc(stdout='```json\n{"truncated": true}'))
    client2 = ClaudeCliInferenceClient(runner=runner2)
    # No closing fence -> not fence-enclosed -> unchanged (parse fails loudly downstream).
    assert client2.complete("S", "U", schema={}) == '```json\n{"truncated": true}'


def test_declares_provider_identity():
    from kb_core.ingest.claude_cli_client import ClaudeCliInferenceClient
    c = ClaudeCliInferenceClient(model="claude-sonnet-5")
    assert (c.provider, c.model) == ("claude-cli", "claude-sonnet-5")


def test_repeated_client_construction_in_one_process_shares_one_scratch_dir(monkeypatch):
    """_ensure_cwd used to call tempfile.mkdtemp() once per INSTANCE, and nothing
    anywhere ever removed the directory, so kb-claude-cli-* dirs piled up on disk.
    That was tolerable when one process built one long-lived client; a consumer
    that builds a fresh ClaudeCliInferenceClient per call (as the since-deleted
    LLM hop judge did per search_graph call) leaks one directory per call. The fix
    (_process_scratch_cwd) shares ONE directory across every client built in this
    process: N clients constructed and used -> one mkdtemp() call, not N."""
    import os
    import shutil

    import kb_core.ingest.claude_cli_client as ccc

    # raising=False: pre-fix code has no _shared_cwd attribute at all -- this must
    # still exercise the N-clients-in-one-process behaviour on THAT code (and fail
    # on the real assertion below, not on a missing attribute) to be a meaningful
    # RED for the fix this test is pinned to.
    monkeypatch.setattr(ccc, "_shared_cwd", None, raising=False)
    seen_cwds = set()
    try:
        for _ in range(5):
            runner = FakeRunner(_Proc(stdout="ok"))
            client = ClaudeCliInferenceClient(runner=runner)
            client.complete("sys", "user")
            seen_cwds.add(runner.calls[0]["cwd"])
        assert len(seen_cwds) == 1, f"expected 1 shared dir, got {len(seen_cwds)}: {seen_cwds}"
        (only_dir,) = seen_cwds
        assert os.path.isdir(only_dir)
        assert os.path.basename(only_dir).startswith("kb-claude-cli-")
    finally:
        for d in seen_cwds:
            shutil.rmtree(d, ignore_errors=True)


# --- transient-outage classification (ProviderUnavailable) ------------------------

from datetime import datetime, timezone

from kb_core.ingest.claude_cli_client import _parse_reset
from kb_core.ingest.inference import ProviderUnavailable


def test_provider_unavailable_is_an_inference_error():
    err = ProviderUnavailable("m", provider="claude-cli")
    assert isinstance(err, InferenceError)
    assert err.provider == "claude-cli" and err.until is None


def test_parse_reset_session_grammar_next_occurrence_in_stated_zone():
    # 4:41am CEST == 02:41Z; "resets 5:30am" is later the same CEST day -> 03:30Z.
    now = datetime(2026, 8, 12, 2, 41, tzinfo=timezone.utc)
    got = _parse_reset(
        "You've hit your session limit · resets 5:30am (Europe/Berlin)", now=now)
    assert got == datetime(2026, 8, 12, 3, 30, tzinfo=timezone.utc)


def test_parse_reset_session_grammar_rolls_to_tomorrow_when_past():
    # 6:00am CEST: 5:30am already passed -> tomorrow 5:30am CEST.
    now = datetime(2026, 8, 12, 4, 0, tzinfo=timezone.utc)
    got = _parse_reset("resets 5:30am (Europe/Berlin)", now=now)
    assert got == datetime(2026, 8, 13, 3, 30, tzinfo=timezone.utc)


def test_parse_reset_weekly_grammar_machine_local():
    # The weekly-limit grammar ("resets Aug 1 at 5am") carries no zone: machine-local.
    now = datetime(2026, 7, 30, 16, 0, tzinfo=timezone.utc)
    got = _parse_reset("You've hit your weekly limit · resets Aug 1 at 5am", now=now)
    assert got is not None and got.tzinfo is not None
    assert (got.month, got.day, got.hour, got.minute) == (8, 1, 5, 0)
    assert got > now


def test_parse_reset_unparseable_returns_none():
    assert _parse_reset("Failed to authenticate: OAuth session expired") is None
    assert _parse_reset("resets 5:30am (Not/AZone)") is None


def test_session_limit_exit_raises_provider_unavailable_with_until():
    runner = FakeRunner(_Proc(returncode=1,
        stdout="You've hit your session limit · resets 5:30am (Europe/Berlin)"))
    with pytest.raises(ProviderUnavailable) as exc_info:
        ClaudeCliInferenceClient(runner=runner).complete("s", "u")
    err = exc_info.value
    assert err.provider == "claude-cli"
    assert err.until is not None and err.until.tzinfo is not None
    assert str(err).startswith("claude CLI exited 1:")     # grammar unchanged


def test_auth_failure_raises_provider_unavailable_without_until():
    runner = FakeRunner(_Proc(returncode=1,
        stdout="Failed to authenticate: OAuth session expired and could not be refreshed"))
    with pytest.raises(ProviderUnavailable) as exc_info:
        ClaudeCliInferenceClient(runner=runner).complete("s", "u")
    assert exc_info.value.until is None


def test_generic_failure_stays_plain_inference_error():
    runner = FakeRunner(_Proc(returncode=1, stdout="api_error: upstream 500"))
    with pytest.raises(InferenceError) as exc_info:
        ClaudeCliInferenceClient(runner=runner).complete("s", "u")
    assert not isinstance(exc_info.value, ProviderUnavailable)


def test_json_mode_session_limit_raises_provider_unavailable():
    import json as _json
    envelope = _json.dumps({"type": "result", "is_error": True,
        "result": "You've hit your session limit · resets 5:30am (Europe/Berlin)"})
    runner = FakeRunner(_Proc(returncode=0, stdout=envelope))
    client = ClaudeCliInferenceClient(runner=runner, output_format="json")
    with pytest.raises(ProviderUnavailable) as exc_info:
        client.complete("s", "u")
    assert exc_info.value.until is not None


def test_effort_is_passed_to_the_cli_only_when_set():
    runner = FakeRunner(_Proc(stdout="ok"))
    ClaudeCliInferenceClient(runner=runner, effort="xhigh").complete("s", "u")
    args = runner.calls[0]["args"]
    assert args[args.index("--effort") + 1] == "xhigh"
    runner = FakeRunner(_Proc(stdout="ok"))
    ClaudeCliInferenceClient(runner=runner).complete("s", "u")
    assert "--effort" not in runner.calls[0]["args"]


# ---- the environment a real subprocess is given ---------------------------------------------
#
# Every test above hands the client a runner. These run a process: the stub of
# tests/conftest.py, which records the names of the ANTHROPIC_* variables it was given and
# whether CLAUDE_CODE_OAUTH_TOKEN held the value the test set. The stub is handed over
# explicitly each time; the `claude` on the suite's PATH is the tripwire, and a test that
# reached it would fail.

import json
import os

from kb_core.ingest import claude_cli_client
from kb_core.ingest.claude_cli_client import (
    MISSING,
    SHORT_EXPIRY_DAYS,
    SIGNED_IN,
    SIGNED_OUT,
    UNREADABLE,
    CliLogin,
    cli_login_status,
    cli_subprocess_env,
    find_cli,
)
from tests.conftest import (
    FAKE_API_KEY,
    FAKE_AUTH_TOKEN,
    FAKE_CLAUDE_TOKEN,
    STUB_CLAUDE_EMAIL,
    StubClaude,
)


def _three_credentials(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", FAKE_CLAUDE_TOKEN)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)


def test_a_completion_hands_claude_the_token_and_neither_api_key_variable(
        stub_claude, monkeypatch):
    """A token-only install: CLAUDE_CODE_OAUTH_TOKEN is what signs the CLI in, and an API
    key left in the environment must not outrank it. The process the client starts gets
    the token and neither key variable, and is never started with --bare, which does not
    read the token."""
    _three_credentials(monkeypatch)
    stub_claude.print_answers("the reply\n")

    # Found on PATH, as the default binary is: the stub's directory ahead of the suite's.
    monkeypatch.setenv("PATH", f"{stub_claude.directory}{os.pathsep}{os.environ['PATH']}")
    assert ClaudeCliInferenceClient().complete("SYS", "USER") == "the reply"

    assert stub_claude.calls() == [
        {"mode": "-p", "token": "expected", "bare": False, "anthropic": []}]


def test_a_completion_through_kb_claude_cli_bin_gets_the_same_environment(
        stub_claude, monkeypatch):
    """The same through the variable that names the executable. PATH is left as the suite
    set it, tripwire first: the named executable is run, not the bare name."""
    _three_credentials(monkeypatch)
    stub_claude.print_answers("the reply\n")

    client = build_inference_client({"KB_INFERENCE_PROVIDER": "claude-cli",
                                     "KB_CLAUDE_CLI_BIN": str(stub_claude.path)})
    assert client.complete("SYS", "USER", schema={"type": "object"}) == "the reply"

    assert stub_claude.calls() == [
        {"mode": "-p", "token": "expected", "bare": False, "anthropic": []}]


def test_the_environment_rule_is_one_function_and_leaves_the_mapping_alone():
    given = {"PATH": "/usr/bin", "CLAUDE_CODE_OAUTH_TOKEN": FAKE_CLAUDE_TOKEN,
             "ANTHROPIC_API_KEY": FAKE_API_KEY, "ANTHROPIC_AUTH_TOKEN": "",
             "ANTHROPIC_BASE_URL": "https://example.com"}
    before = dict(given)
    child = cli_subprocess_env(given)
    assert child == {"PATH": "/usr/bin", "CLAUDE_CODE_OAUTH_TOKEN": FAKE_CLAUDE_TOKEN,
                     "ANTHROPIC_BASE_URL": "https://example.com"}
    assert given == before and child is not given


# ---- the sign-in the CLI reports --------------------------------------------------------

NOW = 1_800_000_000.0            # a fixed clock, so the day arithmetic is exact
DAY = 86_400.0


def _env(stub: StubClaude, **more: str) -> dict:
    """An environment mapping of the test's own: the stub's directory and the system's."""
    return {"PATH": f"{stub.directory}{os.pathsep}/usr/bin{os.pathsep}/bin", **more}


def _iso(days: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(NOW + days * DAY, timezone.utc).isoformat()


def test_a_signed_in_cli_is_read_and_nothing_personal_is_kept(stub_claude):
    stub_claude.signed_in(loginExpiresAt=_iso(30.0))
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.state == SIGNED_IN and login.signed_in and not login.by_token
    assert login.binary == str(stub_claude.path)
    assert login.auth_method == "claude.ai"
    assert login.days_left == pytest.approx(30.0)
    assert login.expires_at.isoformat() == _iso(30.0)
    # The report carries the account's address; what is kept does not.
    assert STUB_CLAUDE_EMAIL not in repr(login)
    assert set(CliLogin.__dataclass_fields__) == {
        "state", "binary", "auth_method", "expires_at", "days_left",
        "unconfirmed_end", "unconfirmed_days_left"}


@pytest.mark.parametrize("days", [30.0, 5.0, 1.5])
def test_the_days_left_follow_the_end_the_cli_reports(stub_claude, days):
    """Thirty days is far, five is inside the week a consumer warns in, a day and a half
    inside the two it calls critical. The reader reports the number; each consumer holds
    it to LOGIN_WARN_DAYS and LOGIN_CRITICAL_DAYS."""
    stub_claude.signed_in(loginExpiresAt=_iso(days))
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.state == SIGNED_IN and login.days_left == pytest.approx(days)
    assert (claude_cli_client.LOGIN_WARN_DAYS, claude_cli_client.LOGIN_CRITICAL_DAYS) == (7.0, 2.0)


@pytest.mark.parametrize("days", [0.5, -5 / (24 * 60)], ids=["12-hours", "5-minutes-ago"])
def test_an_end_closer_than_a_day_is_kept_apart_while_the_cli_says_signed_in(stub_claude, days):
    """The guard. Nobody has observed whether `loginExpiresAt` is the login's end or the
    access token's, which is always about six hours ahead. So a date that close, or
    already past, while the CLI says it is signed in, is not a believed end
    (`expires_at`), and it is not dropped: the reader hands it on as `unconfirmed_end`,
    with the days it is away, for each consumer to say."""
    assert SHORT_EXPIRY_DAYS == 1.0
    stub_claude.signed_in(loginExpiresAt=_iso(days))
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.state == SIGNED_IN
    assert login.days_left is None and login.expires_at is None
    assert login.unconfirmed_end.isoformat() == _iso(days)
    assert login.unconfirmed_days_left == pytest.approx(days)

    # Just past the guard it is a believed date again, and nothing is unconfirmed.
    stub_claude.signed_in(loginExpiresAt=_iso(SHORT_EXPIRY_DAYS + 0.01))
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.days_left == pytest.approx(1.01)
    assert login.unconfirmed_end is None and login.unconfirmed_days_left is None


@pytest.mark.parametrize("report", [
    {"loginExpiresAt": None}, {}, {"method": "oauth_token"}, {"loginExpiresAt": "soon"},
], ids=["null", "absent", "a-token", "unreadable"])
def test_no_date_is_not_an_unconfirmed_end(stub_claude, report):
    """`unconfirmed_end` is a date the CLI gave. A CLI that gives none, or one that
    cannot be read, has neither kind of end."""
    stub_claude.signed_in(**report)
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.state == SIGNED_IN
    assert login.expires_at is None and login.unconfirmed_end is None
    assert login.days_left is None and login.unconfirmed_days_left is None


@pytest.mark.parametrize("value", ["__unset__", "", "   "], ids=["unset", "empty", "blank"])
def test_an_empty_binary_variable_is_the_default_name_for_the_reader_and_the_client(
        stub_claude, value):
    """A launcher that forwards `${KB_CLAUDE_CLI_BIN:-}` sets the variable to the empty
    string. The reader took that as `claude` while the completion client ran an empty
    name, so a start-up could say "signed in" about a command the passes would not find.
    Both go by one rule now, and a name that is given is used by both as written."""
    from kb_core.ingest.claude_cli_client import cli_binary_name
    from kb_core.ingest.inference import build_inference_client

    env = _env(stub_claude) if value == "__unset__" else _env(stub_claude,
                                                              KB_CLAUDE_CLI_BIN=value)
    assert cli_binary_name(env) == "claude"
    assert find_cli(env) == str(stub_claude.path)                 # `claude` on env's PATH
    assert cli_login_status(env, now=NOW).binary == str(stub_claude.path)
    assert build_inference_client(env, provider="claude-cli")._binary == "claude"

    named = _env(stub_claude, KB_CLAUDE_CLI_BIN=f" {stub_claude.path} ")
    assert cli_binary_name(named) == str(stub_claude.path)
    assert build_inference_client(named, provider="claude-cli")._binary == str(stub_claude.path)
    assert find_cli(named) == str(stub_claude.path)


def test_a_token_install_is_recognised_and_has_no_end_date(stub_claude):
    stub_claude.signed_in(method="oauth_token", loginExpiresAt=None)
    login = cli_login_status(_env(stub_claude, CLAUDE_CODE_OAUTH_TOKEN=FAKE_CLAUDE_TOKEN),
                             now=NOW)
    assert login.state == SIGNED_IN and login.by_token
    assert login.auth_method == "oauth_token"
    assert login.days_left is None and login.expires_at is None
    assert FAKE_CLAUDE_TOKEN not in repr(login)
    assert stub_claude.calls() == [
        {"mode": "auth status", "token": "expected", "bare": False, "anthropic": []}]


@pytest.mark.parametrize("reported, days", [
    (NOW + 10 * DAY, 10.0),                         # epoch seconds
    (int((NOW + 10 * DAY) * 1000), 10.0),           # epoch milliseconds
    ("2027-01-25T08:00:00.000Z", 10.0),             # ISO-8601 with a Z
    ("2027-01-25T09:00:00+01:00", 10.0),            # ISO-8601 with an offset
    ("2027-01-25T08:00:00", 10.0),                  # no zone: read as UTC
])
def test_the_end_of_sign_in_is_read_in_every_form_it_may_take(stub_claude, reported, days):
    from datetime import datetime, timezone
    assert datetime.fromtimestamp(NOW, timezone.utc).isoformat() == "2027-01-15T08:00:00+00:00"
    stub_claude.signed_in(loginExpiresAt=reported)
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.days_left == pytest.approx(days)
    assert login.expires_at.isoformat() == "2027-01-25T08:00:00+00:00"


@pytest.mark.parametrize("reported", [
    "__absent__", None, "", "soon", "not-a-date", True, False, 0, -5, [1], {"at": 1},
    1e400,                                           # JSON `Infinity` is not a date either
])
def test_an_end_that_cannot_be_read_is_not_known_and_still_signed_in(stub_claude, reported):
    more = {} if reported == "__absent__" else {"loginExpiresAt": reported}
    stub_claude.signed_in(**more)
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.state == SIGNED_IN
    assert login.days_left is None and login.expires_at is None


def test_a_signed_out_cli_is_signed_out_whatever_date_it_prints(stub_claude):
    stub_claude.signed_out()
    assert cli_login_status(_env(stub_claude), now=NOW) == CliLogin(
        SIGNED_OUT, binary=str(stub_claude.path), auth_method="none")
    # Exit status 0 and loggedIn false is signed out as well, and a date changes nothing.
    stub_claude.auth(json.dumps({"loggedIn": False, "loginExpiresAt": _iso(30.0)}))
    login = cli_login_status(_env(stub_claude), now=NOW)
    assert login.state == SIGNED_OUT and login.days_left is None


@pytest.mark.parametrize("stdout, exit_status", [
    ("", 1),                                         # it failed and said nothing
    ("Error: something broke\n", 1),
    ("not json", 0),
    ("[]", 0),
    ('{"other": 1}', 0),                             # an object that does not say
    ('{"loggedIn": "yes"}', 0),
    ('{"loggedIn": true}', 1),                       # says signed in and exits as signed out
])
def test_a_cli_that_does_not_say_is_unreadable_and_never_raises(stub_claude, stdout,
                                                                exit_status):
    stub_claude.auth(stdout, exit_status=exit_status)
    assert cli_login_status(_env(stub_claude), now=NOW) == CliLogin(
        UNREADABLE, binary=str(stub_claude.path))


def test_a_cli_that_does_not_answer_in_time_is_unreadable(stub_claude):
    import time
    stub_claude.auth('{"loggedIn": true}', sleep=30.0)
    started = time.monotonic()
    login = cli_login_status(_env(stub_claude), timeout=0.5)
    assert login.state == UNREADABLE
    assert time.monotonic() - started < 10


def test_a_file_that_cannot_be_run_is_unreadable(tmp_path):
    broken = tmp_path / "claude"
    broken.write_text("this is not a program\n")
    broken.chmod(0o755)
    login = cli_login_status({"PATH": str(tmp_path)})
    assert login.state == UNREADABLE and login.binary == str(broken)


def test_an_odd_auth_method_is_dropped_not_passed_on(stub_claude):
    """What is kept of `authMethod` is a short word. An address or anything long in that
    field is dropped: nothing personal and no credential is passed on."""
    for odd in (STUB_CLAUDE_EMAIL, "x" * 41, "two words", 7, None):
        stub_claude.signed_in(method=odd)
        login = cli_login_status(_env(stub_claude), now=NOW)
        assert login.state == SIGNED_IN and login.auth_method is None


def test_an_api_key_in_the_mapping_never_reaches_the_cli(stub_claude):
    """The question is asked for the credential a completion would run on, so with the
    same rule: the key variables are left out, the token is handed over."""
    env = _env(stub_claude, CLAUDE_CODE_OAUTH_TOKEN=FAKE_CLAUDE_TOKEN,
               ANTHROPIC_API_KEY=FAKE_API_KEY, ANTHROPIC_AUTH_TOKEN=FAKE_AUTH_TOKEN)
    before = dict(env)
    assert cli_login_status(env, now=NOW).state == SIGNED_IN
    assert stub_claude.calls() == [
        {"mode": "auth status", "token": "expected", "bare": False, "anthropic": []}]
    assert env == before                             # the caller's mapping is not written


def test_only_the_mapping_is_searched_never_the_process_environment(stub_claude, monkeypatch):
    """A mapping with no PATH finds no `claude`, although this process has two on its
    own: the suite's tripwire, and the stub put ahead of it here. Neither is run."""
    monkeypatch.setenv("PATH", f"{stub_claude.directory}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("KB_CLAUDE_CLI_BIN", str(stub_claude.path))
    for mapping in ({}, {"PATH": ""}, {"HOME": "/home/example"}):
        assert find_cli(mapping) is None
        assert cli_login_status(mapping) == CliLogin(MISSING)
    assert cli_login_status({"PATH": "/usr/bin:/bin"}).state == MISSING
    assert stub_claude.calls() == []


def test_kb_claude_cli_bin_names_the_executable(stub_claude, tmp_path):
    other = StubClaude(tmp_path / "another", name="claude-next")
    other.signed_out()
    # A path: PATH is not consulted. A bare name: looked for on the mapping's PATH.
    assert cli_login_status({"KB_CLAUDE_CLI_BIN": str(other.path)}).state == SIGNED_OUT
    env = {"PATH": f"{stub_claude.directory}{os.pathsep}{other.directory}",
           "KB_CLAUDE_CLI_BIN": "claude-next"}
    assert cli_login_status(env).binary == str(other.path)
    assert cli_login_status({**env, "KB_CLAUDE_CLI_BIN": "  "}).binary == str(stub_claude.path)
    assert cli_login_status({"KB_CLAUDE_CLI_BIN": str(tmp_path / "absent")}).state == MISSING
    assert stub_claude.calls("auth status") and len(other.calls()) == 2


def test_the_login_file_is_never_what_the_result_follows(stub_claude, tmp_path):
    """A login file in the home directory, saying the login ends tomorrow, beside a CLI
    that says thirty days: the CLI is believed, and the file is not opened (it is the
    CLI's private format, and a token install has none)."""
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    canary = home / ".claude" / ".credentials.json"
    canary.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": "canary-access", "refreshToken": "canary-refresh",
        "expiresAt": int((NOW + 0.2 * DAY) * 1000),
        "refreshTokenExpiresAt": int((NOW + 1.0 * DAY) * 1000)}}))
    canary.chmod(0o000)                              # opening it would fail loudly
    try:
        stub_claude.signed_in(loginExpiresAt=_iso(30.0))
        login = cli_login_status(_env(stub_claude, HOME=str(home)), now=NOW)
    finally:
        canary.chmod(0o600)
    assert login.state == SIGNED_IN and login.days_left == pytest.approx(30.0)
