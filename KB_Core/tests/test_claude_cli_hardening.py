"""`claude -p` runs with live filesystem tools unless told otherwise.

Verified by hand: without `--tools ""`, print mode really does execute Read on a
relative path in its cwd, unprompted. The neutral temp cwd (_ensure_cwd) constrains
relative paths only. Since claude-cli is a production provider (inference.toml routes
enrichment tasks to it), every such pass feeds raw note text to a model holding those tools.

These tests assert on the constructed argv rather than spawning a subprocess, so they
are fast and hermetic.
"""

from kb_core.ingest.claude_cli_client import ClaudeCliInferenceClient

HARDENING = ["--tools", "",
             "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
             "--setting-sources", ""]


def _argv(client, monkeypatch, schema=None):
    """Capture the argv the client would spawn, without spawning it."""
    seen = {}

    def fake_run(args, user_prompt):
        seen["args"] = args
        class P:
            returncode = 0
            stdout = "ok"
            stderr = ""
        return P()

    monkeypatch.setattr(client, "_run", fake_run)
    client.complete("sys", "user", schema=schema)
    return seen["args"]


def test_the_client_is_hardened_by_default(monkeypatch):
    """A caller constructing the client directly (not via build_inference_client) must
    not get a tool-holding `claude -p`."""
    argv = _argv(ClaudeCliInferenceClient(), monkeypatch)
    assert argv[-len(HARDENING):] == HARDENING


def test_opting_out_drops_every_hardening_flag(monkeypatch):
    argv = _argv(ClaudeCliInferenceClient(hardened=False), monkeypatch)
    for flag in ("--tools", "--strict-mcp-config", "--mcp-config", "--setting-sources"):
        assert flag not in argv


def test_hardened_disables_tools(monkeypatch):
    argv = _argv(ClaudeCliInferenceClient(hardened=True), monkeypatch)
    i = argv.index("--tools")
    assert argv[i + 1] == ""


def test_hardened_disables_mcp_so_the_model_cannot_reach_the_kb_itself(monkeypatch):
    argv = _argv(ClaudeCliInferenceClient(hardened=True), monkeypatch)
    assert "--strict-mcp-config" in argv
    assert argv[argv.index("--mcp-config") + 1] == '{"mcpServers":{}}'


def test_hardened_disables_setting_sources(monkeypatch):
    argv = _argv(ClaudeCliInferenceClient(hardened=True), monkeypatch)
    assert argv[argv.index("--setting-sources") + 1] == ""


def test_hardening_appends_and_preserves_the_base_argv(monkeypatch):
    base = _argv(ClaudeCliInferenceClient(hardened=False), monkeypatch)
    hard = _argv(ClaudeCliInferenceClient(hardened=True), monkeypatch)
    assert hard[:len(base)] == base
    assert hard[len(base):] == HARDENING


def test_hardening_survives_a_schema_call(monkeypatch):
    """schema= rewrites the system prompt; the flags must still be present."""
    argv = _argv(ClaudeCliInferenceClient(hardened=True), monkeypatch)
    schema_argv = _argv(ClaudeCliInferenceClient(hardened=True), monkeypatch,
                         schema={"type": "object"})
    assert "--tools" in argv and "--tools" in schema_argv


def test_build_inference_client_hardens_the_cli_provider_by_default(monkeypatch):
    """Enrichment feeds untrusted corpus text to the model, so the provider it
    actually gets in production must be the hardened one."""
    from kb_core.ingest.inference import build_inference_client

    client = build_inference_client({"KB_INFERENCE_PROVIDER": "claude-cli"})
    argv = _argv(client, monkeypatch)
    assert argv[argv.index("--tools") + 1] == ""


def test_build_inference_client_can_opt_out(monkeypatch):
    from kb_core.ingest.inference import build_inference_client

    client = build_inference_client({"KB_INFERENCE_PROVIDER": "claude-cli"},
                                    hardened=False)
    assert "--tools" not in _argv(client, monkeypatch)


def test_the_real_claude_cannot_be_run_from_a_test(claude_tripwire):
    """The suite's tripwire (tests/conftest.py) is what the bare name `claude` resolves to
    in every test, ahead of whatever is installed on the machine. Asked with `which`, never
    by running it: running it is what the tripwire fails a test for."""
    import os
    import shutil

    assert os.environ["PATH"].split(os.pathsep)[0] == str(claude_tripwire.parent)
    assert shutil.which("claude") == str(claude_tripwire)
    # Nor by another name: the variable that names the command is not inherited from
    # the shell that started the suite, so the bare name above is what is looked for.
    assert "KB_CLAUDE_CLI_BIN" not in os.environ


# ---- no credential in a message ---------------------------------------------------------
#
# The CLI is handed the operator's token (CLAUDE_CODE_OAUTH_TOKEN is left in its
# environment on purpose) and nothing promises it never prints it. What a failed call
# printed becomes an error message, a log line and a row of the ingest log.

import json
import os

import pytest

from kb_core.ingest.claude_cli_client import redact_cli_secrets
from kb_core.ingest.inference import InferenceError, ProviderUnavailable
from tests.conftest import FAKE_API_KEY, FAKE_AUTH_TOKEN, FAKE_CLAUDE_TOKEN

_CREDENTIALS = (FAKE_CLAUDE_TOKEN, FAKE_API_KEY, FAKE_AUTH_TOKEN)


def _credentials_in_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", FAKE_CLAUDE_TOKEN)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", FAKE_AUTH_TOKEN)


@pytest.mark.parametrize("said, kind, until", [
    ("You've hit your session limit · resets 5:30am (Europe/Berlin)", ProviderUnavailable, True),
    ("Failed to authenticate: OAuth session expired and could not be refreshed",
     ProviderUnavailable, False),
    ("api_error: upstream 500", InferenceError, False),
])
def test_a_failing_cli_that_repeats_its_credentials_has_them_taken_out(
        stub_claude, monkeypatch, said, kind, until):
    """A real process that fails and prints, on both streams, the token it was handed
    and the two keys. The error holds `<secret>` where each stood, and is still the
    class its text makes it: a quota or sign-in failure defers the note, another fails it."""
    _credentials_in_the_environment(monkeypatch)
    # The stub repeats the token from its own environment. The keys never reach it, so
    # the test spells them into what it prints.
    stub_claude.print_answers(
        f"{said} token={{env:CLAUDE_CODE_OAUTH_TOKEN}} key={FAKE_API_KEY}\n",
        stderr=f"Authorization: Bearer {{env:CLAUDE_CODE_OAUTH_TOKEN}} / {FAKE_AUTH_TOKEN}\n",
        exit_status=1)

    client = ClaudeCliInferenceClient(binary=str(stub_claude.path))
    with pytest.raises(InferenceError) as raised:
        client.complete("SYS", "USER")

    error = raised.value
    assert type(error) is kind
    assert (getattr(error, "until", None) is not None) is until
    message = str(error)
    assert message.startswith(f"claude CLI exited 1: {said} token=<secret> key=<secret> "
                              "Authorization: Bearer <secret> / <secret>")
    assert not any(secret in message or secret in repr(error) for secret in _CREDENTIALS)
    # The stub did get the token, which is how it could print it.
    assert stub_claude.calls() == [
        {"mode": "-p", "token": "expected", "bare": False, "anthropic": []}]


def test_json_mode_failures_are_redacted_too(stub_claude, monkeypatch):
    _credentials_in_the_environment(monkeypatch)
    client = ClaudeCliInferenceClient(binary=str(stub_claude.path), output_format="json")

    # The envelope's own `result` is the detail when the body parses.
    stub_claude.print_answers(json.dumps({
        "type": "result", "is_error": True,
        "result": f"Failed to authenticate with {FAKE_CLAUDE_TOKEN}"}))
    with pytest.raises(ProviderUnavailable) as raised:
        client.complete("SYS", "USER")
    assert str(raised.value) == "claude CLI exited 0: Failed to authenticate with <secret>"

    # A body that is not an envelope is quoted, and quoted without the credentials.
    stub_claude.print_answers(f"garbage {{env:CLAUDE_CODE_OAUTH_TOKEN}} {FAKE_API_KEY}")
    with pytest.raises(InferenceError) as raised:
        client.complete("SYS", "USER")
    assert "garbage <secret> <secret>" in str(raised.value)
    assert not any(secret in str(raised.value) for secret in _CREDENTIALS)


def test_a_credential_is_taken_out_before_the_message_is_cut(monkeypatch):
    """The detail is cut to 500 characters. A token that straddles the cut is replaced
    whole first, never printed by halves."""
    _credentials_in_the_environment(monkeypatch)
    seen = {}

    def run(args, user_prompt):
        class P:
            returncode = 1
            stdout = "x" * 490 + FAKE_CLAUDE_TOKEN + " tail"
            stderr = ""
        seen["ran"] = True
        return P()

    client = ClaudeCliInferenceClient()
    monkeypatch.setattr(client, "_run", run)
    with pytest.raises(InferenceError) as raised:
        client.complete("SYS", "USER")
    assert seen["ran"]
    assert str(raised.value) == "claude CLI exited 1: " + "x" * 490 + "<secret> t"
    assert FAKE_CLAUDE_TOKEN[:8] not in str(raised.value)


def test_redaction_reads_the_three_variables_and_leaves_short_values_alone():
    env = {"CLAUDE_CODE_OAUTH_TOKEN": FAKE_CLAUDE_TOKEN, "ANTHROPIC_API_KEY": FAKE_API_KEY,
           "ANTHROPIC_AUTH_TOKEN": f"  {FAKE_AUTH_TOKEN}\n", "OTHER_KEY": "another-value-0000"}
    text = (f"a {FAKE_CLAUDE_TOKEN} b {FAKE_API_KEY} c {FAKE_AUTH_TOKEN} "
            "d another-value-0000")
    assert redact_cli_secrets(text, env) == "a <secret> b <secret> c <secret> d another-value-0000"
    # A value too short to be a credential is not searched for: replacing it would
    # rewrite the digits of the quota text that the failure is classified by.
    quota = "You've hit your session limit · resets 5:30am (Europe/Berlin)"
    assert redact_cli_secrets(quota, {"ANTHROPIC_API_KEY": "5", "ANTHROPIC_AUTH_TOKEN": "",
                                      "CLAUDE_CODE_OAUTH_TOKEN": "limit"}) == quota
    assert redact_cli_secrets("nothing to hide", {}) == "nothing to hide"


def test_redaction_defaults_to_the_process_environment(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", FAKE_CLAUDE_TOKEN)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert redact_cli_secrets(f"saw {FAKE_CLAUDE_TOKEN}") == "saw <secret>"
    assert "CLAUDE_CODE_OAUTH_TOKEN" in os.environ      # left in place for the CLI
