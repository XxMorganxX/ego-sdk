"""A stand-in for the `claude` command-line tool, for tests that need one.

No test runs the `claude` installed on the machine: it is somebody's signed-in, paid
login, and the suite's tripwire (`tests/conftest.py`) fails a test that reaches it. A test
that needs the command writes this one into a directory of its own and hands it to the
code under test: as the first directory of a `PATH` it builds, or as `KB_CLAUDE_CLI_BIN`.

`write_stub_claude(directory)` writes an executable named `claude` and returns a
`StubClaude` that sets what it answers and reads what it saw. The executable is a shell
script that runs a Python script beside it with the interpreter running the tests; the
script uses the standard library only and never contacts anything.

What it answers:

  claude auth status     the report set with `signed_in`, `signed_out` or `auth`, printed
                         as the real command prints it (one JSON object; exit 0 when
                         signed in, 1 when not)
  claude -p ...          the canned reply for the JSON schema the `--system-prompt` ends
                         with (`tests.canned_replies`, the table the fake completion
                         endpoint answers from), or the plain word `ok` for a prompt that
                         asks for none; or, after `fail_print`, a failure of the test's own.
                         With `--output-format json` among its arguments a reply is
                         printed as the command prints it in that mode: one JSON result
                         object whose `result` is the reply, with the `usage` object set
                         by `report_usage` (`STUB_USAGE` unless told otherwise; None
                         leaves the key out, as a command that reports no count would)

What it records, one JSON line per run, read back with `calls()`:

  mode        "auth status", "-p" or "other"
  anthropic   the names of the `ANTHROPIC_*` variables in its environment, sorted
  token       whether `CLAUDE_CODE_OAUTH_TOKEN` was "absent", "expected" (the value the
              test said to expect) or "other"
  bare        whether `--bare` was among its arguments

Neither a variable's value nor a prompt is ever written to the record. The expected token
is kept as a digest, so no file of the stub holds the value and a test may search a whole
directory tree for it.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# The token of every test that needs one: plainly not a credential, and of no shape a
# secret scanner looks for.
FAKE_TOKEN = "fake-oauth-token-for-tests-0000"
# An API key that must never reach the command, as plainly fake.
FAKE_API_KEY = "fake-api-key-for-tests-0000"
FAKE_AUTH_TOKEN = "fake-auth-token-for-tests-0000"
# The address the stub's report carries, as the real report carries the account's. Nothing
# the SDK prints or writes may repeat it.
STUB_EMAIL = "dev@example.com"
# What a `-p --output-format json` reports having used, unless a test says otherwise:
# 150 tokens a call (100 + 20 + 30 + 0).
STUB_USAGE = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 30,
              "cache_creation_input_tokens": 0}

_SCRIPT = '''\
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    with open(os.path.join(HERE, "stub.json"), encoding="utf-8") as handle:
        return json.load(handle)


def filled(text):
    """`text` with each {env:NAME} replaced by that variable's value in this process."""
    out, rest = "", text
    while "{env:" in rest:
        before, _, after = rest.partition("{env:")
        name, _, rest = after.partition("}")
        out += before + os.environ.get(name, "")
    return out + rest


def say(conf, argv, reply):
    """Print one good reply: as it is, or inside a result object in JSON mode."""
    at = argv.index("--output-format") if "--output-format" in argv else -1
    if at < 0 or argv[at + 1:at + 2] != ["json"]:
        sys.stdout.write(reply + "\\n")
        return 0
    envelope = {"type": "result", "subtype": "success", "is_error": False,
                "result": reply, "stop_reason": "end_turn", "total_cost_usd": 0.0}
    if conf.get("usage") is not None:
        envelope["usage"] = conf["usage"]
    sys.stdout.write(json.dumps(envelope) + "\\n")
    return 0


def answer(spec):
    time.sleep(spec.get("sleep", 0))
    sys.stdout.write(filled(spec.get("stdout", "")))
    sys.stderr.write(filled(spec.get("stderr", "")))
    return spec.get("exit", 0)


def main():
    conf = load()
    argv = sys.argv[1:]
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    if token is None:
        seen = "absent"
    elif hashlib.sha256(token.encode()).hexdigest() == conf.get("token_sha256"):
        seen = "expected"
    else:
        seen = "other"
    mode = ("auth status" if argv[:2] == ["auth", "status"]
            else "-p" if "-p" in argv else "other")
    record = {"mode": mode, "token": seen, "bare": "--bare" in argv,
              "anthropic": sorted(name for name in os.environ
                                  if name.startswith("ANTHROPIC_"))}
    with open(os.path.join(HERE, "calls.log"), "a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\\n")

    if mode == "auth status":
        return answer(conf["auth"])
    if mode != "-p":
        sys.stderr.write("the stub claude answers `auth status` and `-p` only\\n")
        return 2
    sys.stdin.read()
    if conf.get("print") is not None:
        return answer(conf["print"])
    system = argv[argv.index("--system-prompt") + 1] if "--system-prompt" in argv else ""
    _, found, tail = system.rpartition(conf["before_the_schema"])
    if not found:
        return say(conf, argv, "ok")
    try:
        schema = json.loads(tail)
    except ValueError:
        schema = None
    for known, reply in conf["replies"]:
        if known == schema:
            return say(conf, argv, json.dumps(reply))
    with open(os.path.join(HERE, "unanswered.log"), "a", encoding="utf-8") as log:
        log.write(json.dumps(schema) + "\\n")
    sys.stdout.write("the stub claude has no canned reply for this schema\\n")
    return 1


sys.exit(main())
'''


def _sh_quoted(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


@dataclass
class StubClaude:
    """The stub in `directory`: `path` is the executable, and `directory` is what goes
    first on a `PATH`."""

    directory: Path
    path: Path

    def _update(self, **changes: Any) -> None:
        conf_path = self.directory / "stub.json"
        conf = json.loads(conf_path.read_text(encoding="utf-8"))
        conf.update(changes)
        # Written whole and moved into place: a service may be running the stub now.
        scratch = self.directory / "stub.json.new"
        scratch.write_text(json.dumps(conf), encoding="utf-8")
        scratch.replace(conf_path)

    def auth(self, stdout: str, *, exit_status: int = 0, sleep: float = 0.0) -> None:
        """What `auth status` prints and exits with, as the test spells it."""
        self._update(auth={"stdout": stdout, "exit": exit_status, "sleep": sleep})

    def signed_in(self, *, method: str = "claude.ai", expires: Any = None,
                  **more: Any) -> None:
        """`auth status` reports a signed-in command: by a browser login (`claude.ai`) or
        by a token in the environment (`oauth_token`). `expires` is the `loginExpiresAt`
        to report, in whatever form the test wants read; None reports `null`."""
        report = {"loggedIn": True, "authMethod": method, "apiProvider": "firstParty",
                  "email": STUB_EMAIL, "orgName": "Example Org",
                  "subscriptionType": "max", "loginExpiresAt": expires, **more}
        self.auth(json.dumps(report, indent=2) + "\n")

    def signed_out(self) -> None:
        """`auth status` reports a command nobody is signed in to: exit status 1."""
        self.auth(json.dumps({"loggedIn": False, "authMethod": "none",
                              "apiProvider": "firstParty"}, indent=2) + "\n",
                  exit_status=1)

    def fail_print(self, *, stdout: str = "", stderr: str = "", exit_status: int = 1) -> None:
        """Every `-p` from now on prints this and exits with `exit_status`. `{env:NAME}`
        in either text is replaced by the stub with the value of that variable in its
        own environment, so a failure can repeat what the command was handed."""
        self._update(print={"stdout": stdout, "stderr": stderr, "exit": exit_status})

    def answer_print(self) -> None:
        """`-p` answers from the canned replies again."""
        self._update(print=None)

    def report_usage(self, usage: dict[str, Any] | None) -> None:
        """The `usage` object of every reply printed in JSON mode from now on; None
        prints a result with no `usage` key."""
        self._update(usage=usage)

    def calls(self, mode: str | None = None) -> list[dict[str, Any]]:
        """What every run recorded, in order; only the runs of `mode` when given."""
        log = self.directory / "calls.log"
        records = [json.loads(line) for line in
                   log.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in records if mode is None or r["mode"] == mode]

    def unanswered(self) -> list[Any]:
        """The schemas a `-p` asked for that the canned replies do not hold."""
        log = self.directory / "unanswered.log"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def in_days(days: float, *, now: float | None = None) -> str:
    """The ISO-8601 time `days` from now, as the command reports the end of a sign-in."""
    start = (datetime.now(timezone.utc) if now is None
             else datetime.fromtimestamp(now, timezone.utc))
    return (start + timedelta(days=days)).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z")


def write_stub_claude(directory: Path, *, expected_token: str = FAKE_TOKEN,
                      name: str = "claude", replies: bool = True) -> StubClaude:
    """Write the stub into `directory` (created; nothing else should live there) and
    return it, signed in by a browser login with no end date reported.

    `expected_token` is the value of `CLAUDE_CODE_OAUTH_TOKEN` the record calls
    "expected". `replies=False` leaves the canned replies out, for a test that only asks
    `auth status`: the table is read from the engine, which such a test has no use for."""
    directory.mkdir(parents=True, exist_ok=True)
    table: list[Any] = []
    marker = ""
    if replies:
        from tests import canned_replies

        table = [[schema, reply] for schema, reply in canned_replies.replies()]
        marker = canned_replies._BEFORE_THE_SCHEMA
    (directory / "stub.json").write_text(json.dumps({
        "token_sha256": hashlib.sha256(expected_token.encode()).hexdigest(),
        "before_the_schema": marker, "replies": table, "print": None,
        "usage": STUB_USAGE,
        "auth": {"stdout": "", "exit": 1},
    }), encoding="utf-8")
    (directory / "calls.log").write_text("", encoding="utf-8")
    script = directory / "stub_claude_main.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    path = directory / name
    # A shell script, not a `#!python` line: the interpreter of a test environment can
    # sit at a path longer than a kernel reads from a `#!` line. `-I -S`: the script
    # needs the standard library only, and nothing of the environment it is run in.
    path.write_text(f"#!/bin/sh\nexec {_sh_quoted(sys.executable)} -I -S "
                    f"{_sh_quoted(str(script))} \"$@\"\n", encoding="utf-8")
    path.chmod(0o755)
    stub = StubClaude(directory=directory, path=path)
    stub.signed_in()
    return stub
