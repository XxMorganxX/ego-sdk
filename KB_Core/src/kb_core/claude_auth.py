"""Health of the sign-in that the claude-cli inference provider runs on.

Consumed by BOTH the dashboard API and healthcheck, so the banner and the push
notification can never disagree about whether auth is fine.

**Where the answer comes from.** The `claude` command itself: `cli_login_status`
(`kb_core.ingest.claude_cli_client`) runs `claude auth status`, with the environment a
completion would get, and reads `loggedIn` and `loginExpiresAt` from what it prints. This
module reads no file of the CLI's. It used to take the end of the sign-in from the CLI's
private login file, a format with no compatibility promise, in the home directory of
whoever ran the service; an install signed in with a token in `CLAUDE_CODE_OAUTH_TOKEN`
has no such file at all.

**What is watched is the end of the LOGIN, not of the access token.** The access token
expires roughly every 6 hours and refreshes itself silently; alerting on it would fire
several times a day for a condition that resolves with nobody doing anything, and the
banner would be trained-out inside a week. Only the login ending (a cycle of about 29
days after `claude auth login`) needs a human.

**What has not been observed.** `loginExpiresAt` is documented as the latest expected end
of a stored login. Nobody has yet recorded, from a machine this engine runs on, that the
date it carries is that one and not the access token's, six hours ahead. That is why the
reader has a guard (`SHORT_EXPIRY_DAYS`): while the CLI says it is signed in, a date less
than a day ahead, or already past, is never a reason for `critical`. It is not `ok`
either: the level is `warn`, with the date and the days the CLI gave, so a login in its
last day is still announced. The cost of the guard is that last day: the level steps down
from `critical` to `warn`, and the healthcheck, which repeats a problem on every run,
says it once. The CLI saying it is signed out is `out`, as ever.

The cost of not saying `ok` falls on the other reading. If the date is the access
token's, it is hours ahead at every reading, so the level is `warn` for as long as the
CLI is signed in: the banner never goes away, the healthcheck keeps one standing warning
(its verdict stays `warnings`; it notified once), `kb serve` says at every start that the
sign-in has an end in sight, and the seven-day and two-day notices never come. Nothing
fails and nothing is `critical`, but the signal is worn out. Until the observation is
recorded, a machine whose operator relies on the banner's countdown should stay on the
version before this one.

An install signed in with a token reports no end date, so its level is `ok` until the CLI
says it is signed out: nothing here can say when a token ends.
"""
import os
import time
from collections.abc import Mapping

from kb_core.ingest.claude_cli_client import (
    LOGIN_CRITICAL_DAYS,
    LOGIN_WARN_DAYS,
    cli_login_status,
)

# The thresholds are the reader's: the start-up warning of `kb serve` uses the same ones.
WARN_DAYS = LOGIN_WARN_DAYS
CRITICAL_DAYS = LOGIN_CRITICAL_DAYS
# Bounded because this runs inside a dashboard request handler: an external binary that
# hangs would wedge the API.
_CLI_TIMEOUT = 5.0


def claude_cli_in_use(env: "dict | None" = None) -> bool:
    """Whether inference.toml routes any task to claude-cli — the only thing this
    credential is for. With none (an Ollama-only install) a signed-out CLI strands
    nothing, so the banner and the healthcheck stay quiet and `claude` is never run.
    An unreadable routing file answers True: unsure means keep watching."""
    try:
        from kb_core.inference_routing import load_routing
        return any(r.provider == "claude-cli" for r in load_routing(env).values())
    except Exception:
        return True


# What the banner and healthcheck report when no task routes to claude-cli.
NOT_IN_USE = {"level": "ok", "logged_in": None, "days_left": None, "expires_at": None,
              "email": None, "in_use": False}


def claude_auth_status(*, now: "float | None" = None,
                       env: "Mapping[str, str] | None" = None) -> dict:
    """{level, logged_in, days_left, expires_at, email} — never any token.

    `level` is `out` when the CLI is not found, cannot be read or says it is signed out;
    `critical` and `warn` when the sign-in ends within `CRITICAL_DAYS` and `WARN_DAYS`;
    `warn` too, and never `critical`, when the end the CLI gives is less than a day
    ahead or past (the reader's `unconfirmed_end`: `days_left` and `expires_at` then
    carry that date, and `days_left` may be negative); `ok` otherwise, which includes a
    sign-in for which the CLI gives no end. `email` is always None: the reader passes no
    address on, and the key stays for the clients that read it. `env` is the environment
    the CLI is found in and run with (the process's own when left out); `now` is the
    clock, in epoch seconds, for tests. Never raises."""
    login = cli_login_status(os.environ if env is None else env, timeout=_CLI_TIMEOUT,
                             now=time.time() if now is None else now)
    if not login.signed_in:
        return {"level": "out", "logged_in": False, "days_left": None,
                "expires_at": None, "email": None}

    if login.unconfirmed_end is not None:
        # An end within a day, or past, while the CLI says it is signed in: said, and
        # never critical (see SHORT_EXPIRY_DAYS beside the reader).
        return {"level": "warn", "logged_in": True,
                "days_left": login.unconfirmed_days_left,
                "expires_at": login.unconfirmed_end.isoformat(), "email": None}

    days_left = login.days_left
    if days_left is None:
        level = "ok"                     # cannot measure -> say nothing
    elif days_left < CRITICAL_DAYS:
        level = "critical"
    elif days_left < WARN_DAYS:
        level = "warn"
    else:
        level = "ok"

    return {"level": level, "logged_in": True, "days_left": days_left,
            "expires_at": None if login.expires_at is None else login.expires_at.isoformat(),
            "email": None}
