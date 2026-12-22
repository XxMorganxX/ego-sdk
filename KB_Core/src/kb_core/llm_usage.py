"""What the engine's model and embedding calls cost in tokens, and the ceiling on it.

**What is counted.** Every reply a client received from a provider is one call, recorded
in the table `llm_usage` (migration `0065_llm_usage`) under the UTC calendar day, the
provider, the routing task and the model. Its tokens are the ones the provider reported
for it, in four kinds: input, output, cache read and cache write. A reply that carries no
count that can be read is one *unknown* call and adds no tokens: nothing is ever
estimated, so the token columns are a lower bound whenever a row has unknown calls. A
call that never got a reply (the provider refused it, the connection failed, it timed
out) is not counted.

**Who reports what.** The Anthropic Messages API and an OpenAI-compatible endpoint send
a `usage` block with every reply. The `claude` command reports tokens only in its JSON
result, which the engine asks for when `[provider.claude-cli]` sets `count_tokens` or
`daily_tokens`; in the text mode it runs in otherwise, every call is unknown. The local
inference server and a tenant's agent report nothing, so their calls are always unknown.

**The seam.** A client calls `report` once per reply it received, with the `Usage` a
parser below read from the reply, or None. `report` looks up `client.usage_sink`, which
`kb_core.inference_routing.InferenceRouter` sets on the clients it builds; a client
nobody gave a sink (`usage_sink = None`, the class default) records nothing and costs one
attribute read. The sink is anything with `record_llm_usage`: a `KnowledgeBase`, a tenant
proxy (which resolves to the database the calling thread is serving), or `PoolSink`.
All of them end in `record`, the one statement that writes a row.

**The task.** A completion is recorded under its routing task, a member of
`kb_core.inference_routing.TASKS`, never under a name an operator wrote: `task_of` maps
the call name `kb_core.reply.watch` was given (which `watch` leaves in `CURRENT_CALL` for
the length of its block) through `TASK_ALIASES`, and anything that is not a completion
task after that is `other` (a pass a host named itself, a call outside `watch`). An
embedding is always `embed`.

**The ceiling.** `daily_tokens = N` in a `[provider.<name>]` block of inference.toml is a
ceiling on the tokens that provider reports in one UTC calendar day, all four kinds added
together. After a recorded call that is not interactive, the provider's day is summed,
and at or over the ceiling the provider is paused until the next 00:00 UTC, in the table
every other pause is kept in (`provider_pause`) through the statement
`KnowledgeBase.pause_provider` runs (`PROVIDER_PAUSE_SQL`). So everything that honours or
shows a pause does so for this one, and there is no second gate. A call is interactive
when a person is waiting for it: one inside `watch(..., brake=False)`, or an embedding
from a client the router built with a caller's own timeout. Its tokens count toward the
day, but it never writes the pause: the next call a daemon makes does. With no ceiling
set, which is the default, nothing is summed and nothing is ever paused here.

**Counting adds no failure mode.** `report` and `record` catch everything: a reply whose
usage cannot be read or recorded is returned to its caller unchanged. A record that could
not be written is counted in the process and said in the log, once at the first loss and
then at most once an hour with the number lost since, so that an undercount in `kb usage`
is never silent. A database with no `llm_usage` table, or a role that may not write it,
turns recording off for that database in this process after one line that names the
migration. A record waits at most `ACQUIRE_TIMEOUT` seconds for a pooled connection.

Nothing here logs at INFO and nothing writes to stdout: the lines are WARNING records of
the logger `kb_core.llm_usage`, which reach stderr in every shipped command.

Standard library only, so the clients and a bare install can import it.
"""
from __future__ import annotations

import contextvars
import logging
import threading
import weakref
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any

from kb_core import telemetry
from kb_core.inference_limits import budget_key

_log = logging.getLogger(__name__)

# The migration that creates the table, as an operator is told to look for it.
MIGRATION = "0065_llm_usage"

# The two kinds of call a client reports.
COMPLETION = "completion"
EMBED = "embed"

# The task an embedding is recorded under, and the one a completion gets when its call
# name is not a routing task.
EMBED_TASK = "embed"
OTHER_TASK = "other"

# Call names `kb_core.reply.watch` is given that are not the name of the task they are
# routed as: the backfill judge asks the meaning gate's client, and a lobe is labelled
# by the concept labeller's.
TASK_ALIASES = {"denoise_instances": "meaning_gate", "lobe_label": "concept_label"}

# Seconds a record waits for a connection of the pool before it is given up as lost. A
# model call takes seconds to minutes, so this is short beside the call it follows, and
# long enough for a pool that is merely busy.
ACQUIRE_TIMEOUT = 2.0

# How often, at most, the count of lost records is said again after the first loss.
LOST_REPORT_EVERY = timedelta(hours=1)

# SQLSTATE of a table that does not exist and of a role that may not write it.
_NO_TABLE = "42P01"
_NO_PRIVILEGE = "42501"


@dataclass(frozen=True)
class Usage:
    """The tokens one reply cost, in the four kinds a provider reports. Each is the
    provider's own number: nothing is derived from another or from the text."""

    input: int
    output: int
    cache_read: int = 0
    cache_write: int = 0

    @property
    def total(self) -> int:
        """All four kinds added together: what a ceiling is compared with."""
        return self.input + self.output + self.cache_read + self.cache_write


# ---- reading what a provider reported -----------------------------------------------------

_ABSENT = object()


def _count(value: Any) -> int | None:
    """`value` when it is a token count: a whole number, zero or more. `type`, not
    isinstance: True is an int to Python and is not a count."""
    if type(value) is not int or value < 0:
        return None
    return value


def _field(block: Any, key: str) -> Any:
    """`key` of a usage block that is a JSON object or an SDK's object; `_ABSENT` when
    the block has no such key."""
    if isinstance(block, dict):
        return block.get(key, _ABSENT)
    return getattr(block, key, _ABSENT)


def _usage(block: Any, input_key: str, output_key: str | None,
           cache_read_key: str | None = None, cache_write_key: str | None = None) -> Usage | None:
    """The `Usage` a block reports, or None when it cannot be read.

    The input and the output count must both be there and be counts. A cache count that
    is absent or null is zero, which is how a provider says that nothing was cached; one
    that is present and is not a count makes the whole block unknown, since a block that
    is wrong in one place is not trusted in another. `output_key=None` is for a reply
    that has no output tokens by its nature (an embedding)."""
    if block is None:
        return None
    counts = []
    for key in (input_key, output_key):
        if key is None:
            counts.append(0)
            continue
        count = _count(_field(block, key))
        if count is None:
            return None
        counts.append(count)
    for key in (cache_read_key, cache_write_key):
        value = _field(block, key) if key is not None else _ABSENT
        if value is _ABSENT or value is None:
            counts.append(0)
            continue
        count = _count(value)
        if count is None:
            return None
        counts.append(count)
    return Usage(*counts)


def from_claude_envelope(envelope: Any) -> Usage | None:
    """The tokens a `claude -p --output-format json` result envelope reports, or None.

    Read from the four scalar counts of its `usage` object. The objects nested in it
    (`server_tool_use`, `cache_creation`) and its `iterations` list repeat or break down
    those counts and are not read. Never raises."""
    try:
        block = envelope.get("usage") if isinstance(envelope, dict) else None
        if not isinstance(block, dict):
            return None
        return _usage(block, "input_tokens", "output_tokens",
                      "cache_read_input_tokens", "cache_creation_input_tokens")
    except Exception:
        return None


def from_anthropic(usage: Any) -> Usage | None:
    """The tokens the `usage` of a Messages API reply reports, or None. `usage` is the
    SDK's object or the JSON object it was parsed from. Never raises."""
    try:
        return _usage(usage, "input_tokens", "output_tokens",
                      "cache_read_input_tokens", "cache_creation_input_tokens")
    except Exception:
        return None


def from_openai(usage: Any, *, embedding: bool = False) -> Usage | None:
    """The tokens the `usage` object of an OpenAI-compatible reply reports, or None.

    A completion must report `prompt_tokens` and `completion_tokens`; a `total_tokens`
    alone is not split into the two and is unknown. The objects nested in it
    (`prompt_tokens_details`, `completion_tokens_details`) break those two counts down
    and are not read, so cached tokens stay inside the input count, where this wire
    shape puts them. `embedding=True` reads the reply to an embeddings request, which
    has no output tokens and reports `prompt_tokens` only. Never raises."""
    try:
        if not isinstance(usage, dict):
            return None
        return _usage(usage, "prompt_tokens", None if embedding else "completion_tokens")
    except Exception:
        return None


# ---- which call this is -------------------------------------------------------------------

# (call name, brake) of the `kb_core.reply.watch` block the current thread is inside, or
# None outside one. `brake` is that block's own flag: False marks a call a person is
# waiting for, which may never pause a provider.
CURRENT_CALL: contextvars.ContextVar[tuple[str, bool] | None] = contextvars.ContextVar(
    "kb_core_llm_call", default=None)


def task_of(call: str | None) -> str:
    """The routing task a completion made under the call name `call` is recorded as: the
    name itself or its alias when that is a completion task of
    `kb_core.inference_routing.TASKS`, and `other` for anything else."""
    # Imported here: that module imports the clients, and the clients import this one.
    from kb_core.inference_routing import COMPLETION as COMPLETION_KIND, TASKS

    if not isinstance(call, str):
        return OTHER_TASK
    name = TASK_ALIASES.get(call, call)
    spec = TASKS.get(name)
    return name if spec is not None and spec.kind == COMPLETION_KIND else OTHER_TASK


# ---- the seam -----------------------------------------------------------------------------

def report(client: Any, *, kind: str, usage: Usage | None, model: str | None = None) -> None:
    """Record one reply `client` received: called by every client, once per reply, with
    the usage it read from it or None when the reply reported none.

    `kind` is `COMPLETION` or `EMBED`. `model` is for a client whose model cannot be read
    from an attribute without asking its server; left out, it is `client.model` for a
    completion and `client.embed_model` for an embedding. Records nothing for a client
    with no `usage_sink`. Never raises: the reply is the caller's to return whatever
    happens here.

    While telemetry is on (`kb_core.telemetry`) the same call and the same `usage` are
    also counted as the metrics `kb.llm.calls` and `kb.llm.tokens`, under the provider
    and the task the row is recorded under, whether or not the client has a sink: the
    numbers are read once, here, so the table and the metrics never count apart."""
    try:
        sink = getattr(client, "usage_sink", None)
        observed = telemetry.enabled()
        if sink is None and not observed:
            return
        current = CURRENT_CALL.get()
        call, brake = current if current is not None else (None, True)
        provider = budget_key(str(getattr(client, "provider", None) or ""))
        task = EMBED_TASK if kind == EMBED else task_of(call)
        if observed:
            telemetry.llm_call(provider, task, usage)
        if sink is None:
            return
        if model is None:
            model = getattr(client, "embed_model" if kind == EMBED else "model", None)
        # Only a call nobody is waiting for may write the pause: see the module docstring.
        enforced = brake and getattr(client, "usage_enforce", True)
        sink.record_llm_usage(
            provider=provider, task=task,
            model=str(model or ""), usage=usage,
            ceiling=getattr(client, "usage_ceiling", None) if enforced else None)
    except Exception as exc:
        _lost(exc)


class PoolSink:
    """The sink of a router that was given a connection pool and no other: records into
    the database the pool connects to."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def record_llm_usage(self, *, provider: str, task: str, model: str,
                         usage: Usage | None, ceiling: int | None = None) -> None:
        record(self._pool, provider=provider, task=task, model=model, usage=usage,
               ceiling=ceiling)


# ---- the table ----------------------------------------------------------------------------

UPSERT_SQL = """
INSERT INTO llm_usage (day, provider, task, model, calls, unknown_calls,
                       input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
VALUES (%(day)s, %(provider)s, %(task)s, %(model)s, 1, %(unknown)s,
        %(input)s, %(output)s, %(cache_read)s, %(cache_write)s)
ON CONFLICT (day, provider, task, model) DO UPDATE SET
    calls = llm_usage.calls + 1,
    unknown_calls = llm_usage.unknown_calls + EXCLUDED.unknown_calls,
    input_tokens = llm_usage.input_tokens + EXCLUDED.input_tokens,
    output_tokens = llm_usage.output_tokens + EXCLUDED.output_tokens,
    cache_read_tokens = llm_usage.cache_read_tokens + EXCLUDED.cache_read_tokens,
    cache_write_tokens = llm_usage.cache_write_tokens + EXCLUDED.cache_write_tokens
"""

# What one provider has used in one day: the number a ceiling is compared with.
DAY_TOTAL_SQL = """
SELECT coalesce(sum(input_tokens + output_tokens + cache_read_tokens
                    + cache_write_tokens), 0) AS used
FROM llm_usage WHERE day = %(day)s AND provider = %(provider)s
"""

# The one statement that writes a provider pause: `KnowledgeBase.pause_provider` runs it
# for an outage and for the bad-reply brake, and `record` for a ceiling. GREATEST keeps
# the later of the old and the new `until`, so nothing shortens a pause in force, and the
# reason is the one of the pause that lasts longer: of two pauses that overlap, the row
# says why the provider is still paused when the shorter one has run out. `u` may be
# null, which means `dflt` from now.
PROVIDER_PAUSE_SQL = """
INSERT INTO provider_pause (provider, until, reason)
VALUES (%(p)s, coalesce(%(u)s, now() + %(dflt)s), %(r)s)
ON CONFLICT (provider) DO UPDATE SET
    until = GREATEST(provider_pause.until, EXCLUDED.until),
    reason = CASE WHEN EXCLUDED.until >= provider_pause.until
                  THEN EXCLUDED.reason ELSE provider_pause.reason END,
    updated_at = now()
"""

SUMMARY_SQL = """
SELECT day, provider, task, model, calls, unknown_calls,
       input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
FROM llm_usage WHERE day > %(since)s
ORDER BY day DESC, provider, task, model
"""


def _now() -> datetime:
    """The clock: the UTC day a call is counted in, when a pause ends and how often a
    loss is said all come from it. Read through the module, so a test can drive it."""
    return datetime.now(timezone.utc)


def next_period_start(now: datetime) -> datetime:
    """When the day `now` falls in ends: the next 00:00 UTC."""
    day = now.astimezone(timezone.utc).date()
    return datetime.combine(day + timedelta(days=1), time(0), tzinfo=timezone.utc)


def budget_reason(used: int, ceiling: int, day: Any) -> str:
    """The reason of a pause a ceiling wrote. Numbers and a date only."""
    return f"token budget: {used} of {ceiling} tokens on {day} UTC"


def _value(row: Any, key: str) -> Any:
    """`key` of a row from a pool that returns dict rows (the engine's) or tuples."""
    return row[key] if isinstance(row, dict) else row[0]


def record(pool: Any, *, provider: str, task: str, model: str, usage: Usage | None,
           ceiling: int | None = None) -> None:
    """Add one call to `llm_usage` in the database `pool` connects to, and, when
    `ceiling` is given, pause `provider` if its day has reached it.

    `usage=None` is a call whose tokens are unknown: it counts as a call and as an
    unknown call and adds no tokens. `ceiling` is the provider's `daily_tokens`, passed
    only for a call that may write the pause; with None nothing is summed. Never raises
    and never waits longer than `ACQUIRE_TIMEOUT` for a connection: see the module
    docstring for what happens to a record that cannot be written."""
    try:
        _report_pending_losses()
        if _is_off(pool):
            return
        now = _now().astimezone(timezone.utc)
        day = now.date()
        counts = usage if usage is not None else Usage(0, 0)
        crossed = None
        with pool.connection(timeout=ACQUIRE_TIMEOUT) as conn:
            conn.execute(UPSERT_SQL, {
                "day": day, "provider": provider, "task": task, "model": model,
                "unknown": 0 if usage is not None else 1,
                "input": counts.input, "output": counts.output,
                "cache_read": counts.cache_read, "cache_write": counts.cache_write})
            if ceiling is not None:
                used = int(_value(conn.execute(
                    DAY_TOTAL_SQL, {"day": day, "provider": provider}).fetchone(), "used"))
                if used >= ceiling:
                    until = next_period_start(now)
                    conn.execute(PROVIDER_PAUSE_SQL, {
                        "p": provider, "u": until, "dflt": timedelta(0),
                        "r": budget_reason(used, ceiling, day)})
                    crossed = (until, used)
        if crossed is not None:
            _announce(provider, day, crossed[0], crossed[1], ceiling)
    except Exception as exc:
        _lost(exc, pool)


class UsageTableMissing(RuntimeError):
    """The database has no `llm_usage` table: migration `0065_llm_usage` was not applied
    to it. The message names the migration and never the database."""

    def __init__(self) -> None:
        super().__init__(f"the database has no llm_usage table: migration {MIGRATION} "
                         "has not been applied to it")


def summary(pool: Any, days: int = 7) -> dict:
    """What `kb usage` prints, read from the database `pool` connects to.

    `rows` is every row of the last `days` UTC days, today included, newest day first.
    `today` adds up today's rows per provider. `pauses` is every pause in force, whatever
    wrote it. Dates and times are ISO-8601 text, in UTC whatever zone the database
    session is in, so the result is JSON as it stands.
    Raises `UsageTableMissing` on a database that lacks the table, and whatever the
    driver raises."""
    today = _now().astimezone(timezone.utc).date()
    with pool.connection() as conn:
        present = conn.execute(
            "SELECT to_regclass('llm_usage') IS NOT NULL AS present").fetchone()
        if not _value(present, "present"):
            raise UsageTableMissing()
        rows = conn.execute(
            SUMMARY_SQL, {"since": today - timedelta(
                days=min(max(1, int(days)), (today - date.min).days))}).fetchall()
        pauses = conn.execute(
            "SELECT provider, until, reason FROM provider_pause "
            "WHERE until > now() ORDER BY provider").fetchall()
    out_rows = [{**row, "day": row["day"].isoformat()} for row in rows]
    totals: dict[str, dict] = {}
    for row in out_rows:
        if row["day"] != today.isoformat():
            continue
        total = totals.setdefault(row["provider"], {
            "provider": row["provider"], "calls": 0, "unknown_calls": 0, "tokens": 0})
        total["calls"] += row["calls"]
        total["unknown_calls"] += row["unknown_calls"]
        total["tokens"] += (row["input_tokens"] + row["output_tokens"]
                            + row["cache_read_tokens"] + row["cache_write_tokens"])
    return {"today": today.isoformat(), "days": max(1, int(days)), "rows": out_rows,
            "today_by_provider": [totals[name] for name in sorted(totals)],
            "pauses": [{"provider": p["provider"],
                        "until": p["until"].astimezone(timezone.utc).isoformat(),
                        "reason": p["reason"]} for p in pauses]}


# ---- what the process remembers -----------------------------------------------------------

# One lock for the three things below. None of them is ever held across a database call.
_state_lock = threading.Lock()
# Every record lost since the process started; those lost since the last line that said
# so, the class of the latest cause, and when that line was written (None: nothing was
# lost yet in this process).
_lost_total = 0
_lost_count = 0
_lost_cause = ""
_lost_said_at: datetime | None = None
# The pools whose database has no table this role can write: recording is off for them.
_off: weakref.WeakSet = weakref.WeakSet()
# (provider, day) of every crossing this process has announced.
_announced: set[tuple[str, Any]] = set()


def reset() -> None:
    """Forget what the process remembers (tests, between cases)."""
    global _lost_total, _lost_count, _lost_cause, _lost_said_at
    with _state_lock:
        _lost_total, _lost_count, _lost_cause, _lost_said_at = 0, 0, "", None
        _off.clear()
        _announced.clear()


def lost_records() -> int:
    """How many records this process could not write, since it started."""
    return _lost_total


def _is_off(pool: Any) -> bool:
    try:
        return pool in _off
    except TypeError:               # a pool that cannot be weakly referenced is never off
        return False


def _turn_off(pool: Any) -> bool | None:
    """Stop recording through `pool`. True when this call turned it off, False when it
    was off already, None for a pool that cannot be remembered (its losses are then
    counted like any other)."""
    try:
        with _state_lock:
            if pool in _off:
                return False
            _off.add(pool)
            return True
    except TypeError:
        return None


def _announce(provider: str, day: Any, until: datetime, used: int,
              ceiling: int | None) -> None:
    """Say once per provider and day, in this process, that a ceiling paused it."""
    with _state_lock:
        if (provider, day) in _announced:
            return
        _announced.add((provider, day))
    _log.warning(f"[kb] token budget: {provider} paused until {until:%Y-%m-%d %H:%M%z}: "
                 f"{used} of {ceiling} tokens on {day} UTC")


def _lost(exc: BaseException, pool: Any = None) -> None:
    """Account for one record that could not be written. Never raises.

    Only the class of the cause is said: a driver's message can hold the address of the
    database."""
    try:
        global _lost_total, _lost_count, _lost_cause, _lost_said_at
        cause = type(exc).__name__
        if pool is not None and getattr(exc, "sqlstate", None) in (_NO_TABLE, _NO_PRIVILEGE):
            turned_off = _turn_off(pool)
            if turned_off is not None:
                with _state_lock:
                    _lost_total += 1
                if turned_off:
                    _log.warning(
                        f"[kb] llm usage: nothing is recorded for this database by this "
                        f"process: it has no llm_usage table this role can write "
                        f"({cause}). Migration {MIGRATION} creates it: run kb migrate, "
                        "then start the process again")
                return
        now = _now()
        with _state_lock:
            _lost_total += 1
            _lost_count += 1
            _lost_cause = cause
            if _lost_said_at is None:
                _lost_count, _lost_said_at = 0, now
                line = (f"[kb] llm usage: a record could not be written ({cause}), so kb "
                        "usage undercounts; further losses are said at most once an "
                        "hour, with their number")
            elif now - _lost_said_at >= LOST_REPORT_EVERY:
                line = _pending_line(now)
            else:
                return
        _log.warning(line)
    except Exception:
        pass


def _pending_line(now: datetime) -> str:
    """The line for the losses not said yet; the caller holds the lock. Counts them as
    said."""
    global _lost_count, _lost_said_at
    count, _lost_count, _lost_said_at = _lost_count, 0, now
    return (f"[kb] llm usage: {count} record{'' if count == 1 else 's'} could not be "
            f"written since the last report (latest cause: {_lost_cause}), so kb usage "
            "undercounts")


def _report_pending_losses() -> None:
    """Say the losses not said yet once their hour is up, also when nothing is being
    lost any more: a count must not wait for the next loss to be written."""
    if not _lost_count:
        return
    now = _now()
    with _state_lock:
        if (not _lost_count or _lost_said_at is None
                or now - _lost_said_at < LOST_REPORT_EVERY):
            return
        line = _pending_line(now)
    _log.warning(line)
