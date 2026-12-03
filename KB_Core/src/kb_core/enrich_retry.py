"""Automatic, bounded retry of TRANSIENT enrichment failures and bad model replies.

Policy only, no DB code.

mark_enrichment_failed makes a failure terminal for unchanged content, which is right for
a document the pipeline cannot digest and wrong for a hiccup: an inference timeout says the
model server was slow or busy at that moment, not that the note is bad. Left alone, every
such hiccup strands its node at 'failed' until someone presses "retry" on the dashboard.

The policy here closes that gap without creating a hot loop:

- only failures whose LATEST error belongs to a retryable family are retried
  (RETRYABLE_ERROR_TYPES — the error text's leading type name, as written by
  EnrichmentWorker: "InferenceError: ..."). Structural errors (UniqueViolation, a bug's
  ValueError) stay terminal: retrying cannot fix them.
- a node gets at most max_attempts() tries per round. Attempts are counted from
  ingest_log ('enrichment_failed' rows carrying the node's current content_hash, logged
  since its last successful enrichment), so there is no counter column to migrate or keep
  in sync, and an edit to the note or a later success starts fresh.
- tries are spaced: the Nth failure waits base_backoff() * BACKOFF_FACTOR**(N-1) before
  it is re-queued (10 min, 40 min by default), so a slow server is not hammered.

A bad model reply (MalformedReply: not JSON, or not the shape the code reads) is retried
under the same limit and the same waits. A failure row records the route
(`provider:model`) of the reply that failed. The worker decides the limit: it counts the
rows on every route its passes are configured with now, plus every row that records no
route (a timeout says nothing about which model would answer, so it counts whatever the
route), so the passes of one run share one budget though they may ride different models,
and a changed model starts a fresh count (KnowledgeBase.enrichment_tries). The sweep below
counts the same rows: the ingest daemon hands it the routes of the enrichers it runs
beside, so the wait after failures on two models is the wait after that many failures and
the logged attempt number is the try about to run. Unlike a timeout, a
bad reply never ends the node 'failed': the worker counts its own try and, on the last one
(or at once for a reply cut off at the token limit), marks the note done with the failed
pass recorded as attempted, so the pass runs again when the note or its vocabulary
changes.

After the last attempt of any other retryable failure the node stays 'failed' and
kb-healthcheck reports it: at that point it is a real problem, not noise. Known limit: a
node that used up its attempts without ever succeeding stays capped even if a bulk
re-enrich re-queues it; the manual retry on the dashboard still runs it.

Shared by KnowledgeBase.requeue_transient_failures (acts on it) and kb-healthcheck (which
must not page for a failure that is about to be retried on its own).
"""
from __future__ import annotations

import math
import os
from collections.abc import Iterable
from datetime import timedelta

# Leading type names (the text before the first ':' of the logged error) that mean "the
# call failed in transit" or "the model's reply could not be used", not "this document is
# bad". ProviderUnavailable never lands here: the worker defers those instead of failing
# them.
RETRYABLE_ERROR_TYPES: "tuple[str, ...]" = ("InferenceError", "MalformedReply")

# The leading type name of a bad reply's failure row. kb-healthcheck leaves these out of
# its "provider may be down" alarm: a model that answers badly is answering.
BAD_REPLY_ERROR_TYPE = "MalformedReply"

BACKOFF_FACTOR = 4


def _env_number(name: str, default: float) -> float:
    """A numeric setting, falling back to the default on a missing, non-numeric or
    non-finite value: a typo in .env must not stop the sweep or the healthcheck."""
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def max_attempts() -> int:
    """Total tries per round, the first one included (KB_ENRICH_MAX_ATTEMPTS, default 3).
    1 disables automatic retry."""
    return max(1, int(_env_number("KB_ENRICH_MAX_ATTEMPTS", 3)))


def base_backoff() -> timedelta:
    """Wait after the first failure (KB_ENRICH_RETRY_BACKOFF_MINUTES, default 10); each
    later failure waits BACKOFF_FACTOR times longer than the one before."""
    return timedelta(minutes=max(0.0, _env_number("KB_ENRICH_RETRY_BACKOFF_MINUTES", 10)))


# How long past its due time a candidate may sit at 'failed' before kb-healthcheck stops
# treating it as "about to be retried": the sweep runs every enrichment tick (minutes), so
# a candidate this overdue means the sweep is not running, which must not stay silent.
OVERDUE_GRACE = timedelta(minutes=30)

# kb-healthcheck pages when this many transient failures land within an hour: a few
# timeouts are the noise this module absorbs, a burst means the inference server is down
# or badly overloaded and should not wait for retries to run out.
TRANSIENT_BURST = 10


def same_route_sql(stored: str, current: str) -> str:
    """SQL that is true when a failure on route `stored` counts as one on route `current`
    (two SQL text expressions): kb_core.reply.same_route, the same route or the same
    provider where either side's model is unknown (`<provider>:?`). A route's provider
    is the text before its first colon; a model name may hold colons of its own.

    Kept here, with no import, because the retry sweep below needs the rule as well as
    kb_core.reply_record (which reads this module's settings and re-exports it)."""
    def unknown(r: str) -> str:
        return f"(({r}) = split_part({r}, ':', 1) || ':?')"
    return (f"(({stored}) = ({current}) OR (split_part({stored}, ':', 1) "
            f"= split_part({current}, ':', 1) AND split_part({stored}, ':', 1) <> '' "
            f"AND ({unknown(stored)} OR {unknown(current)})))")


# Failed nodes that automatic retry will still pick up: latest error retryable, attempts
# left. One row per node: node_id, attempts, last_at, error, every_route. Ignores the
# backoff clock; the requeue and the healthcheck each add their own time condition.
# Only failures since the node's last SUCCESSFUL enrichment count (enriched_at is written
# by mark_enriched alone): a note that timed out twice last month, was then enriched, and
# is re-enriched today starts with a full budget rather than one try.
# `attempts` counts what the worker counts (KnowledgeBase.enrichment_tries): a row counts
# when it records no route (a timeout), or the latest failure records none, or its route is
# the latest failure's or one of %(routes)s, the routes the enrichment passes are
# configured with now. The passes of one run can ride two models, and a failure on each is
# a try of the note's one budget: counted per route, two failures on two models would wait
# the first wait twice and log the third try as the second. A row from a model no pass uses
# any more is left out, so a changed model starts again, as in the worker. With no routes
# only the latest failure's route counts, a lower bound of the worker's count.
# `every_route` counts every failure row of the version whatever its route: an upper bound
# of `attempts`, for a reader that cannot know the routes (the healthcheck runs in a
# process of its own and builds no enricher).
# Parameters: %(types)s (text[]), %(max_attempts)s, %(routes)s (text[]).
RETRY_CANDIDATES_SQL = f"""
    SELECT node_id, count(*) FILTER (WHERE counts) AS attempts, max(at) AS last_at,
           max(latest_error) AS error, count(*) AS every_route
    FROM (
        SELECT node_id, at, latest_error,
               (route IS NULL OR latest_route IS NULL
                OR {same_route_sql("route", "latest_route")}
                OR EXISTS (SELECT 1 FROM unnest(%(routes)s::text[]) AS r(configured)
                           WHERE {same_route_sql("route", "r.configured")})) AS counts
        FROM (
            SELECT n.id AS node_id, l.at, l.detail->>'route' AS route,
                   first_value(l.detail->>'error') OVER w AS latest_error,
                   first_value(l.detail->>'route') OVER w AS latest_route
            FROM nodes n
            JOIN ingest_log l ON l.node_id = n.id
            WHERE n.enrichment_status = 'failed'
              AND l.event = 'enrichment_failed'
              AND l.content_hash = n.content_hash
              AND l.at > coalesce(n.enriched_at, '-infinity'::timestamptz)
            WINDOW w AS (PARTITION BY n.id ORDER BY l.at DESC, l.id DESC)
        ) failures
    ) f
    GROUP BY node_id
    HAVING count(*) FILTER (WHERE counts) < %(max_attempts)s
       AND split_part(max(latest_error), ':', 1) = ANY(%(types)s)
"""


def candidate_params(routes: "Iterable[str]" = ()) -> dict:
    """The parameters RETRY_CANDIDATES_SQL reads; `routes` are the routes the enrichment
    passes are configured with now (none: only the latest failure's route counts)."""
    return {"types": list(RETRYABLE_ERROR_TYPES), "max_attempts": max_attempts(),
            "routes": sorted(set(routes))}
