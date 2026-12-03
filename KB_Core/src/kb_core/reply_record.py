"""The stored record of a bad model reply: policy and SQL text only, no KnowledgeBase.

Two stores hold it. Every bad reply is one append-only `ingest_log` row, event
`reply_malformed`, whose detail names the call, the route (`provider:model`), the subject
and the reason (`<place in the reply>: expected <what>`, never reply text). That row is
what the health check and the dashboard count. The three calls that run on every daemon
tick (the meaning judge, the merge judge, the describer) also keep one row per subject in
`llm_call_attempts`, so a subject whose reply keeps failing is held back between tries
rather than asked again on the next tick: the same three tries, spaced 10 and 40 minutes
by default, that the enrichment lane gives a note (`enrich_retry`), then 30 days, or until
the route changes, since another model may answer where this one could not.

`KnowledgeBase` writes both (`record_bad_reply`, `note_call_failure`) and reads them
through `HELD_SQL` and `summary`.
"""
from __future__ import annotations

from datetime import timedelta
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from kb_core import enrich_retry
from kb_core.entities import ENTITY_CLASS, STATUS_ACTIVE
from kb_core.reply import BRAKE_PAUSE, BRAKE_STREAK

# The ingest_log event of one bad reply.
EVENT = "reply_malformed"

# How long a subject that used up its tries waits before it is asked again on the same
# route. Long, because the same input to the same model mostly fails the same way; not for
# ever, because a model behind a route can be updated in place.
REASK_AFTER = timedelta(days=30)

# A bad reply whose subject is not a node (a candidate's name, or a node that is gone) is
# logged against the nil UUID under this reserved source name: ingest_log.node_id and
# .source are NOT NULL.
NO_NODE = UUID(int=0)
NO_NODE_SOURCE = "enrichment"


def brake_reason(route: str) -> str:
    """The provider pause's reason when a route trips the brake. Names the route only."""
    return f"bad replies: {BRAKE_STREAK} in a row on {route}"


# Whether a failure on one route counts as one on another, in SQL (kb_core.reply.same_route).
# Defined in enrich_retry, whose retry sweep reads it too; named here for this module's
# readers.
same_route_sql = enrich_retry.same_route_sql


# True for a row of `llm_call_attempts` (alias `a`) whose subject is held back on the
# route: its last failure was on this route and its wait has not run out. The wait after
# the Nth failure is base * factor**(N-1) while tries are left, REASK_AFTER at the limit.
# A row on another route is never held: the new route is asked at once. A row whose model
# was unknown when it was written, or a route read now without its model, is the same
# route as any of its provider's (same_route_sql). The parameters are prefixed `held_`
# because the expression is spliced into statements that have parameters of their own
# (the describer's selection already has a `%(limit)s`).
HELD_SQL = (
    same_route_sql("a.route", "%(held_route)s::text") + " AND a.last_at > now() - CASE "
    "WHEN a.attempts >= %(held_limit)s THEN %(held_reask)s::interval "
    "ELSE %(held_base)s::interval * power(%(held_factor)s, a.attempts - 1) END"
)


# Deletes every row whose wait has run out and is at least REASK_AFTER old. Such a row holds
# nothing (HELD_SQL reads only rows inside their wait) and the summary does not count it, so
# it is only a stale count: kept, a name of a deleted note or a pair merged away, which is
# never asked again and so never cleared, would stay for ever. `note_call_failure` runs it
# before it writes, so the table holds no more than the rows of the last REASK_AFTER as of
# the latest failure, and a subject whose count is that old starts again at 1, as one at the
# limit does once its wait is over. The parameters are held_params'.
EXPIRED_SQL = (
    "DELETE FROM llm_call_attempts WHERE last_at <= now() - GREATEST("
    "%(held_reask)s::interval, CASE WHEN attempts >= %(held_limit)s "
    "THEN %(held_reask)s::interval "
    "ELSE %(held_base)s::interval * power(%(held_factor)s, attempts - 1) END)"
)


def held_params(route: str) -> dict:
    """The parameters HELD_SQL reads, for `route`."""
    return {
        "held_route": route,
        "held_limit": enrich_retry.max_attempts(),
        "held_base": enrich_retry.base_backoff(),
        "held_factor": enrich_retry.BACKOFF_FACTOR,
        "held_reask": REASK_AFTER,
    }


_LAST_DAY_SQL = """
    SELECT coalesce(detail->>'call', '') AS call, coalesce(detail->>'route', '') AS route,
           count(*) AS count
    FROM ingest_log
    WHERE event = %(event)s AND at > now() - interval '24 hours'
    GROUP BY 1, 2
    ORDER BY count DESC, call, route
"""

# Notes that were ended as done with a failed pass, while that failure still stands. The
# enrichment_done row must be the note's latest (at or after enriched_at, which only
# mark_enriched writes, in the same statement as the row) and of its current content. A
# pass with a re-analysis cursor stands until re-analysis has run it again:
# - extraction and the document kind while the attempted hash is set. mark_analyzed clears
#   it when the pass ran; mark_analysis_failed sets it again when it failed again.
# - the gate until re-analysis next stamps its clock: that visit asks the gate whatever its
#   outcome, and a bad reply there is a row of its own.
# Any other pass (discovery, classification, a host's own) has no cursor and stands until
# the note is enriched again.
_FAILED_NOTES_SQL = """
    SELECT count(DISTINCT n.id) AS n
    FROM ingest_log l JOIN nodes n ON n.id = l.node_id
    WHERE l.event = 'enrichment_done' AND l.detail ? 'failed_pass'
      AND n.enrichment_status = 'done'
      AND l.content_hash = n.content_hash
      AND l.at >= n.enriched_at
      AND CASE l.detail->>'failed_pass'
            WHEN 'extract_entities' THEN n.attempted_class_hash IS NOT NULL
            WHEN 'doc_kind' THEN n.attempted_kind_hash IS NOT NULL
            WHEN 'entity_gate' THEN n.last_gate_analyzed_at IS NULL
                                    OR n.last_gate_analyzed_at < l.at
            ELSE true
          END
"""

# Per-tick subjects at their limit, per call, counting only a subject that still needs its
# call: a row is deleted only by a usable reply or once it is REASK_AFTER old (EXPIRED_SQL),
# so a subject settled another way (an entity described or locked by hand, merged or
# deleted; a pair staged or blocked; a name blocked or promoted, or whose candidates are
# gone) would otherwise keep the warning up for the rest of the wait. Each condition is the
# one the call's own selection reads:
# - describe_entity: an active entity, blank and not locked (entities_missing_description);
# - merge_judge: both entities active, the pair neither a merge candidate nor blocked, in
#   either order (the subject is `<left id>:<right id>`);
# - meaning_gate: an unpromoted instance candidate of the name, no promoted one, no block.
# A call this module does not know is counted as it stands.
_AT_LIMIT_SQL = """
    SELECT a.call, count(*) AS n FROM llm_call_attempts a
    WHERE a.attempts >= %(limit)s AND a.last_at > now() - %(reask)s::interval
      AND CASE a.call
            WHEN 'describe_entity' THEN EXISTS (
                SELECT 1 FROM entities e
                WHERE e.node_id::text = a.subject AND e.status = %(active)s
                  AND NOT e.description_locked
                  AND (e.description IS NULL OR btrim(e.description) = ''))
            WHEN 'merge_judge' THEN
                (SELECT count(*) FROM entities e
                 WHERE e.status = %(active)s
                   AND e.node_id::text IN (split_part(a.subject, ':', 1),
                                           split_part(a.subject, ':', 2))) = 2
                AND NOT EXISTS (
                    SELECT 1 FROM entity_merge_candidates c
                    WHERE (c.left_id::text = split_part(a.subject, ':', 1)
                           AND c.right_id::text = split_part(a.subject, ':', 2))
                       OR (c.left_id::text = split_part(a.subject, ':', 2)
                           AND c.right_id::text = split_part(a.subject, ':', 1)))
                AND NOT EXISTS (
                    SELECT 1 FROM entity_merge_blocks b
                    WHERE (b.left_id::text = split_part(a.subject, ':', 1)
                           AND b.right_id::text = split_part(a.subject, ':', 2))
                       OR (b.left_id::text = split_part(a.subject, ':', 2)
                           AND b.right_id::text = split_part(a.subject, ':', 1)))
            WHEN 'meaning_gate' THEN
                EXISTS (SELECT 1 FROM entity_candidates c
                        WHERE c.normalized_name = a.subject AND c.entity_type <> %(cls)s
                          AND NOT c.promoted)
                AND NOT EXISTS (SELECT 1 FROM entity_candidates c
                                WHERE c.normalized_name = a.subject
                                  AND c.entity_type <> %(cls)s AND c.promoted)
                AND NOT EXISTS (SELECT 1 FROM entity_instance_blocks b
                                WHERE b.normalized_name = a.subject)
            ELSE true
          END
    GROUP BY a.call ORDER BY a.call
"""

# One entry per route that tripped the brake in the last BRAKE_PAUSE, its newest row.
_BRAKES_SQL = """
    SELECT route, at FROM (
        SELECT DISTINCT ON (coalesce(detail->>'route', ''))
               coalesce(detail->>'route', '') AS route, at, id
        FROM ingest_log
        WHERE event = %(event)s AND at > now() - %(window)s::interval
          AND detail->>'brake' = 'true'
        ORDER BY coalesce(detail->>'route', ''), at DESC, id DESC
    ) b
    ORDER BY at DESC, id DESC
"""


def summary(conn: psycopg.Connection) -> dict:
    """What the health check and the dashboard report about bad replies.

    `last_24h`: bad replies of the last 24 hours per call and route, most first;
    `last_24h_total` their sum; `notes_with_failed_pass`: notes ended as done with a pass
    that failed and still stands; `subjects_at_limit`: per-tick subjects held at their limit,
    per call; `brakes`: routes that tripped the brake in the last hour, newest first, with
    the time (ISO 8601) of their newest brake. Reads a database that has not run the
    migration of the counter table yet as having no subject at the limit, so a health check
    between a code update and a restart reports nothing false."""
    with conn.cursor(row_factory=dict_row) as cur:
        last_day = [{"call": r["call"], "route": r["route"], "count": int(r["count"])}
                    for r in cur.execute(_LAST_DAY_SQL, {"event": EVENT}).fetchall()]
        failed = int(cur.execute(_FAILED_NOTES_SQL).fetchone()["n"])
        at_limit: dict = {}
        if cur.execute("SELECT to_regclass('llm_call_attempts') IS NOT NULL AS here"
                       ).fetchone()["here"]:
            at_limit = {r["call"]: int(r["n"]) for r in cur.execute(
                _AT_LIMIT_SQL,
                {"limit": enrich_retry.max_attempts(), "reask": REASK_AFTER,
                 "active": STATUS_ACTIVE, "cls": ENTITY_CLASS}).fetchall()}
        brakes = [{"route": r["route"], "at": r["at"].isoformat()}
                  for r in cur.execute(_BRAKES_SQL,
                                       {"event": EVENT, "window": BRAKE_PAUSE}).fetchall()]
    return {
        "last_24h": last_day,
        "last_24h_total": sum(r["count"] for r in last_day),
        "notes_with_failed_pass": failed,
        "subjects_at_limit": at_limit,
        "brakes": brakes,
    }
