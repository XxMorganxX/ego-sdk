"""`kb-mcp-consolidated`: rebuilds the derived concept layer (the KB's "sleep" — global
consolidation the per-memory enrichers can't do) when its inputs actually changed: polls a
cheap churn probe (KB_CONSOLIDATE_POLL), fires once writes are quiet (KB_CONSOLIDATE_QUIET)
and the enrichment backlog has drained, with KB_CONSOLIDATE_INTERVAL as a max-staleness
backstop; a failing pass backs off exponentially (2x poll, doubling, capped at 3600s)
instead of retrying every poll. Mirrors entity_resolve_daemon.py: own process, shares
KnowledgeBase. Concept coherence and labels use pinned Claude Sonnet 5; concept embeddings
use the install's embedder (`inference.toml [task.embed]`, the local model as shipped).

It also serves MANUAL rebuilds: the dashboard queues a concept_run_requests row and NOTIFYs
`kb_consolidate`, which wakes this loop in about a second. A claimed request forces a pass
the churn gate would have held — that is the point of the button. Consolidation stays
single-writer (this process), so a dashboard rebuild can never interleave with a churn pass.
"""
import contextlib
import logging
import os
import time
from datetime import datetime, timezone

import psycopg

from kb_core import extras
from kb_core import logs
from kb_core.concept_judge import SYSTEM_FILE as CONCEPT_SYSTEM_FILE
from kb_core.concepts import HYSTERESIS as CONCEPT_HYSTERESIS
from kb_core.consolidate import (CONCEPT_HOLD_DAYS, CONCEPT_REVIVE_DAYS, CONCEPT_STRIKES,
                                 RELABEL_OVERLAP, build_consolidation_clients, env_flag,
                                 run_once, should_consolidate)
from kb_core.db import connect
from kb_core.engine import open_or_exit, require_llm_passes, start_schema
from kb_core.ingest.inference import ProviderUnavailable
from kb_core.knowledge_base import ConsolidationBusy, KnowledgeBase
from kb_core.lobes import (HYSTERESIS, LOBE_SYSTEM_FILE, MIN_COHESION,
                           RECLUSTER_DRIFT, REVIVE_DAYS)
from kb_core.tenancy import daemon_policy

_log = logging.getLogger("kb_core.consolidate_daemon")

_WAKE_CHANNEL = "kb_consolidate"


def preflight_prompts(kb: KnowledgeBase, *, lobes: bool = True) -> None:
    """Resolve the concept-labeler's system prompt once at daemon start, so a broken
    overlay (missing file, bad/cyclic include) raises PolicyError immediately instead of
    waiting for the churn gate to fire — which could be hours or days after a bad deploy,
    and by then the failure would only surface mid-pass (see kb_core.consolidate). The
    lobe labeller's prompt is checked too (only when lobes are on)."""
    kb.prompt(CONCEPT_SYSTEM_FILE)
    if lobes:
        kb.prompt(LOBE_SYSTEM_FILE)


def _open_listen(dsn: str):
    """A dedicated autocommit connection LISTENing for manual rebuild requests. Separate
    from the pool because it must stay parked on one session; reopened by the caller after
    any drop, so a click is never lost for longer than one poll."""
    # No schema: it reads no table, and a notification channel belongs to the database.
    conn = connect(dsn, autocommit=True)
    conn.execute(f"LISTEN {_WAKE_CHANNEL}")
    return conn


def _wait(listen, delay: float) -> None:
    """Idle up to `delay`, waking early on the first NOTIFY. Payloads are ignored — the
    request table is the queue, the notification is only a doorbell. Notifications that
    arrive mid-pass are buffered by Postgres for this session and delivered here, so a
    click during a run is served by the NEXT pass rather than lost."""
    for _note in listen.notifies(timeout=delay):
        break


def _pause_delay(until, poll: float) -> float:
    """Seconds to idle for a provider pause ending at `until` (None = unknown): at least
    one poll, at most an hour, so a manual click is still re-tried within the hour."""
    left = (until - datetime.now(timezone.utc)).total_seconds() if until else poll
    return max(poll, min(left, 3600.0))


def main() -> None:
    # Before a database is opened and before the loop: the loop below survives any
    # failed pass, so without the clustering packages it would fail every pass and
    # keep running. It stops here instead, with one line.
    logs.configure_entry_point()
    extras.require_or_exit("graph", "kb-mcp-consolidated")
    env = os.environ
    policy = daemon_policy(env)          # tenant mode: the registry's, never ./policy.toml
    engine = open_or_exit("consolidated", policy=policy, env=env)
    require_llm_passes(engine, "consolidated")   # before anything is migrated or written
    start_schema(engine, "consolidated")
    kb, pool = engine.kb, engine.pool
    # From here on, the environment as the engine's config sees it: the same mapping
    # unless a kb.toml relocates a default file or switches embedding off.
    env = engine.env
    lobes = env_flag(env.get("KB_CONSOLIDATE_LOBES"), True)
    preflight_prompts(kb, lobes=lobes)
    label_client, embedding_client = build_consolidation_clients(env, pool=pool, kb=kb)
    # The labeler's remote provider, if any. Its provider_pause row is shared with every
    # daemon on this database: a pause the ingest lane recorded holds consolidation too.
    label_provider = getattr(label_client, "provider", None)
    if label_provider == "local":
        label_provider = None
    dsn = engine.dsn

    knn_k = int(env.get("KB_CONSOLIDATE_KNN_K", "8"))
    min_sim = float(env.get("KB_CONSOLIDATE_MIN_SIM", "0.55"))
    resolution = float(env.get("KB_CONSOLIDATE_RESOLUTION", "1.0"))
    min_size = int(env.get("KB_CONSOLIDATE_MIN_SIZE", "3"))
    entity_share = float(env.get("KB_CONSOLIDATE_ENTITY_SHARE", "0.25"))
    hub_share_raw = float(env.get("KB_CONSOLIDATE_HUB_SHARE", "0.10"))
    hub_share = hub_share_raw if hub_share_raw > 0 else None
    lift_raw = float(env.get("KB_CONSOLIDATE_MIN_COHERENCE_LIFT", "0"))
    min_lift = lift_raw if lift_raw > 0 else None
    entity_alpha = float(env.get("KB_CONSOLIDATE_ENTITY_ALPHA", "1.0"))
    lobe_resolution = float(env.get("KB_CONSOLIDATE_LOBE_RESOLUTION", "3.0"))
    lobe_label_share = float(env.get("KB_CONSOLIDATE_LOBE_LABEL_SHARE", "0.40"))
    lobe_label_k = int(env.get("KB_CONSOLIDATE_LOBE_LABEL_K", "3"))
    lobe_min_cohesion = float(env.get("KB_CONSOLIDATE_LOBE_MIN_COHESION",
                                        str(MIN_COHESION)))
    lobe_warm_start = env_flag(env.get("KB_CONSOLIDATE_LOBE_WARM_START"), True)
    lobe_hysteresis = float(env.get("KB_CONSOLIDATE_LOBE_HYSTERESIS", str(HYSTERESIS)))
    lobe_recluster_drift = float(env.get("KB_CONSOLIDATE_LOBE_RECLUSTER_DRIFT",
                                         str(RECLUSTER_DRIFT)))
    lobe_revive_days = int(env.get("KB_CONSOLIDATE_LOBE_REVIVE_DAYS", str(REVIVE_DAYS)))
    warm_start = env_flag(env.get("KB_CONSOLIDATE_WARM_START"), True)
    hysteresis = float(env.get("KB_CONSOLIDATE_HYSTERESIS", str(CONCEPT_HYSTERESIS)))
    revive_days = float(env.get("KB_CONSOLIDATE_REVIVE_DAYS", str(CONCEPT_REVIVE_DAYS)))
    label_reuse = env_flag(env.get("KB_CONSOLIDATE_LABEL_REUSE"), True)
    relabel_overlap = float(env.get("KB_CONSOLIDATE_RELABEL_OVERLAP",
                                    str(RELABEL_OVERLAP)))
    hold_days = float(env.get("KB_CONSOLIDATE_HOLD_DAYS", str(CONCEPT_HOLD_DAYS)))
    strikes = int(env.get("KB_CONSOLIDATE_STRIKES", str(CONCEPT_STRIKES)))
    poll = float(env.get("KB_CONSOLIDATE_POLL", "60"))
    quiet = float(env.get("KB_CONSOLIDATE_QUIET", "180"))
    period = float(env.get("KB_CONSOLIDATE_INTERVAL", "86400"))  # max-staleness backstop

    # Single writer: any row still 'running' at startup belongs to a process that died.
    # Skipped when a CLI pass holds the advisory lock (see sweep_orphaned_concept_runs).
    swept = kb.sweep_orphaned_concept_runs()
    if swept:
        _log.info(f"[consolidated] swept {swept} orphaned running run(s)")

    _log.info(f"[consolidated] up — knn_k={knn_k} min_sim={min_sim} "
              f"resolution={resolution} min_size={min_size} "
              f"entity_share={entity_share} hub_share={hub_share} "
              f"min_coherence_lift={min_lift} entity_alpha={entity_alpha} "
              f"lobes={lobes} lobe_resolution={lobe_resolution} "
              f"lobe_label_share={lobe_label_share} lobe_label_k={lobe_label_k} "
              f"lobe_min_cohesion={lobe_min_cohesion} "
              f"lobe_warm_start={lobe_warm_start} "
              f"lobe_hysteresis={lobe_hysteresis} "
              f"lobe_recluster_drift={lobe_recluster_drift} "
              f"lobe_revive_days={lobe_revive_days} "
              f"warm_start={warm_start} hysteresis={hysteresis} "
              f"revive_days={revive_days:g} label_reuse={label_reuse} "
              f"relabel_overlap={relabel_overlap} hold_days={hold_days:g} "
              f"strikes={strikes} "
              f"poll={poll:g}s quiet={quiet:g}s "
              f"backstop={period:g}s wake={_WAKE_CHANNEL}")
    last_reason = None
    fail_streak = 0
    listen = None
    try:
        while True:
            delay = poll
            if listen is None or listen.closed:
                listen = _open_listen(dsn)
            claimed: "list[int]" = []
            try:
                # A manual request outranks the churn gate: the human already decided.
                claimed = kb.claim_consolidation_requests()
                if claimed:
                    fire, reason = True, "manual"
                else:
                    signal = kb.consolidation_signal()
                    fire, reason = should_consolidate(signal, quiet_s=quiet,
                                                      backstop_s=period)
                paused = (kb.provider_paused(label_provider)
                          if fire and label_provider is not None else None)
                if paused is not None:
                    # Labelling would only hit a dead provider. Hold, keep any click.
                    kb.release_consolidation_requests(claimed)
                    claimed = []
                    fire, reason = False, f"{label_provider} paused"
                    delay = _pause_delay(paused, poll)
                if reason != last_reason:
                    _log.info(f"[consolidated] state: {reason}"
                              f"{'' if fire else ' — holding'}")
                    last_reason = reason
                if fire:
                    r = run_once(kb, label_client, embedding_client=embedding_client,
                                 knn_k=knn_k, knn_min_sim=min_sim, resolution=resolution,
                                 min_memories=min_size, entity_share=entity_share,
                                 hub_share=hub_share,
                                 min_coherence_lift=min_lift, entity_alpha=entity_alpha,
                                 lobes=lobes, lobe_resolution=lobe_resolution,
                                 lobe_label_share=lobe_label_share,
                                 lobe_label_k=lobe_label_k,
                                 lobe_min_cohesion=lobe_min_cohesion,
                                 lobe_warm_start=lobe_warm_start,
                                 lobe_hysteresis=lobe_hysteresis,
                                 lobe_recluster_drift=lobe_recluster_drift,
                                 lobe_revive_days=lobe_revive_days,
                                 concept_warm_start=warm_start,
                                 concept_hysteresis=hysteresis,
                                 concept_revive_days=revive_days,
                                 concept_label_reuse=label_reuse,
                                 concept_relabel_overlap=relabel_overlap,
                                 concept_hold_days=hold_days, concept_strikes=strikes,
                                 trigger_reason=reason)
                    if claimed:
                        kb.finish_consolidation_requests(claimed, r.get("run_id"), None)
                        claimed = []
                    hub_bit = f"hub_dropped={r.get('hub_dropped', 0)}"
                    if min_lift is not None:
                        hub_bit += f" gate=coherence>={min_lift}"
                    elif hub_share is not None:
                        hub_bit += f" gate=hub_share:{hub_share}"
                    _log.info(f"[consolidated] run {r.get('run_id')}: "
                              f"communities={r['communities']} kept={r['kept']} "
                              f"created={r['created']} updated={r['updated']} "
                              f"retired={r['retired']} discarded={r['discarded']} "
                              f"{hub_bit} "
                              f"label_failures={r.get('label_failures', 0)} "
                              f"embed_failures={r.get('embed_failures', 0)}")
                    _log.info(f"[consolidated] stability revived={r.get('concepts_revived')} "
                              f"labels_reused={r.get('labels_reused')} "
                              f"label_calls={r.get('label_calls')} "
                              f"held_incoherent={r.get('held_incoherent')} "
                              f"strikes={r.get('concept_strikes')} "
                              f"struck_out={r.get('struck_out')} "
                              f"partition_kept={r.get('partition_kept')}")
                    if r.get("label_failures"):
                        _log.warning(f"[consolidated] WARNING: {r['label_failures']} concept-label "
                                     f"call(s) failed — those names fell back to placeholders. "
                                     f"first error: {r.get('label_error')}")
                    if r.get("embed_failures"):
                        _log.warning(f"[consolidated] WARNING: {r['embed_failures']} concept "
                                     f"embedding(s) failed — those concepts are unreachable by the "
                                     f"label-cosine retrieval arm until the next run. "
                                     f"first error: {r.get('embed_error')}")
                    if lobes and r.get("lobe_error"):
                        _log.warning(f"[consolidated] WARNING: lobe step failed, concepts kept "
                                     f"their lobes: {r['lobe_error']}")
                    elif lobes and "lobes" in r:
                        _log.info(f"[consolidated] lobes={r.get('lobes')} "
                                  f"new={r.get('lobes_new')} "
                                  f"retired={r.get('lobes_retired')} "
                                  f"rejected={r.get('lobes_rejected')} "
                                  f"unassigned={r.get('concepts_unassigned')} "
                                  f"revived={r.get('lobes_revived')} "
                                  f"reclustered={r.get('lobe_reclustered')} "
                                  f"drift={r.get('lobe_drift')} "
                                  f"placed={r.get('lobes_placed')} "
                                  f"label_failures={r.get('lobe_label_failures', 0)}")
                    last_reason = None       # next hold state logs afresh after a run
                fail_streak = 0
            except ConsolidationBusy as exc:
                # A `kb-consolidate --apply` pass holds the lock. Put the claim back so
                # the click survives to the next poll instead of dying on someone
                # else's run; this is not a failure, so no backoff.
                kb.release_consolidation_requests(claimed)
                _log.info(f"[consolidated] deferring: {exc}")
                last_reason = None
            except ProviderUnavailable as exc:
                # The labeler's provider is down (tenant agent offline, claude-cli out of
                # quota): not a failure of the pass. run_once already paused the provider
                # and wrote no concepts; put the click back (like ConsolidationBusy) and
                # wait for the provider's own pause window.
                kb.release_consolidation_requests(claimed)
                claimed = []
                delay = _pause_delay(exc.until, poll)
                _log.warning(f"[consolidated] {exc.provider} unavailable: {exc}; "
                             f"retrying in {delay:g}s")
                last_reason = None
            except Exception as exc:               # never let one bad pass kill the loop
                if claimed:
                    kb.finish_consolidation_requests(claimed, None, str(exc))
                fail_streak = min(fail_streak + 1, 6)
                delay = min(poll * (2 ** fail_streak), 3600.0)
                _log.warning(f"[consolidated] pass failed: {exc} — retrying in {delay:g}s")
                last_reason = None       # next poll re-logs its state after recovery
            try:
                _wait(listen, delay)
            except psycopg.OperationalError as exc:
                _log.warning(f"[consolidated] wake channel dropped: {exc}; reconnecting")
                with contextlib.suppress(Exception):
                    listen.close()
                listen = None
                time.sleep(1.0)
    except KeyboardInterrupt:
        _log.info("[consolidated] shutting down")
    finally:
        if listen is not None:
            with contextlib.suppress(Exception):
                listen.close()


if __name__ == "__main__":
    main()
