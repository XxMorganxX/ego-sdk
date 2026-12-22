"""`kb-mcp-ingestd`: one always-on process — push receiver + per-source scheduler.

build_jobs is the single place every source becomes a standard scheduled task: a pull
source -> SyncService.sync, a push source -> InboxDrainService.drain, plus the enrichment
worker — each a ScheduledJob with its own period, carrying its own transform pipeline.
"""

import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta

from psycopg_pool import ConnectionPool

from kb_core import extras
from kb_core import logs

# The push receiver's packages come with the server extra. With the receiver off this
# daemon runs its scheduler lanes without them; with it on, `main` refuses to start
# without them before anything is opened.
try:
    import uvicorn
    from fastapi import FastAPI
except ModuleNotFoundError as error:
    uvicorn = FastAPI = extras.stand_in("server", "the push receiver", error)

# The receiver switch has one parser, kept with the rest of today's environment parsing.
# Both names stay importable from this module: the service-script parity test reads them
# here, beside the daemon whose behaviour they decide.
from kb_core.config import ConfigError, LoadedConfig, load_config
from kb_core.config.legacy import RECEIVER_OFF_VALUES, receiver_enabled  # noqa: F401
from kb_core.config.legacy import embedding_enabled
from kb_core.engine import open_or_exit, start_schema
from kb_core.ingest.config import SourceConfig
from kb_core.ingest.drain import InboxDrainService
from kb_core.ingest.enrichment import Enricher, EnrichmentWorker, enricher_routes
from kb_core.ingest.inbox import Inbox
from kb_core.ingest.embedding import build_embedding_enricher
from kb_core.inference_routing import InferenceRouter
from kb_core.ingest.inference import LOCAL_INFERENCE_URL, HTTPInferenceClient
from kb_core.ingest.llm import LLMEnricher, clients_for_passes, load_passes, passes_for_phase
from kb_core.ingest.promotion import EntityPromotionWorker
from kb_core.ingest.receiver import build_receiver, require_secret
from kb_core.ingest.scheduler import IngestScheduler, JobStatus, ScheduledJob, run_lanes
from kb_core.knowledge_base import DEFAULT_MAX_ACTIVE_CLASSES, KnowledgeBase
from kb_core.policy import Policy
from kb_core.tenancy import daemon_policy
from kb_core.sync import SyncService

_log = logging.getLogger("kb_core.ingest.daemon")


def enrich_gate_providers(env, policy, *, llm_passes: bool = True) -> "tuple[str, ...]":
    """The remote providers an enrich-phase chain rides: a pause on ANY of them idles the
    lane (all-or-nothing per tick, as before — every node's chain touches every pass).
    Local is never gated (it has no quota). Falls back to claude-cli when no remote pass
    is configured, so an empty enrichment.toml keeps today's behaviour.

    The embedding step is part of every node's chain too, so a remote embed provider is
    one of them while embedding is on: an endpoint that is down then defers the backlog
    instead of being asked once per node. The local embedder adds nothing here.

    `llm_passes` is the config's `[enrichment] llm_passes`. False, no pass is loaded and
    the enrichment file is not read: the answer is the one for a file with no passes."""
    from kb_core.inference_routing import load_routing
    routes = load_routing(env)
    passes = load_passes(env, policy) if llm_passes else []
    providers = {routes[p.name].provider for p in passes_for_phase(passes, "enrich")}
    if embedding_enabled(env):
        providers.add(routes["embed"].provider)
    providers.discard("local")
    return tuple(sorted(providers)) or ("claude-cli",)


def build_jobs(kb: KnowledgeBase, pool: ConnectionPool, sources: "list[SourceConfig]", *,
               enrichers: "list[Enricher] | None" = None,
               kick_enrich: "Callable[[], None] | None" = None,
               log: "Callable[[str], None]" = _log.info,
               warn: "Callable[[str], None] | None" = None,
               gate_providers: "tuple[str, ...]" = ("claude-cli",),
               env: "Mapping[str, str] | None" = None,
               llm_passes: bool = True) -> "list[ScheduledJob]":
    """The scheduler's jobs: one per enabled source, then enrichment, then promotion.

    `env` is the environment the enrichment and promotion settings are read from, and the
    one the promotion meaning gate is routed by (the process's own when omitted). The
    daemon passes its engine's view: where a kb.toml relocates the routing file, the gate
    must be routed by the same file as the enrichers it runs beside, never by whichever
    file the process environment or the working directory happens to name.

    `llm_passes` is the config's `[enrichment] llm_passes`. False, the meaning gate (a
    completion call) is not built and its prompt is not read, whatever
    `KB_INSTANCE_MEANING_GATE` says; promotion runs as it does with the gate off.

    `log` takes the status lines and `warn` the failures (a record a source returned as an
    error, an auto-retry sweep that failed), so a host that filters its logs at WARNING
    sees them. `warn` defaults to the engine's own WARNING logger when `log` is the
    default, and to `log` when the caller chose its own `log`: its lines stay together."""
    env = os.environ if env is None else env
    if warn is None:
        warn = _log.warning if log == _log.info else log
    sync_svc = SyncService(kb, pool)
    drain_svc = InboxDrainService(kb, pool)
    jobs: list[ScheduledJob] = []
    # "local" joins the gate: it has no quota, but an UNREACHABLE KB_Inference raises
    # ProviderUnavailable(provider="local") and pauses it briefly. Without gating on that
    # pause the lane would re-claim a batch into the dead server on every tick.
    gate_providers = tuple(dict.fromkeys((*gate_providers, "local")))

    # Ingestion -> enrichment is event-driven: a sync of an enrichable source that left
    # nodes 'pending' pokes the enrich lane (kick_enrich), so new notes are claimed at
    # once instead of sitting out KB_ENRICH_PERIOD with nothing processing.
    def _kick_if_pending(cfg: SourceConfig) -> None:
        if kick_enrich is not None and cfg.is_enrichable and kb.has_pending_enrichment():
            kick_enrich()

    for cfg in sources:
        if not cfg.enabled:
            continue
        if cfg.mode == "pull":
            def run_pull(c=cfg):
                res = sync_svc.sync(c.adapter, prune=c.prune, pipeline=c.pipeline)
                # seen = records that reached the store (the whole corpus, every tick);
                # changed = node rows actually written. An idle tick is changed=0.
                log(f"[ingestd] pull {res.source}: seen={res.upserted} "
                    f"changed={res.changed} deleted={res.deleted} errors={len(res.errors)}"
                    + (f" | PRUNE SKIPPED: {res.prune_skipped}"
                       if res.prune_skipped else ""))
                for err in res.errors:
                    warn(f"[ingestd]   {res.source} ERROR: {err}")
                _kick_if_pending(c)
                return res
            jobs.append(ScheduledJob(cfg.source, cfg.period, run_pull))
        else:
            def run_drain(c=cfg):
                res = drain_svc.drain(c.source, c.decoder, pipeline=c.pipeline)
                log(f"[ingestd] drain {res.source}: seen={res.upserted} "
                    f"changed={res.changed} deleted={res.deleted} errors={len(res.errors)}")
                _kick_if_pending(c)
                return res
            jobs.append(ScheduledJob(cfg.source, cfg.period, run_drain))
    enrich_period = timedelta(seconds=int(env.get("KB_ENRICH_PERIOD", "120")))
    enrich_batch = int(env.get("KB_ENRICH_BATCH", "10"))
    # Opt-in across-node parallelism. Default 1 = the serial loop this has always run.
    # Worth raising only when the heavy passes route to a provider that can serve calls
    # concurrently (claude-cli spawns one subprocess per call); a pass routed `local` hits
    # the single-flight inference server and re-serialises the batch there regardless.
    enrich_concurrency = max(1, int(env.get("KB_ENRICH_CONCURRENCY", "1")))
    def run_enrich():
        # Transient failures (an inference timeout) come back on their own, bounded and
        # spaced — see kb_core.enrich_retry. Before the outage gate on purpose: re-queued
        # nodes just wait at 'pending' with the rest of the backlog while a provider is
        # paused. Never lets a failed sweep cost the tick its claim. The sweep counts a
        # note's tries over the routes of the enrichers below, as their worker does, read
        # only when some note may be due to run again.
        try:
            requeued = kb.requeue_transient_failures(
                routes=lambda: enricher_routes(enrichers or []))
            if requeued:
                log(f"[ingestd] enrichment: auto-retrying {requeued} transient failure(s)")
        except Exception as exc:
            warn(f"[ingestd] enrichment: auto-retry sweep failed: {type(exc).__name__}: {exc}")
        # Outage gate: while a provider the enrichment chains ride is paused
        # (ProviderUnavailable → defer_enrichment → provider_pause), claiming a batch
        # would only burn it through a dead provider. All-or-nothing per tick is
        # deliberate — every node's chain touches every routed provider. The owner's
        # chains ride claude-cli, a tenant's ride `agent` (enrich_gate_providers).
        for prov in gate_providers:
            paused = kb.provider_paused(prov)
            if paused is not None:
                log(f"[ingestd] enrichment paused: {prov} until {paused:%Y-%m-%d %H:%M%z}")
                return 0
        n = EnrichmentWorker(kb, enrichers or [], concurrency=enrich_concurrency,
                             gate_providers=gate_providers).run(limit=enrich_batch)
        log(f"[ingestd] enrichment: processed {n}")
        return n
    # Own lane + `more`: with a backlog, batches run back-to-back the moment the previous
    # one finishes (KB_ENRICH_PERIOD is only the idle poll), and a promotion sweep on the
    # slow lane can never hold up the next claim. `more` asks the table, not the claim
    # size: a full claim was the old proxy, and it stranded notes that arrived during a
    # partial batch's minutes-long run for the whole period — the remaining window of
    # "plenty pending, 0 processing". The pause check in `more` matters as much as the
    # one in run_enrich: deferred nodes sit at 'pending', so has_pending_enrichment
    # alone would re-tick the lane back-to-back for the whole outage.
    jobs.append(ScheduledJob(
        "enrichment", enrich_period, run_enrich, lane="enrich",
        more=lambda n: all(kb.provider_paused(p) is None for p in gate_providers)
                       and kb.has_pending_enrichment()))

    # Entity promotion: a cross-memory sweep that materializes recurring candidates into
    # sub-entities (threshold-create, then link new mentions). Cheaper than enrichment, so
    # it runs on a longer period by default.
    promote_threshold = int(env.get("KB_PROMOTE_THRESHOLD", "2"))
    class_floor = int(env.get("KB_CLASS_THRESHOLD", "3"))     # min votes to be considered
    max_classes = int(env.get("KB_MAX_ACTIVE_CLASSES", str(DEFAULT_MAX_ACTIVE_CLASSES)))
    dominance_hi = float(env.get("KB_CLASS_DOMINANCE_HI", "0.6"))
    dominance_lo = float(env.get("KB_CLASS_DOMINANCE_LO", "0.4"))
    dominance_span = int(env.get("KB_CLASS_DOMINANCE_SPAN", "40"))
    dominance_margin = float(env.get("KB_CLASS_DOMINANCE_MARGIN", "0.1"))
    promote_period = timedelta(seconds=int(env.get("KB_PROMOTE_PERIOD", "300")))
    gate_on = llm_passes and (env.get("KB_INSTANCE_MEANING_GATE", "on").strip().lower() != "off")
    promo_client = InferenceRouter(env, pool=pool).client_for("meaning_gate") if gate_on else None
    if promo_client is not None:
        # Resolved ONCE here, at daemon start: EntityPromotionWorker re-resolves this
        # same prompt every tick inside run_promotion, but a tick's PolicyError is
        # swallowed by the scheduler (one bad job must never kill the loop) — so a
        # broken overlay would otherwise fail silently, tick after tick, instead of
        # failing loud at startup.
        from kb_core.meaning_judge import SYSTEM_FILE as MEANING_SYSTEM_FILE
        kb.prompt(MEANING_SYSTEM_FILE)
    def run_promotion():
        n = EntityPromotionWorker(
            kb, threshold=promote_threshold, inference_client=promo_client,
            class_floor=class_floor, max_classes=max_classes, dominance_hi=dominance_hi,
            dominance_lo=dominance_lo, dominance_span=dominance_span,
            dominance_margin=dominance_margin).run()
        log(f"[ingestd] promotion: settled {n}")
        return n
    jobs.append(ScheduledJob("promotion", promote_period, run_promotion, lane="slow"))
    return jobs


def build_app(inbox: Inbox, *, secret: str) -> FastAPI:
    """The push receiver. It serves nothing unauthenticated but /healthz: the ingestion
    log it used to expose at an open GET /log is read through the dashboard API
    (/api/ingest/log), behind the dashboard's auth."""
    return build_receiver(inbox, secret=secret)


def _heartbeat(lane: str, now: datetime, ran: "list[str]",
               statuses: "list[JobStatus]") -> None:
    """Log one tick line: which lane ticked, which of its jobs ran, and when each of
    that lane's jobs is next due. Lanes tick on their own threads, so the label is what
    keeps interleaved lines readable."""
    scan = ", ".join(f"{s.name}: due in {max(0, round(s.due_in_seconds))}s "
                     f"(every {round(s.period_seconds)}s)" for s in statuses)
    ran_note = f"RAN {', '.join(ran)} | " if ran else ""
    _log.info(f"[ingestd] tick[{lane}] {now:%H:%M:%S}Z | {ran_note}{scan}")


def _build_enrichers(env: dict, *, phase: str = "enrich",
                     policy: "Policy | None" = None,
                     pool: "ConnectionPool | None" = None,
                     kb: "KnowledgeBase | None" = None,
                     llm_passes: bool = True) -> "list[Enricher]":
    """The enrichment pipeline for one phase: LLM passes (if configured) then the embedding
    enricher (unless KB_EMBED_ENABLED is off). Returns [] only when there are no LLM passes
    AND embedding is disabled. `llm_passes` is the config's `[enrichment] llm_passes`:
    False, no pass is loaded and the enrichment file is not read, so the pipeline is the
    embedding enricher alone.

    Only passes tagged for `phase` ('enrich' = first-time, 'recrawl' = re-analysis) run.
    Every pass resolves through inference.toml (kb_core.inference_routing), and so does
    embedding: `[task.embed]` names the embedder (the local KB_Inference /embed as
    shipped). `pool` reaches the router for `agent`-routed passes (tenant daemons), which
    enqueue llm_jobs rows. `kb` is the database the vectors are stored in, which the
    embedder is checked against (see build_embedding_enricher); the daemon passes it, and
    its `preferences` are the ones the passes' prompts are rendered with.
    """
    enrichers: "list[Enricher]" = []
    # The passes are built with the preferences of the KnowledgeBase they write to, so
    # this process sends one version of each prompt.
    preferences = kb.preferences if kb is not None else None
    passes = passes_for_phase(load_passes(env, policy, preferences), phase) if llm_passes else []
    if passes:
        router = InferenceRouter(env, pool=pool)
        clients_by_pass = clients_for_passes(router, passes)
        _log.info(f"[ingestd] inference routing ({phase}): {router.describe()}")
        # Preflight each distinct local client once (remote tiers have no /health).
        url = env.get("KB_INFERENCE_URL", LOCAL_INFERENCE_URL)
        seen: "set[int]" = set()
        for c in clients_by_pass.values():
            if isinstance(c, HTTPInferenceClient) and id(c) not in seen:
                seen.add(id(c))
                _preflight_inference(c, url)
        max_classes = int(env["KB_MAX_ACTIVE_CLASSES"]) if "KB_MAX_ACTIVE_CLASSES" in env else None
        enrichers.append(LLMEnricher(None, passes, max_classes=max_classes,
                                     clients_by_pass=clients_by_pass))
    embedder = build_embedding_enricher(env, kb)
    if embedder is not None:
        _log.info(f"[ingestd] embedding enrichment ({phase}): enabled")
        enrichers.append(embedder)
    return enrichers


def _preflight_inference(client: HTTPInferenceClient, url: str) -> None:
    """Probe KB_Inference at boot so a down/misconfigured engine is visible immediately.

    Warns but does not crash — the rest of the daemon (pull/push ingestion) runs regardless;
    only enrichment depends on the LLM.
    """
    try:
        h = client.health()
    except Exception as exc:
        _log.warning(f"[ingestd] WARNING: KB_Inference unreachable at {url}: {exc} — "
                     "enrichment will fail until it is up")
        return
    if h.get("ollama") == "up" and h.get("model_available"):
        _log.info(f"[ingestd] KB_Inference OK: model {h.get('model')} available")
    else:
        _log.warning(f"[ingestd] WARNING: KB_Inference not ready ({h}) — "
                     "enrichment will fail until the model is available")


def _last_run(pool: ConnectionPool):
    def lookup(name: str) -> "datetime | None":
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT last_synced_at FROM sync_state WHERE source = %s", (name,)
            ).fetchone()
        return row["last_synced_at"] if row else None
    return lookup


def _receiver_off_reason(loaded: LoadedConfig) -> str:
    """What switched the push receiver off, from where the loader says the setting came.

    An install with no kb.toml reaches this only through the variable, so its line is
    the one it always printed. A kb.toml boot may have it off by the file or, with the
    receiver left out, by the model's default, and must not blame a variable nobody set."""
    origin = loaded.provenance.get("ingest.receiver.enabled", "default")
    if origin.startswith("env:"):
        return f"{origin.removeprefix('env:')}=0"
    if origin.startswith("file:"):
        return f"[ingest.receiver] enabled = false in {origin.removeprefix('file:')}"
    return "off by default in a kb.toml; set [ingest.receiver] enabled = true"


def receiver_switch(loaded: LoadedConfig) -> tuple[str, str]:
    """For a push receiver that is on: what switched it on and what switches it off, from
    where the loader says the setting came.

    An install with no kb.toml has the receiver on unless KB_INGEST_RECEIVER says
    otherwise, so there the answer is the variable and never a kb.toml setting nobody
    wrote. A variable that is set decides in a kb.toml boot too, because it outranks the
    file."""
    origin = loaded.provenance.get("ingest.receiver.enabled", "default")
    if origin.startswith("env:"):
        name = origin.removeprefix("env:")
        return f"switched on by {name}", f"{name}=0"
    if origin == "default" and loaded.legacy:
        return "on by default without a kb.toml", "KB_INGEST_RECEIVER=0"
    return "[ingest.receiver] enabled = true", "[ingest.receiver] enabled = false in the config"


def _receiver_needing_packages(loaded: LoadedConfig) -> str:
    """What the missing-extra line names as needing the server packages: the receiver,
    with what switched it on. Where that is not a line of the operator's own config, the
    switch that turns it off is named too."""
    on, off = receiver_switch(loaded)
    if on.startswith("["):
        return f"the push receiver ({on})"
    return f"the push receiver ({on}; {off} switches it off)"


def main() -> None:
    logs.configure_entry_point()
    env = os.environ
    # The pool is the real ceiling on enrichment concurrency, not KB_ENRICH_CONCURRENCY:
    # open_pool defaults to max_size=4 and `pool.connection()` BLOCKS ~30s before raising
    # PoolTimeout, so N enrichment threads against a 4-connection pool would stall rather
    # than fail loudly. Size it to the workers plus headroom for everything else that
    # shares this pool concurrently: the enrich-lane runner (claims), the slow-lane
    # runner (promotion sweeps), the fast-lane runner (pulls/drains), and the push
    # receiver. Default 1 keeps the historical minimum of 4 plus the extra lane.
    _conc = max(1, int(env.get("KB_ENRICH_CONCURRENCY", "1")))
    # kb.toml when KB_CONFIG names one; otherwise today's variables and sources.toml,
    # translated value for value. Resolved first because the receiver's secret check below
    # must still run before anything is opened. A value that does not parse (the tick, a
    # port, the sources file) stops the daemon here, naming the setting.
    loaded = load_config(env=env)
    ingest = loaded.config.ingest
    if ingest.receiver.enabled:
        # A receiver that is switched on is never left out quietly: without its packages
        # the daemon stops here, before the secret is read or a database is opened.
        extras.require_or_exit("server", _receiver_needing_packages(loaded),
                               "fastapi", "starlette", "uvicorn")
    # Refuse a missing, short or placeholder HMAC key before anything starts, not after
    # the scheduler lanes are already running.
    secret = (require_secret(ingest.receiver.secret.resolve(env))
              if ingest.receiver.enabled else None)
    policy = daemon_policy(env)          # tenant mode: the registry's, never ./policy.toml
    engine = open_or_exit("ingestd", loaded, policy=policy, max_size=max(4, _conc + 5),
                          env=env)
    # The sources are built before anything is migrated: a connector that does not import
    # (ego-os-connectors not installed) or options it refuses are one line naming the
    # setting, with the database left as it was, not a traceback after the migration.
    try:
        sources = engine.sources()
    except ConfigError as exc:
        engine.close()
        print(f"[ingestd] config: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    start_schema(engine, "ingestd")
    kb, pool = engine.kb, engine.pool
    # Recover claims stranded by a mid-batch shutdown. Safe exactly here: this daemon is
    # the only claimer and its scheduler hasn't started, so no batch can be in flight.
    stuck = kb.requeue_stuck_processing()
    if stuck:
        _log.info(f"[ingestd] requeued {stuck} node(s) stranded at 'processing'")
    # Late-bound: `lanes` fills in right after run_lanes below. A pull finishing in the
    # gap misses one kick, which the enrichment job's boot seed (due immediately) covers.
    lanes: "dict[str, IngestScheduler]" = {}
    def kick_enrich() -> None:
        sched = lanes.get("enrich")
        if sched is not None:
            sched.poke("enrichment")
    # engine.env, not env: where a kb.toml relocates the routing or enrichment file, or
    # switches embedding off, the enrichers, the outage gate and the promotion meaning
    # gate (built inside build_jobs) must all read the same answer. `[enrichment]
    # llm_passes = false` reaches the same three, and is named only when it is off, so a
    # config that leaves the passes on builds them with the calls it always made.
    switch = {} if loaded.config.enrichment.llm_passes else {"llm_passes": False}
    jobs = build_jobs(kb, pool, sources,
                      enrichers=_build_enrichers(engine.env, phase="enrich", policy=kb.policy,
                                                 pool=pool, kb=kb, **switch),
                      kick_enrich=kick_enrich,
                      gate_providers=enrich_gate_providers(engine.env, kb.policy, **switch),
                      env=engine.env, **switch)
    tick_seconds = ingest.tick
    # Three lanes, three threads: ingestion (pull/drain) ticks on the fast lane while an
    # enrichment batch occupies the enrich lane and a promotion sweep occupies the slow
    # lane, each for minutes — none can delay another's next run. See run_lanes.
    lanes.update(run_lanes(
        jobs, heartbeat=tick_seconds, last_run=_last_run(pool), on_tick=_heartbeat,
        on_error=lambda n, e: _log.warning(f"[ingestd] job {n} failed: {e}")))
    _log.info(f"[ingestd] scheduler up — {len(jobs)} jobs across lanes "
              f"{sorted(lanes)}, heartbeat every {tick_seconds:g}s")
    if not ingest.receiver.enabled:
        _log.info(f"[ingestd] push receiver disabled ({_receiver_off_reason(loaded)}); "
                  "scheduler lanes only")
        threading.Event().wait()         # lanes run on their own threads; park the main thread
        return
    app = build_app(Inbox(pool), secret=secret)
    uvicorn.run(app, host=ingest.receiver.host, port=ingest.receiver.port,
                proxy_headers=False)     # never take the client address from X-Forwarded-For


if __name__ == "__main__":
    main()
