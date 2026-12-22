"""`kb-mcp-entity-resolved`: periodically re-embeds entities and surfaces near-duplicate merge
suggestions. Mirrors the reanalysis daemon: own process, own schedule, shares KnowledgeBase.

With embedding off (`[embedding] enabled = false`, `KB_EMBED_ENABLED=0`) the install has no
embedder: none is built, no entity is embedded, and each pass still describes, scans and
judges."""
import logging
import os
import time

from kb_core import logs
from kb_core.config.legacy import embedding_enabled
from kb_core.engine import open_or_exit, require_llm_passes, start_schema
from kb_core.entity_resolve import run_once
from kb_core.inference_routing import InferenceRouter
from kb_core.ingest.inference import ProviderUnavailable
from kb_core.tenancy import daemon_policy

_log = logging.getLogger("kb_core.entity_resolve_daemon")


def main() -> None:
    logs.configure_entry_point()
    env = os.environ
    policy = daemon_policy(env)          # tenant mode: the registry's, never ./policy.toml
    engine = open_or_exit("entity-resolved", policy=policy, env=env)
    require_llm_passes(engine, "entity-resolved")   # before anything is migrated or written
    start_schema(engine, "entity-resolved")
    kb, pool = engine.kb, engine.pool
    # From here on, the environment as the engine's config sees it: the same mapping
    # unless a kb.toml relocates a default file or switches embedding off.
    env = engine.env
    router = InferenceRouter(env, pool=pool)
    _log.info(f"[entity-resolved] inference routing: {router.describe()}")

    max_d = float(env.get("KB_ENTITY_MERGE_DISTANCE", "0.20"))
    top_k = int(env.get("KB_ENTITY_MERGE_TOPK", "5"))
    batch = int(env.get("KB_ENTITY_EMBED_BATCH", "32"))
    describe_batch = int(env.get("KB_ENTITY_DESCRIBE_BATCH", "16"))
    period = float(env.get("KB_ENTITY_RESOLVE_INTERVAL", "600"))
    # Provider pauses are gated per role inside run_once (describe and judge each skip
    # only while their own provider is paused). The scan always runs. The re-embed is
    # skipped while a remote embed provider is paused, or when the embedder is not the
    # one this database records; with the local embedder it runs on every pass.
    describe_client = router.client_for("describe_entity")
    judge_client = router.client_for("merge_judge")
    # The embed switch, read as every other reader reads it, from the engine's view of
    # the environment. Off, this install has no embedder: none is built (so the key
    # variable of a remote one is never read) and the re-embed step is left out.
    embed_client = engine.embedder() if embedding_enabled(env) else None
    if embed_client is None:
        _log.info("[entity-resolved] embedding is off: entities are described and judged, "
                  "not embedded")
    _log.info(f"[entity-resolved] up — max_distance={max_d} top_k={top_k} "
              f"batch={batch} describe_batch={describe_batch} period={period:g}s")
    try:
        while True:
            try:
                r = run_once(kb, describe_client=describe_client,
                             judge_client=judge_client,
                             embed_client=embed_client,
                             max_distance=max_d, top_k=top_k, batch=batch,
                             describe_batch=describe_batch)
                _log.info(f"[entity-resolved] described={r['described']} "
                          f"reembedded={r['reembedded']} candidates={r['candidates']} "
                          f"staged={r['staged']} blocked={r['blocked']}"
                          + ("" if not r.get("paused") else " | paused: " + " ".join(
                              f"{role}={prov}" for role, prov in r["paused"].items())))
            except ProviderUnavailable as exc:
                # run_once handles describe/judge outages per role; this only catches one
                # from elsewhere in the pass. Not a failure: skip it, the next period retries.
                _log.warning(f"[entity-resolved] {exc.provider} unavailable until {exc.until}: "
                             "skipping this pass")
            except Exception as exc:                       # never let one bad pass kill the loop
                _log.warning(f"[entity-resolved] pass failed: {exc}")
            time.sleep(period)
    except KeyboardInterrupt:
        _log.info("[entity-resolved] shutting down")


if __name__ == "__main__":
    main()
