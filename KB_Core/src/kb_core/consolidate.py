"""One concept-consolidation pass: build the memory<->entity mention graph plus
embedding-kNN edges, detect Leiden communities, label each, and replace the derived
concept layer. Pure orchestration over KnowledgeBase — no I/O of its own (mirrors
entity_resolve.py).

Concepts are derived and disposable: every pass recomputes the set, carries ids for
communities that overlap a previous concept (>= match_overlap Jaccard on memory members),
and retires the rest. The graph decides membership; the LLM only names/describes or
discards. Labelling is fail-open for a bad reply (a carried label, or a placeholder from the
strongest entity names), so a garbled answer degrades naming, never structure. A provider
OUTAGE (ProviderUnavailable) is not fail-open: it aborts the pass before any concept is
written, pauses the provider and propagates (see run_once)."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager

from kb_core.concept_judge import (CONCEPT_SCHEMA, SYSTEM_FILE as CONCEPT_SYSTEM_FILE,
                                   build_concept_prompt, fallback_label,
                                   is_fallback_name, parse_concept)
from kb_core.concepts import (ENTITY, HYSTERESIS as CONCEPT_HYSTERESIS, MEMORY,
                              attach_entities, build_graph, enforce_constraints,
                              find_communities, hub_capped_entities, match_concepts,
                              resolve_separations)
from kb_core.ingest.inference import InferenceError, ProviderUnavailable
from kb_core.lobes import (HYSTERESIS, LOBE_SCHEMA, LOBE_SYSTEM_FILE, MIN_COHESION,
                             RECLUSTER_DRIFT, REVIVE_DAYS,
                             build_lobe_prompt, detect_lobes, fallback_lobe_name,
                             lobe_affinity, lobe_links, parse_lobe, ring_order)
from kb_core.reply import MalformedReply, watch

# Palette slots a lobe colour can take (KB_Frontend draws them); fixed at creation.
LOBE_PALETTE_SIZE = 12

# Concept stability defaults (see run_once):
#   RELABEL_OVERLAP  a carried cluster whose memories overlap the set its label was judged
#                    on by at least this Jaccard keeps the stored label, no labeller call;
#   CONCEPT_REVIVE_DAYS / CONCEPT_HOLD_DAYS  how long a retired concept can come back as
#                    itself / a cluster judged incoherent stays discarded without a new
#                    judgment (0 = off);
#   CONCEPT_STRIKES  consecutive incoherent verdicts that retire a coherent concept
#                    (1 = the first one does, the historical rule).
RELABEL_OVERLAP = 0.8
CONCEPT_REVIVE_DAYS = 30
CONCEPT_HOLD_DAYS = 30
CONCEPT_STRIKES = 2


class _NoEmbedder:
    """What stands where the embedder would be in an install that has none (embedding
    off). Not None: `run_once` reads a missing `embedding_client` as "embed with the
    labelling client", which is the fallback for a client that does both. This says
    "embed nothing"."""

    def __repr__(self) -> str:
        return "NO_EMBEDDER"


NO_EMBEDDER = _NoEmbedder()


def build_consolidation_clients(env, *, pool=None, kb=None,
                                writes: bool = True) -> tuple[object, object]:
    """Concept-label completion + the install's embedder, resolved through inference.toml
    ([task.concept_label] / [task.embed]). The name survives as the seam the
    consolidate daemon/CLI tests monkeypatch; the KB_CONCEPT_LABEL_* env vars it
    used to read are retired (the router warns when they are still set). `pool` is
    needed only when concept_label routes to `agent` (tenant daemons).

    `kb` is the database the concept vectors are stored in. The embedder is built by the
    one factory and checked against the embedder that database records; the daemon and
    the CLI pass it. Both clients come from one router, so the routing file is read, and
    its warnings printed, once.

    `writes` is False for a pass that stores nothing (the CLI's preview). A preview still
    embeds its labels, to show the lobes it would form, but those vectors are thrown away,
    so its embedder only compares itself with the database's record and never writes or
    adopts it. A pass that persists keeps the default.

    With embedding off in `env` (`KB_EMBED_ENABLED`, which is how `[embedding] enabled`
    reaches this code through the engine's view of the environment) the install has no
    embedder: none is built, so the key variable of a remote one is never read, and the
    second item is `NO_EMBEDDER`. A pass given that embeds no label and counts no failure
    for it."""
    from kb_core.config.legacy import embedding_enabled
    from kb_core.embedder import build_embedder
    from kb_core.inference_routing import InferenceRouter

    router = InferenceRouter(env, pool=pool)
    label_client = router.client_for("concept_label")
    if not embedding_enabled(os.environ if env is None else env):
        return label_client, NO_EMBEDDER
    return label_client, build_embedder(env, kb, writes=writes, router=router)


def env_flag(raw: "str | None", default: bool) -> bool:
    """An on/off env var (KB_CONSOLIDATE_LOBES, ..._LOBE_WARM_START): unset or blank
    keeps the default; 0/false/no/off turn it off, anything else turns it on."""
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def should_consolidate(signal: dict, *, quiet_s: float,
                       backstop_s: float) -> "tuple[bool, str]":
    """Decide whether a consolidation pass should fire, from one
    KnowledgeBase.consolidation_signal() probe. Two paths:

      churn    — inputs changed since the last completed run, writes have been
                 quiet for quiet_s, and the enrichment backlog has drained. Also
                 serves a virgin DB (no completed run yet), so a fresh deployment
                 still gates on quiet+drain instead of firing on start.
      backstop — a completed run exists and is older than backstop_s: fire
                 unconditionally (max-staleness guarantee; covers a permanently
                 stuck 'processing' backlog). Deliberately NOT taken when no run
                 has ever completed — that would reintroduce the
                 fire-on-start-mid-drain bug this trigger exists to kill.

    All timestamps are DB-clock (`db_now` from the same probe); the host clock is
    never consulted. Returns (fire, reason); reason feeds the daemon's
    transition-only logging."""
    now, last_change = signal["db_now"], signal["last_change"]
    last_run = signal["last_run_finished"]
    if last_run is not None and (now - last_run).total_seconds() >= backstop_s:
        return True, "backstop"
    if last_change is None:
        return False, "no-content"
    if last_run is not None and last_change <= last_run:
        return False, "no-change"
    if (now - last_change).total_seconds() < quiet_s:
        return False, "not-quiet"
    if signal["backlog"]:
        return False, "backlog"
    return True, "churn"


def run_once(kb, client, *, embedding_client=None,
             knn_k: int = 8, knn_min_sim: float = 0.55,
             resolution: float = 1.0, min_memories: int = 3, split_cohesion: float = 0.5,
             match_overlap: float = 0.5, entity_share: float = 0.25,
             hub_share: "float | None" = 0.10,
             min_coherence_lift: "float | None" = None,
             entity_alpha: float = 1.0,
             lobes: bool = True, lobe_resolution: float = 3.0,
             lobe_label_share: float = 0.40, lobe_label_k: int = 3,
             lobe_min_cohesion: float = MIN_COHESION,
             lobe_match_overlap: float = 0.3, lobe_warm_start: bool = True,
             lobe_hysteresis: float = HYSTERESIS,
             lobe_recluster_drift: float = RECLUSTER_DRIFT,
             lobe_revive_days: int = REVIVE_DAYS, lobe_recluster: bool = False,
             concept_warm_start: bool = True,
             concept_hysteresis: float = CONCEPT_HYSTERESIS,
             concept_revive_days: float = CONCEPT_REVIVE_DAYS,
             concept_label_reuse: bool = True,
             concept_relabel_overlap: float = RELABEL_OVERLAP,
             concept_hold_days: float = CONCEPT_HOLD_DAYS,
             concept_strikes: int = CONCEPT_STRIKES,
             relabel: bool = False,
             trigger_reason: str = "churn",
             apply: bool = True) -> dict:
    """One consolidation pass. `apply=False` previews and writes nothing at all — no
    audit row, no lock. An applying pass opens its audit row FIRST (so the pass is
    observable while it runs) under an advisory lock (so a daemon pass and a
    `kb-consolidate --apply` pass cannot interleave).

    The concept labeler's system prompt is resolved ONCE here, before any DB write —
    a broken overlay (missing file, bad/cyclic include) is a configuration error and
    must fail loud before an audit row or advisory lock is ever created, never mid-pass
    per community (any PolicyError aborts before partial work, it is never
    swallowed by the per-community fail-open path).

    A ProviderUnavailable from the labeler is NOT fail-open: it aborts the pass before
    any concept is written (labelling precedes apply_concept_run; an applying run's row
    is marked 'failed'), pauses the provider (provider_pause, shared with every daemon
    on this database) and re-raises for the caller to wait the pause out. A dead
    provider would otherwise cost one full timeout per community and persist fallback
    names for the whole layer.

    With `lobes` on, the kept top-level concepts are then clustered into lobes
    (kb_core.lobes) and written in the same transaction; a concept no lobe keeps
    (see `lobe_min_cohesion`) is written with no lobe. The lobe step is fail-open:
    any error in it is recorded as `lobe_error` and the concepts commit as they would
    have without lobes, except a labeller ProviderUnavailable, which aborts the pass
    exactly as it does for concept labels. With `lobes` off the pass is unchanged
    apart from the lobe keys in `params`.

    Lobe stability (see `_plan_lobes`): Leiden re-runs only once the concept drift
    accumulated since the last re-cluster reaches `lobe_recluster_drift` (or when
    `lobe_recluster` forces it); below that, new concepts are placed into the existing
    lobes. A re-cluster replaces the kept lobes only when it is better by more than
    `lobe_hysteresis`. A lobe retired within `lobe_revive_days` that re-forms comes
    back as itself. `lobe_hysteresis=0, lobe_recluster_drift=0` is the
    pre-stabiliser behaviour (re-cluster every pass, tiny tolerance).

    Concept stability. Five mechanisms keep a cluster that persists the same concept
    (same id, label and history), each switchable off; all off is the historical pass:
      warm start   (`concept_warm_start`, `concept_hysteresis`) Leiden starts from the
                   partition the last applying pass stored, at level 0 and inside each
                   level-0 cell, and the re-optimised partition replaces the kept one only
                   when its quality is better by more than the hysteresis share
                   (concepts.find_communities). Cold, a one-memory edit reshuffles a large
                   share of the communities.
      revival      (`concept_revive_days`) a community no active or dismissed concept
                   matches is matched against concepts retired within that many days and
                   comes back as that concept: id, first_seen_at, label, label lock and
                   embedding. 0 never revives.
      label reuse  (`concept_label_reuse`, `concept_relabel_overlap`) a matched or revived
                   community whose memories overlap the set its label was judged on by at
                   least the relabel overlap keeps the stored label and coherent verdict
                   and costs no labeller call; it is judged again once it moves past that,
                   when its name is a placeholder, or with `relabel` (forces every
                   unlocked community to be judged, held ones included).
      held verdict (`concept_hold_days`) a community judged incoherent is stored as a held
                   cluster (a retired row with incoherent_strikes > 0); while the same
                   cluster re-forms within that many days it is discarded without a new
                   judgment. 0 remembers nothing.
      two strikes  (`concept_strikes`) a coherent concept judged incoherent is kept with
                   its stored label until that many consecutive verdicts say so; 1 retires
                   it on the first, as before.
    Stats per pass: concepts_revived, labels_reused, label_calls, held_incoherent,
    concept_strikes, struck_out, left_unlabeled (clusters left out of the pass for want
    of a usable label and of any entity to name them after), partition_warm,
    partition_kept, partition_quality, subpartitions_kept / _replaced / _cold,
    holds_written."""
    params = {"knn_k": knn_k, "knn_min_sim": knn_min_sim, "resolution": resolution,
              "min_memories": min_memories, "split_cohesion": split_cohesion,
              "match_overlap": match_overlap, "entity_share": entity_share,
              "hub_share": hub_share, "min_coherence_lift": min_coherence_lift,
              "entity_alpha": entity_alpha,
              "lobes": lobes, "lobe_resolution": lobe_resolution,
              "lobe_label_share": lobe_label_share, "lobe_label_k": lobe_label_k,
              "lobe_min_cohesion": lobe_min_cohesion,
              "lobe_match_overlap": lobe_match_overlap,
              "lobe_warm_start": lobe_warm_start,
              "lobe_hysteresis": lobe_hysteresis,
              "lobe_recluster_drift": lobe_recluster_drift,
              "lobe_revive_days": lobe_revive_days,
              "lobe_recluster": lobe_recluster,
              "concept_warm_start": concept_warm_start,
              "concept_hysteresis": concept_hysteresis,
              "concept_revive_days": concept_revive_days,
              "concept_label_reuse": concept_label_reuse,
              "concept_relabel_overlap": concept_relabel_overlap,
              "concept_hold_days": concept_hold_days,
              "concept_strikes": concept_strikes, "relabel": relabel}
    system = kb.prompt(CONCEPT_SYSTEM_FILE)
    # Resolved here for the same reason as `system`: a broken overlay fails loud before
    # any DB write, never mid-pass inside the fail-open lobe step.
    lobe_system = kb.prompt(LOBE_SYSTEM_FILE) if lobes else None
    if not apply:
        with _pause_on_outage(kb):
            return _pass(kb, client, embedding_client, params, None, system=system,
                         lobe_system=lobe_system)
    with kb.consolidation_lock():
        run_id = kb.begin_concept_run(params, trigger_reason=trigger_reason)
        # `_pass` fills this in as it goes (right after it builds its own `stats` dict,
        # which is otherwise out of scope here). On a crash we store whatever got that
        # far plus the exception text: a failed row that stores nothing is
        # undiagnosable -- there is no way to tell a graph-build crash from a labeling
        # crash from an apply crash after the fact, and (unlike a successful run) there
        # is no returned dict for a caller to read the reason from either.
        progress: dict = {}
        try:
            with _pause_on_outage(kb):
                return _pass(kb, client, embedding_client, params, run_id, progress,
                             system=system, lobe_system=lobe_system)
        except Exception as exc:
            # Never leave 'running' behind: a stuck row pins the dashboard on
            # "Consolidating…" and blocks the daemon's startup orphan sweep from
            # telling a dead pass from a live one.
            kb.finish_concept_run(run_id, status="failed",
                                  stats={**progress, "error": str(exc)})
            raise


@contextmanager
def _pause_on_outage(kb):
    """Record a labeler ProviderUnavailable as a provider pause, then let it propagate."""
    try:
        yield
    except ProviderUnavailable as exc:
        kb.pause_provider(exc.provider, until=exc.until,
                          reason=f"{type(exc).__name__}: {exc}")
        raise


def _pass(kb, client, embedding_client, params: dict, run_id: "int | None",
         progress: "dict | None" = None, *, system: "str | None" = None,
         lobe_system: "str | None" = None) -> dict:
    """The pass itself. `run_id is None` means preview: nothing is written and no phase
    is stamped. `progress`, when given, is updated with the run's `stats` as soon as
    they exist so a caller watching from outside (namely `run_once`'s except clause)
    can see how far a pass got even though it never returned. `system` is the concept
    labeler's system prompt, resolved once by `run_once` before any DB write — never
    re-resolved here, so a per-community `_label` call never touches `kb.prompt`."""
    def phase(name: str) -> None:
        if run_id is not None:
            kb.set_concept_run_phase(run_id, name)

    phase("graph")
    mention = kb.concept_mention_edges()
    # Which entities are clustering stopwords. With `min_coherence_lift` set we judge
    # them on measured coherence — whether an entity's memories are more alike than two
    # drawn at random — instead of on raw frequency, which was measured cutting the most
    # informative entity in the corpus while keeping the least (see hub_capped_entities).
    # The set is computed ONCE and handed to both build_graph (which excludes them) and
    # attach_entities (which re-admits them to rosters afterwards).
    hub_share = params["hub_share"]
    min_coherence_lift = params["min_coherence_lift"]
    if min_coherence_lift is not None:
        judged = kb.entity_coherence()
        hubs = hub_capped_entities(mention, hub_share, coherence=judged["coherence"],
                                   baseline=judged["baseline"],
                                   min_lift=min_coherence_lift)
    else:
        hubs = hub_capped_entities(mention, hub_share)
    hub_dropped = len(hubs)
    # memory_knn_edges is O(n^2) -- every eligible memory probes every other, and its
    # LATERAL scans a CTE, so no ANN index can serve it: well under a second at a few
    # hundred vectors, tens of seconds projected at a few thousand. Timed separately because it is a single step
    # inside a pass whose total duration the concept_runs row now covers.
    _knn_t0 = time.perf_counter()
    knn_edges = kb.memory_knn_edges(k=params["knn_k"], min_sim=params["knn_min_sim"])
    knn_ms = round((time.perf_counter() - _knn_t0) * 1000, 1)
    graph = build_graph(mention, knn_edges, hub_share=hub_share, hubs=hubs,
                        entity_alpha=params["entity_alpha"])
    # Warm start: the partition the last applying pass stored (see find_communities).
    # Off, the read is skipped and the partition is found from scratch, as it always was;
    # it is stored either way, so switching the warm start on later starts warm.
    found = find_communities(
        graph, resolution=params["resolution"], min_memories=params["min_memories"],
        split_cohesion=params["split_cohesion"],
        previous=kb.previous_partition() if params.get("concept_warm_start") else None,
        hysteresis=params.get("concept_hysteresis", CONCEPT_HYSTERESIS),
        canonical=bool(params.get("concept_warm_start")))
    comms = found["communities"]
    # Concept-pair separations compile to node-anchored cannot_link rows here, so the
    # note flow (labeler grounding, below) and the split machinery treat them alike.
    constraints = kb.concept_constraints()
    constraints += resolve_separations(kb.concept_separation_rules())
    if constraints:
        comms = enforce_constraints(graph, comms, constraints,
                                   resolution=params["resolution"],
                                   min_memories=params["min_memories"])
    # Entity membership is derived once structure is final: an entity joins every
    # community holding >= entity_share of its mention weight (a person spanning two
    # projects belongs to both concepts). cannot_link anchors are excluded so
    # multi-assignment can't reunite a pair a human split. Hub-capped entities are
    # handed back HERE: the cap keeps them from steering the partition, not from being
    # listed on the concepts their memories formed (they run the same share gate).
    comms = attach_entities(graph, comms, min_share=params["entity_share"],
                            exclude={str(c[k]) for c in constraints
                                     if c["kind"] == "cannot_link"
                                     for k in ("left_id", "right_id")},
                            capped_edges=[e for e in mention
                                          if str(e["entity_id"]) in hubs])
    previous = kb.matchable_concepts()
    matched = match_concepts(comms, previous, min_overlap=params["match_overlap"])
    prev_by_id = {p["id"]: p for p in previous}
    # Second pool: concepts retired recently. An ordinary retired concept comes back as
    # itself (revival, within concept_revive_days); a HELD cluster (judged incoherent,
    # incoherent_strikes > 0, within concept_hold_days) is recognised and discarded
    # again. Matched only by communities the first pool left unmatched, newest first
    # on equal overlap, so a cluster that re-forms many times returns to its latest row.
    revive_days = params.get("concept_revive_days", 0) or 0
    hold_days = params.get("concept_hold_days", 0) or 0
    pool2 = [p for p in kb.revivable_concepts(max(revive_days, hold_days))
             if (p["age_days"] <= revive_days if not p["incoherent_strikes"]
                 else p["age_days"] <= hold_days)]
    revived_match = match_concepts(
        [c for c in comms if c["key"] not in matched], pool2,
        min_overlap=params["match_overlap"]) if pool2 else {}
    matched.update(revived_match)
    prev_by_id.update({p["id"]: p for p in pool2})

    phase("labeling")
    reuse = bool(params.get("concept_label_reuse")) and not params.get("relabel")
    relabel_overlap = params.get("concept_relabel_overlap", RELABEL_OVERLAP)
    strike_limit = max(1, int(params.get("concept_strikes", 1) or 1))
    upserts: "list[dict]" = []
    holds: "list[dict]" = []
    fresh: "set[str]" = set()           # keys whose label was (re)written this pass
    discarded = 0
    dismissed_hits = 0
    counts = {"concepts_revived": 0, "labels_reused": 0, "label_calls": 0,
              "held_incoherent": 0, "concept_strikes": 0, "struck_out": 0,
              "left_unlabeled": 0}
    label_errors: "list[Exception]" = []
    for c in comms:
        prev_id = matched.get(c["key"])
        prev = prev_by_id.get(prev_id)
        if prev is not None and prev["status"] == "dismissed":
            dismissed_hits += 1
            continue
        held = prev is not None and prev["status"] == "retired" \
            and bool(prev["incoherent_strikes"])
        member_ids = {m[0] for m in c["members"]}
        mems = {str(nid) for nid, kind, _ in c["members"] if kind == MEMORY}
        # A RETIRED row's verdict is trusted only when this code recorded it (a label
        # basis exists): a row retired before then may have been retired because the
        # labeller turned against it, so reviving it gets one fresh judgment.
        close = (prev is not None
                 and (prev["status"] == "active" or prev.get("label_basis") is not None)
                 and _overlap(mems, prev) >= relabel_overlap)
        unchanged = reuse and close
        if held and close and not params.get("relabel"):
            # The same cluster the labeller already called incoherent: discard it again
            # without asking (sticky verdict). It is re-judged once it has moved.
            counts["held_incoherent"] += 1
            discarded += 1
            continue
        basis: "list[str] | None" = None    # None: keep the stored label basis
        strikes: "int | None" = 0 if prev is not None and prev["incoherent_strikes"] \
            and not held else None
        if prev is not None and prev.get("label_locked"):
            label = {"coherent": True, "name": prev["name"], "kind": prev["kind"],
                     "description": prev["description"] or ""}
        elif unchanged and not is_fallback_name(prev["name"]):
            # Membership essentially unchanged since the label was judged: keep the
            # stored label and verdict, no labeller call.
            label = {"coherent": True, "name": prev["name"], "kind": prev["kind"],
                     "description": prev["description"] or ""}
            counts["labels_reused"] += 1
            if prev.get("label_basis") is None:
                basis = sorted(str(m) for m in prev["memory_ids"])
        else:
            notes = [con["note"] for con in constraints
                     if con["note"] and (str(con["left_id"]) in member_ids or
                                         str(con["right_id"]) in member_ids)]
            mem_ids = [nid for nid, kind, _ in c["members"] if kind == MEMORY]
            ent_ids = [nid for nid, kind, _ in c["members"] if kind == ENTITY]
            view = kb.concept_member_view(mem_ids, ent_ids)
            before = len(label_errors)
            # A held cluster's stored name is never offered as a naming hint.
            label = _label(client, view, None if held else prev, notes=notes,
                           errors=label_errors, system=system,
                           brake=run_id is not None)
            if run_id is not None:
                # Only an applied pass leaves a record: a preview writes nothing.
                _record_bad_replies(kb, label_errors, before,
                                    subject=str(prev["id"]) if prev is not None else "")
            judged = client is not None and len(label_errors) == before
            if client is not None:
                counts["label_calls"] += 1
            if not judged:
                strikes = None              # a failed call is not a verdict
            if held and not judged:
                # A failed call is fail-open to a placeholder label, which must not turn
                # a cluster judged incoherent into a concept: it stays held.
                counts["held_incoherent"] += 1
                discarded += 1
                continue
            if label is None:
                # No usable label and no entity to name it after: a concept called
                # "unlabeled cluster" would tell a reader nothing, so the cluster is left
                # out of this pass and its members stay in no concept. It is not a
                # verdict (no hold, no strike): the next pass asks about it again. A
                # concept an earlier version stored under that placeholder is not kept
                # either, so the pass retires it.
                counts["left_unlabeled"] += 1
                discarded += 1
                continue
            fresh.add(c["key"])
            if judged:
                basis = sorted(mems)
                strikes = 0
            if not label["coherent"]:
                active = prev is not None and prev["status"] == "active"
                prior = int(prev["incoherent_strikes"] or 0) if prev is not None else 0
                if active and prior + 1 < strike_limit:
                    # Two-strike rule: one incoherent verdict does not retire a concept
                    # that was coherent; it is kept with its stored label and judged
                    # again (from the old basis) while its membership stays moved.
                    counts["concept_strikes"] += 1
                    fresh.discard(c["key"])
                    label = {"coherent": True, "name": prev["name"],
                             "kind": prev["kind"],
                             "description": prev["description"] or ""}
                    basis, strikes = None, prior + 1
                else:
                    discarded += 1
                    if active and strike_limit > 1:
                        counts["struck_out"] += 1
                    if hold_days > 0:
                        holds.append({"key": c["key"],
                                      "prev_id": prev_id,
                                      "name": label["name"] or "unlabeled cluster",
                                      "kind": label["kind"],
                                      "description": label["description"],
                                      "level": c["level"], "members": c["members"],
                                      "strikes": max(1, prior + 1)})
                    continue
        if prev is not None and prev["status"] == "retired":
            counts["concepts_revived"] += 1
        if prev is not None and not prev.get("has_embedding"):
            fresh.add(c["key"])
        upserts.append({"key": c["key"], "prev_id": prev_id,
                        "parent_key": c["parent_key"], "level": c["level"],
                        "name": label["name"], "kind": label["kind"],
                        "description": label["description"],
                        "members": c["members"], "embedding": None,
                        "label_basis": basis, "strikes": strikes})
    embed_errors: "list[Exception]" = []
    # With label reuse on, only a label written this pass (or a concept with no stored
    # vector) is embedded; a reused label keeps its stored vector. Off, every kept
    # concept is embedded, as before.
    embed_failures = _embed_labels(
        client if embedding_client is None else embedding_client,
        [u for u in upserts if not reuse or u["prev_id"] is None or u["key"] in fresh],
        errors=embed_errors, kb=kb)
    kept_prev = {u["prev_id"] for u in upserts if u["prev_id"] is not None}
    retire = [p["id"] for p in previous
             if p["status"] == "active" and p["id"] not in kept_prev]
    stats = {"vertices": graph.vcount(), "edges": graph.ecount(),
             "communities": len(comms), "kept": len(upserts),
             "discarded": discarded, "retired": len(retire),
             "dismissed_hits": dismissed_hits,
             "label_failures": len(label_errors), "embed_failures": embed_failures,
             "hub_dropped": hub_dropped, "knn_ms": knn_ms,
             **counts, **found["stats"]}
    if progress is not None:
        progress.update(stats)
    # A sample error per failing half travels out beside its count: a bare
    # `embed_failures: N` is undiagnosable, which cost a wasted run when an unset
    # KB_INFERENCE_URL pointed at the dashboard port. Derived once so the preview and
    # applied returns cannot drift apart.
    failures = {"label_error": str(label_errors[0]) if label_errors else None,
                "embed_error": str(embed_errors[0]) if embed_errors else None}
    plan = None
    if params.get("lobes"):
        plan, lobe_stats = _lobe_step(kb, client, graph, upserts, params,
                                          system=lobe_system, record=run_id is not None)
        stats.update(lobe_stats)
        if progress is not None:
            progress.update(stats)
    if run_id is None:
        out = {**stats, "preview": upserts, "retire": retire, "holds": holds,
               **failures}
        if plan is not None:
            # Preview only: `lobes` is the block itself (what would be written), not
            # the count the stored stats carry; the count is its length.
            out["lobes"] = plan["preview"]
        return out
    phase("applying")
    extra = dict(holds=holds, partition=found["partition"])
    if plan is None:
        res = kb.apply_concept_run(run_id, upserts, retire, **extra)
    else:
        res = kb.apply_concept_run(run_id, upserts, retire, lobes=plan, **extra)
        res.pop("lobes_created", None)
        res.pop("lobes_updated", None)
        if res.get("lobe_error"):
            # The lobe write failed and was rolled back alone; nothing was written.
            # The drift keys go too, so the next pass does not build on a decision that
            # was never written.
            stats.update({**_NO_LOBE_STATS, "lobe_error": res.pop("lobe_error")})
        else:
            stats["lobes_retired"] = res.pop("lobes_retired")
    # The failure samples are stored, not just returned: a fail-open pass degrades to
    # placeholder names, and without the reason on the row that is undiagnosable later.
    kb.finish_concept_run(run_id, status="done", stats={**stats, **res, **failures})
    return {**stats, **res, "run_id": run_id, **failures}


def _overlap(mems: "set[str]", prev: dict) -> float:
    """Jaccard overlap of a community's memory set with the set the previous concept's
    label was judged on (`label_basis`), or with its stored memory members when no basis
    is recorded (rows written before label reuse existed)."""
    basis = prev.get("label_basis")
    ref = {str(m) for m in (basis if basis is not None else prev["memory_ids"])}
    union = len(mems | ref)
    return len(mems & ref) / union if union else 0.0


def _label(client, view: dict, prev: "dict | None",
          notes: "list[str] | None" = None, errors: "list | None" = None,
          system: "str | None" = None, brake: bool = True) -> "dict | None":
    """LLM label for one community; fail-open, and label-durable for carried concepts.

    The previous concept's name is offered as a naming-stability hint ONLY when it is
    not itself a fallback placeholder — a placeholder offered back would anchor via the
    prompt's 'keep the previous name' rule and never heal. On a failed call (or no
    client) a carried concept KEEPS its previous label (name/kind/description) rather
    than degrading to a placeholder; only a concept with no usable previous label gets
    the placeholder, built from its strongest entities. A community with no entity
    either has nothing to be named after: it gets None, and the caller leaves it out of
    the pass. A bad tick never loses a named structure — and no longer loses names.
    `notes` are owner-authored curation notes (from constraints touching this community's
    members) passed through verbatim as extra grounding for the labeler. `brake` is False
    for a preview, which records nothing: its replies are kept off the route's streak of
    bad replies (kb_core.reply.watch), since a brake it tripped would be dropped unrecorded
    and leave the streak reset with no pause."""
    prev_name = (prev or {}).get("name")
    hint = prev_name if prev_name and not is_fallback_name(prev_name) else None
    if client is not None:
        try:
            sys_msg, usr_msg = build_concept_prompt(view["entities"], view["memories"],
                                                    previous_name=hint,
                                                    notes=notes or [],
                                                    system=system)
            with watch(client, "concept_label", brake=brake):
                return parse_concept(client.complete(sys_msg, usr_msg,
                                                     schema=CONCEPT_SCHEMA))
        except ProviderUnavailable:
            raise                     # a dead provider is not a bad label: abort the pass
        except Exception as exc:                     # fail-open, but no longer silent
            if errors is not None:
                errors.append(exc)
    if hint is not None:
        return {"coherent": True, "name": hint,
                "kind": (prev or {}).get("kind") or "other",
                "description": (prev or {}).get("description") or ""}
    if not view["entities"]:
        return None
    return fallback_label(view["entities"])


def _record_bad_replies(kb, errors: list, since: int, *, subject: str) -> None:
    """Record each bad reply among `errors[since:]` (the failures of the call just made)
    as one `reply_malformed` row. The labellers have no limit of tries: a failed label is
    counted per run and asked again on the next pass, so the record is what makes a
    labeller that keeps answering with something unusable visible. A pass never fails
    because its record could not be written, so any error from recording is dropped."""
    for exc in errors[since:]:
        if not isinstance(exc, MalformedReply):
            continue
        try:
            kb.record_bad_reply(exc, subject=subject)
        except Exception:                          # the record is best effort
            pass


def _embed_labels(client, upserts: "list[dict]", errors: "list | None" = None, *,
                  kb=None) -> int:
    """Embed each kept concept's name+description (its semantic handle for the read
    path — `concept_candidates` routes on it). Best-effort: on any failure — including a
    completion-only client with no .embed, and an embedder that is refused for this
    database — vectors stay NULL and the next run refreshes them. Returns the number of
    concepts left without an embedding (0 on success).

    Fail-open, but no longer silent: the exception is appended to `errors` so the caller
    can report WHY, the same contract `_label` has. A bare count cost a wasted
    consolidation run — every concept reported unembedded with nothing to diagnose from,
    the cause being a KB_INFERENCE_URL default that resolved to the dashboard port.

    With `kb`, a REMOTE embed provider's outage is honoured the way the other daemons
    honour it: while its pause is in force the embedder is not called at all (the concepts
    count as unembedded and the reason is appended), and a ProviderUnavailable from it
    records the pause for every daemon on this database. The run still commits either
    way. The local embedder, and a client that names no provider, take neither branch.

    `NO_EMBEDDER` is an install with embedding off: nothing is embedded, the vectors stay
    NULL, and that is not a failure, so nothing is counted and nothing appended."""
    if client is None or client is NO_EMBEDDER or not upserts:
        return 0
    provider = getattr(client, "provider", None)
    gated = kb is not None and provider not in (None, "local")
    try:
        if gated:
            until = kb.provider_paused(provider)
            if until is not None:
                raise InferenceError(
                    f"the embed provider {provider} is paused until "
                    f"{until:%Y-%m-%d %H:%M%z}; concept labels were not embedded")
        texts = [f"{u['name']}\n{u['description']}".strip() for u in upserts]
        for u, vec in zip(upserts, client.embed(texts)):
            u["embedding"] = vec
        return 0
    except Exception as exc:
        if gated and isinstance(exc, ProviderUnavailable):
            try:
                kb.pause_provider(exc.provider, until=exc.until,
                                  reason=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass                 # recording the pause must not cost the run either
        if errors is not None:
            errors.append(exc)
        return len(upserts)


def _lobe_step(kb, client, graph, upserts: "list[dict]", params: dict, *,
                 system: "str | None", record: bool = False
                 ) -> "tuple[dict | None, dict]":
    """Plan this pass's lobes, fail-open. Returns (plan | None, stats). A None plan
    means the lobe step failed: apply leaves lobe tables and every concept's
    lobe_id untouched. A labeller ProviderUnavailable is not fail-open (see run_once).
    `record` (an applied pass) records each bad labeller reply; a preview records none."""
    errors: "list[Exception]" = []
    try:
        plan = _plan_lobes(kb, client, graph, upserts, params, system=system,
                             errors=errors, record=record)
    except ProviderUnavailable:
        raise
    except Exception as exc:                    # fail-open: concepts still commit
        return None, {**_NO_LOBE_STATS, "lobe_label_failures": len(errors),
                      "lobe_label_error": str(errors[0]) if errors else None,
                      "lobe_error": f"{type(exc).__name__}: {exc}"}
    return plan, plan.pop("stats")


# The lobe stats of a pass whose lobe step or lobe write failed: nothing was decided.
_NO_LOBE_STATS = {"lobes": None, "lobes_new": None, "lobes_revived": None,
                  "lobes_retired": None, "lobes_rejected": None,
                  "concepts_unassigned": None, "lobe_modularity": None,
                  "lobe_reclustered": None, "lobe_drift": None,
                  "lobe_kept_previous": None, "lobes_placed": None}


def _plan_lobes(kb, client, graph, upserts: "list[dict]", params: dict, *,
                  system: "str | None", errors: list, record: bool = False) -> dict:
    """Cluster the kept top-level concepts into lobes and decide everything apply
    writes: carried ids, ring positions, colour slots, names, each concept's lobe, and
    the continuous picture behind that assignment: each concept's split of link weight
    across the lobes (`concept_affinity`, see `lobes.lobe_affinity`) and each lobe's
    link weight to every other lobe (`links` on the lobe, see `lobes.lobe_links`), both
    read off the blended weights the lobes were found on.

    Inputs are the top-level upserts: level 0, plus any sub-concept whose parent was
    dropped this pass (apply_concept_run re-levels it to a root, so it is clustered as
    one here, in the same pass). A concept's vector is the one embedded this pass,
    else the stored vector of the concept it carries, else None. Warm start: a carried
    concept starts in its previous lobe; a new one, or one that had no lobe, starts
    alone. Not every concept gets a lobe (`detect_lobes` keeps only cohesive groups
    of two or more): a lobe-less concept is simply absent from `concept_lobe`, and
    apply writes its lobe_id as NULL, also when it had a lobe before.

    Re-cluster or not: a top-level concept is NEW when it carries no previous top-level
    concept, GONE when a previous top-level concept is carried by none. This pass's
    drift is (memories of new + memories of gone) / (memories of all current + of
    gone), added to the drift accumulated since the last pass that re-clustered
    (stored in that run's stats, `lobe_drift` / `lobe_reclustered`). Leiden runs only
    when there is no warm start, `lobe_recluster` forces it, or the accumulated drift
    reaches `lobe_recluster_drift`; then with hysteresis (`detect_lobes`). Otherwise
    the previous lobes are kept and new concepts placed into them.

    Lobe ids carry by token when the warm start kept a lobe as it was, else by Jaccard
    overlap of memory-member sets (`match_concepts`), because concept ids churn: first
    against the previous active lobes, then against lobes retired within
    `lobe_revive_days` (their last membership is stored), which come back with their
    id, name, colour and first_seen_at. A previous lobe nothing matches is retired.
    Naming calls go only to lobes that are new (neither carried nor revived) or whose
    stored name is a placeholder."""
    # Top level the way apply_concept_run decides it: a child whose parent_key resolves to
    # no kept upsert (its parent was dismissed or discarded as incoherent) becomes a root.
    # While a dismissal stands, every later pass orphans the same child again, so it must
    # be clustered now or it would never get a lobe.
    top = _top_level(upserts)
    revive_days = params.get("lobe_revive_days", REVIVE_DAYS)
    prev = kb.previous_lobes(revive_days=revive_days)
    prev_lobes = prev["lobes"]
    prev_concept_lobe = prev["concept_lobes"]
    retired_lobes = prev.get("retired") or []
    embeddings = _top_vectors(kb, top)

    # Drift: the member-weighted share of top-level concepts that are new this pass or
    # gone since the last one, accumulated since the last pass that re-clustered.
    prev_top = {str(k): int(v) for k, v in (prev.get("concepts") or {}).items()}

    def weight(u) -> int:
        return sum(1 for _, kind, _ in u["members"] if kind == MEMORY)

    new_keys = {u["key"] for u in top
                if u["prev_id"] is None or str(u["prev_id"]) not in prev_top}
    carried_ids = {str(u["prev_id"]) for u in top if u["key"] not in new_keys}
    gone = sum(w for cid, w in prev_top.items() if cid not in carried_ids)
    moved = sum(weight(u) for u in top if u["key"] in new_keys) + gone
    total = sum(weight(u) for u in top) + gone
    drift = float(prev.get("drift") or 0.0) + (moved / total if total else 0.0)

    warm = bool(params["lobe_warm_start"] and prev_lobes)
    initial = None
    if warm:
        initial = {u["key"]: prev_concept_lobe[str(u["prev_id"])] for u in top
                   if u["prev_id"] is not None
                   and str(u["prev_id"]) in prev_concept_lobe} or None
    recluster = (not warm or bool(params.get("lobe_recluster"))
                 or drift >= params.get("lobe_recluster_drift", RECLUSTER_DRIFT))
    found = detect_lobes(graph, [{"key": u["key"], "members": u["members"]} for u in top],
                           embeddings, label_share=params["lobe_label_share"],
                           label_k=params["lobe_label_k"],
                           resolution=params["lobe_resolution"],
                           min_cohesion=params["lobe_min_cohesion"], initial=initial,
                           new=new_keys if warm else None, recluster=recluster,
                           hysteresis=params.get("lobe_hysteresis", HYSTERESIS))

    by_key = {u["key"]: u for u in top}

    def memories(concept_keys) -> "set[str]":
        return {str(nid) for k in concept_keys
                for nid, kind, _ in by_key[k]["members"] if kind == MEMORY}

    def largest_first(concept_keys) -> "list[dict]":
        return sorted((by_key[k] for k in concept_keys),
                      key=lambda u: (-len(u["members"]), u["key"]))

    # Identity, in order: (1) a lobe the warm start kept as it was carries its previous
    # lobe by token; (2) the rest match previous ACTIVE lobes one-to-one by Jaccard
    # overlap of memory sets (greedy, best overlap first: on a split the part with the
    # larger overlap keeps the id; on a merge the larger contributor does and the other
    # retires); (3) what is still unmatched matches lobes RETIRED within revive_days by
    # the same overlap against their last stored membership, and comes back as itself.
    prev_by_id = {str(p["id"]): p for p in prev_lobes}
    matched: "dict[str, str]" = {}
    for r in found["lobes"]:
        token = found["tokens"].get(r["key"])
        if token is not None and str(token) in prev_by_id \
                and str(token) not in matched.values():
            matched[r["key"]] = str(token)

    def overlap_match(pool: "list[dict]") -> "dict[str, str]":
        rest = [r for r in found["lobes"] if r["key"] not in matched]
        free = [p for p in pool if str(p["id"]) not in set(matched.values())]
        got = match_concepts(
            [{"key": r["key"],
              "members": [(m, MEMORY, 0.0) for m in memories(r["concepts"])]}
             for r in rest], free, min_overlap=params["lobe_match_overlap"])
        return {k: str(v) for k, v in got.items()}

    matched.update(overlap_match(prev_lobes))
    revived = overlap_match(retired_lobes)
    matched.update(revived)
    prev_by_id.update({str(p["id"]): p for p in retired_lobes
                       if str(p["id"]) in set(revived.values())})
    # Ring identity: a carried lobe is known by its previous id, a new one by its key.
    ident = {r["key"]: (matched[r["key"]] if r["key"] in matched else r["key"])
             for r in found["lobes"]}
    order = ring_order([ident[r["key"]] for r in found["lobes"]],
                       {(ident[a], ident[b]): w for (a, b), w in found["links"].items()},
                       previous=[str(p["id"]) for p in prev_lobes])
    position = {rid: i for i, rid in enumerate(order)}
    ring = sorted(found["lobes"], key=lambda r: position[ident[r["key"]]])

    colour: "dict[str, int]" = {}
    for r in ring:
        carried = prev_by_id.get(ident[r["key"]])
        if carried is not None:
            colour[r["key"]] = carried["color_index"]
    for i, r in enumerate(ring):
        if r["key"] in colour:
            continue
        used = set(colour.values())
        neighbours = {colour.get(ring[(i + d) % len(ring)]["key"]) for d in (-1, 1)}
        free = [s for s in range(LOBE_PALETTE_SIZE) if s not in used]
        calm = [s for s in range(LOBE_PALETTE_SIZE) if s not in neighbours]
        colour[r["key"]] = (free or calm or [0])[0]

    planned: "list[dict]" = []
    preview: "list[dict]" = []
    new = 0
    for r in ring:
        concepts = largest_first(r["concepts"])
        # A revived lobe is "carried" too: same id, name, colour and first_seen_at.
        carried = prev_by_id.get(ident[r["key"]])
        if carried is None:
            new += 1
        if carried is not None and carried["name_source"] == "llm":
            name, description, source = carried["name"], carried["description"], "llm"
        else:
            before = len(errors)
            label = _name_lobe(client, concepts, system=system, errors=errors,
                               brake=record)
            if record:
                _record_bad_replies(kb, errors, before,
                                    subject=str(carried["id"]) if carried is not None
                                    else "")
            if label is not None:
                name, description, source = label["name"], label["description"], "llm"
            else:
                name = fallback_lobe_name([u["name"] for u in concepts])
                description, source = None, "fallback"
        planned.append({"key": r["key"],
                        "prev_id": carried["id"] if carried is not None else None,
                        "name": name, "description": description, "name_source": source,
                        "position": position[ident[r["key"]]],
                        "color_index": colour[r["key"]]})
        preview.append({"name": name, "concepts": [u["name"] for u in concepts],
                        "position": position[ident[r["key"]]],
                        "carried": carried is not None,
                        "revived": r["key"] in revived})

    concept_lobe = {k: r["key"] for r in found["lobes"] for k in r["concepts"]}
    unassigned = sum(1 for u in top if u["key"] not in concept_lobe)
    # The split of every top-level concept's link weight across this pass's lobes (a
    # lobe-less concept has one too, when it links into a lobe), and the weight between
    # each pair of lobes. Keyed by run-local lobe key; apply turns the keys into ids.
    weights = found.get("weights") or {}
    concept_affinity = lobe_affinity(weights, concept_lobe)
    links = lobe_links(weights, concept_lobe)
    for p in planned:
        p["links"] = links.get(p["key"], {})
    # Sub-concepts take their parent's lobe (none when the parent has none) and its
    # split. Orphans were clustered above as roots.
    top_keys = {u["key"] for u in top}
    for u in upserts:
        if u["key"] in top_keys:
            continue
        if u.get("parent_key") in concept_lobe:
            concept_lobe[u["key"]] = concept_lobe[u["parent_key"]]
        if u.get("parent_key") in concept_affinity:
            concept_affinity[u["key"]] = dict(concept_affinity[u["parent_key"]])
    kept = {str(p["prev_id"]) for p in planned if p["prev_id"] is not None}
    return {"lobes": planned, "concept_lobe": concept_lobe,
            "concept_affinity": concept_affinity, "preview": preview,
            "stats": {"lobes": len(planned), "lobes_new": new,
                      "lobes_revived": len(revived),
                      "lobes_retired": sum(1 for p in prev_lobes
                                             if str(p["id"]) not in kept),
                      "lobes_rejected": found["stats"]["lobes_rejected"],
                      "concepts_unassigned": unassigned,
                      "lobe_modularity": found["stats"]["modularity"],
                      # Persisted drift state: the next pass starts from `lobe_drift`,
                      # or from 0 when this pass re-clustered (KnowledgeBase.previous_lobes).
                      "lobe_reclustered": recluster,
                      "lobe_drift": round(drift, 6),
                      "lobe_kept_previous": found["stats"]["kept_previous"],
                      "lobes_placed": found["stats"]["placed"],
                      "lobe_label_failures": len(errors),
                      "lobe_label_error": str(errors[0]) if errors else None,
                      "lobe_error": None}}


def _top_level(upserts: "list[dict]") -> "list[dict]":
    """The top-level upserts the way apply_concept_run decides it: level 0, or a child
    whose parent_key resolves to no kept upsert (its parent was dismissed or discarded
    as incoherent), which apply re-levels to a root."""
    kept_keys = {u["key"] for u in upserts}
    return [u for u in upserts
            if u["level"] == 0 or (u.get("parent_key") or "") not in kept_keys]


def _top_vectors(kb, top: "list[dict]") -> "dict[str, list[float] | None]":
    """Each top-level concept's label vector: the one embedded this pass, else the
    stored vector of the concept it carries, else None."""
    stored = kb.concept_embeddings([u["prev_id"] for u in top
                                    if u["embedding"] is None and u["prev_id"] is not None])
    return {u["key"]: (u["embedding"] if u["embedding"] is not None
                       else stored.get(str(u["prev_id"])))
            for u in top}


def _name_lobe(client, concepts: "list[dict]", *, system: "str | None",
                 errors: list, brake: bool = True) -> "dict | None":
    """One labeller call for one lobe; None means "use the placeholder" (no client,
    or a failed call, recorded in `errors`). ProviderUnavailable propagates. `brake` is
    False for a preview, which records nothing, as for `_label`."""
    if client is None or system is None:
        return None
    try:
        sys_msg, usr_msg = build_lobe_prompt(
            [{"name": u["name"], "kind": u["kind"], "description": u["description"],
              "member_count": len(u["members"])} for u in concepts], system=system)
        with watch(client, "lobe_label", brake=brake):
            return parse_lobe(client.complete(sys_msg, usr_msg, schema=LOBE_SCHEMA))
    except ProviderUnavailable:
        raise
    except Exception as exc:                     # fail-open to the placeholder name
        errors.append(exc)
        return None
