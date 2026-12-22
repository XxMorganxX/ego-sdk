"""`kb-consolidate`: one concept-consolidation pass. Default previews the communities it
would persist; --apply rebuilds the derived concept layer (safe — concepts are derived
data and the next run replaces them); --list shows the current active layer.
Mirrors denoise_instances.py: preview-first, --apply commits."""
from __future__ import annotations

import argparse
import os

from kb_core import extras
from kb_core import logs
from kb_core.concepts import HYSTERESIS as CONCEPT_HYSTERESIS
from kb_core.consolidate import (CONCEPT_HOLD_DAYS, CONCEPT_REVIVE_DAYS, CONCEPT_STRIKES,
                                 RELABEL_OVERLAP, build_consolidation_clients, env_flag,
                                 run_once)
from kb_core.engine import start_schema, open_or_exit
from kb_core.lobes import HYSTERESIS, MIN_COHESION, RECLUSTER_DRIFT, REVIVE_DAYS


def _stability(r: dict) -> str:
    return (f"reclustered={r.get('lobe_reclustered')} drift={r.get('lobe_drift')} "
            f"placed={r.get('lobes_placed')} revived={r.get('lobes_revived')}")


def _concept_stability(r: dict) -> str:
    return (f"revived={r.get('concepts_revived')} "
            f"labels_reused={r.get('labels_reused')} "
            f"label_calls={r.get('label_calls')} "
            f"held_incoherent={r.get('held_incoherent')} "
            f"strikes={r.get('concept_strikes')} struck_out={r.get('struck_out')} "
            f"partition_kept={r.get('partition_kept')}")


def _print_lobe_summary(r: dict) -> None:
    if r.get("lobe_error"):
        print(f"lobes: skipped ({r['lobe_error']})")
        return
    print(f"lobes: {r.get('lobes')} (new={r.get('lobes_new')} "
          f"retired={r.get('lobes_retired')} "
          f"rejected={r.get('lobes_rejected')} "
          f"unassigned={r.get('concepts_unassigned')} "
          f"modularity={r.get('lobe_modularity')} "
          f"label_failures={r.get('lobe_label_failures')} {_stability(r)})")


def _print_lobe_preview(r: dict) -> None:
    if r.get("lobe_error"):
        print(f"\nlobes: skipped ({r['lobe_error']})")
        return
    block = r.get("lobes") or []
    print(f"\nlobes: {len(block)} (new={r.get('lobes_new')} "
          f"would retire={r.get('lobes_retired')} "
          f"rejected={r.get('lobes_rejected')} "
          f"unassigned={r.get('concepts_unassigned')} "
          f"modularity={r.get('lobe_modularity')} {_stability(r)})")
    for g in sorted(block, key=lambda g: g["position"]):
        tag = ("revived" if g.get("revived") else "carried") if g["carried"] else "new"
        print(f"  {g['position']}. {g['name']}  [{tag}] — {', '.join(g['concepts'])}")


def main() -> None:
    logs.configure_entry_point()
    env = os.environ
    p = argparse.ArgumentParser(
        description="Discover + label concept communities over the KB. "
                    "Default previews; --apply commits.")
    p.add_argument("--apply", action="store_true", help="persist (else dry-run preview)")
    p.add_argument("--no-label", action="store_true",
                   help="skip the LLM labeler (placeholder names from top entities; a "
                        "cluster with no entity is left out)")
    p.add_argument("--list", action="store_true", help="print active concepts and exit")
    p.add_argument("--knn-k", type=int,
                   default=int(env.get("KB_CONSOLIDATE_KNN_K", "8")))
    p.add_argument("--min-sim", type=float,
                   default=float(env.get("KB_CONSOLIDATE_MIN_SIM", "0.55")))
    p.add_argument("--resolution", type=float,
                   default=float(env.get("KB_CONSOLIDATE_RESOLUTION", "1.0")))
    p.add_argument("--min-size", type=int,
                   default=int(env.get("KB_CONSOLIDATE_MIN_SIZE", "3")))
    p.add_argument("--split-cohesion", type=float,
                   default=float(env.get("KB_CONSOLIDATE_SPLIT_COHESION", "0.5")),
                   help="a sub-community becomes a level-1 child only if this "
                        "fraction of the edge weight touching it stays internal")
    p.add_argument("--entity-share", type=float,
                   default=float(env.get("KB_CONSOLIDATE_ENTITY_SHARE", "0.25")),
                   help="an entity joins every concept holding >= this share "
                        "of its mention weight")
    p.add_argument("--hub-share", type=float,
                   default=float(env.get("KB_CONSOLIDATE_HUB_SHARE", "0.10")),
                   help="FALLBACK frequency cap, used only when --min-coherence-lift is "
                        "disabled: entities mentioned in more than this share of memories "
                        "are excluded from clustering (graph stopwords, retrieval "
                        "untouched); <= 0 disables the cap")
    p.add_argument("--min-coherence-lift", type=float,
                   default=float(env.get("KB_CONSOLIDATE_MIN_COHERENCE_LIFT", "0")),
                   help="an entity is a clustering stopword when its memories are less "
                        "alike than this multiple of the corpus-average memory pair "
                        "(1.0 = must beat chance). Judges what --hub-share only proxies "
                        "for; <= 0 falls back to the frequency cap")
    p.add_argument("--entity-alpha", type=float,
                   default=float(env.get("KB_CONSOLIDATE_ENTITY_ALPHA", "1.0")),
                   help="explicit entity:embedding mixing ratio -- scales every mention "
                        "edge, leaves kNN edges alone. 1.0 (default) is the historical "
                        "behaviour, whose 25/75 weight split was never chosen but fell "
                        "out of the damping curve")
    p.add_argument("--no-lobes", dest="lobes", action="store_false",
                   default=env_flag(env.get("KB_CONSOLIDATE_LOBES"), True),
                   help="skip concept lobes (clusters of top-level concepts); the "
                        "lobe tables and each concept's lobe are left as they are")
    p.add_argument("--lobe-resolution", type=float,
                   default=float(env.get("KB_CONSOLIDATE_LOBE_RESOLUTION", "3.0")),
                   help="Leiden resolution over the concept graph; higher gives more, "
                        "smaller lobes")
    p.add_argument("--lobe-label-share", type=float,
                   default=float(env.get("KB_CONSOLIDATE_LOBE_LABEL_SHARE", "0.40")),
                   help="share of concept-to-concept link weight taken from label "
                        "embeddings (the rest comes from memory links)")
    p.add_argument("--lobe-label-k", type=int,
                   default=int(env.get("KB_CONSOLIDATE_LOBE_LABEL_K", "3")),
                   help="label-embedding neighbours each concept keeps")
    p.add_argument("--lobe-min-cohesion", type=float,
                   default=float(env.get("KB_CONSOLIDATE_LOBE_MIN_COHESION",
                                         str(MIN_COHESION))),
                   help="a candidate lobe is kept only when at least this share of the "
                        "link weight touching its concepts stays inside it; its concepts "
                        "are otherwise left without a lobe. 0 keeps every group of two "
                        "or more")
    p.add_argument("--lobe-cold-start", dest="lobe_warm_start",
                   action="store_false",
                   default=env_flag(env.get("KB_CONSOLIDATE_LOBE_WARM_START"), True),
                   help="partition lobes from scratch instead of starting each "
                        "carried concept in its previous lobe")
    p.add_argument("--lobe-hysteresis", type=float,
                   default=float(env.get("KB_CONSOLIDATE_LOBE_HYSTERESIS",
                                         str(HYSTERESIS))),
                   help="a re-cluster replaces the previous lobes only when its quality "
                        "is better by more than this share; 0 always replaces")
    p.add_argument("--lobe-recluster-drift", type=float,
                   default=float(env.get("KB_CONSOLIDATE_LOBE_RECLUSTER_DRIFT",
                                         str(RECLUSTER_DRIFT))),
                   help="re-cluster lobes only once this share of top-level concepts "
                        "(by memories) is new or gone since the last re-cluster; below "
                        "it new concepts are placed into the existing lobes. 0 "
                        "re-clusters every pass")
    p.add_argument("--lobe-revive-days", type=int,
                   default=int(env.get("KB_CONSOLIDATE_LOBE_REVIVE_DAYS",
                                       str(REVIVE_DAYS))),
                   help="a lobe retired within this many days whose cluster re-forms "
                        "comes back as itself; 0 never revives")
    p.add_argument("--lobe-recluster", action="store_true",
                   help="force a full lobe re-cluster on this pass, whatever the drift")
    p.add_argument("--cold-start", dest="concept_warm_start", action="store_false",
                   default=env_flag(env.get("KB_CONSOLIDATE_WARM_START"), True),
                   help="find the concept partition from scratch instead of starting "
                        "Leiden from the partition the last pass stored")
    p.add_argument("--hysteresis", type=float,
                   default=float(env.get("KB_CONSOLIDATE_HYSTERESIS",
                                         str(CONCEPT_HYSTERESIS))),
                   help="a re-optimised concept partition replaces the kept one only "
                        "when its quality is better by more than this share; 0 takes "
                        "any improvement")
    p.add_argument("--revive-days", type=float,
                   default=float(env.get("KB_CONSOLIDATE_REVIVE_DAYS",
                                         str(CONCEPT_REVIVE_DAYS))),
                   help="a concept retired within this many days whose cluster "
                        "re-forms comes back as itself; 0 never revives")
    p.add_argument("--no-label-reuse", dest="concept_label_reuse", action="store_false",
                   default=env_flag(env.get("KB_CONSOLIDATE_LABEL_REUSE"), True),
                   help="judge and label every community on every pass, even one whose "
                        "membership has not changed")
    p.add_argument("--relabel-overlap", type=float,
                   default=float(env.get("KB_CONSOLIDATE_RELABEL_OVERLAP",
                                         str(RELABEL_OVERLAP))),
                   help="a carried cluster keeps its stored label (no labeller call) "
                        "while its memories overlap the set the label was judged on by "
                        "at least this Jaccard")
    p.add_argument("--hold-days", type=float,
                   default=float(env.get("KB_CONSOLIDATE_HOLD_DAYS",
                                         str(CONCEPT_HOLD_DAYS))),
                   help="a cluster judged incoherent is discarded without a new "
                        "judgment while it re-forms within this many days; 0 forgets "
                        "the verdict")
    p.add_argument("--strikes", type=int,
                   default=int(env.get("KB_CONSOLIDATE_STRIKES", str(CONCEPT_STRIKES))),
                   help="consecutive incoherent verdicts that retire a coherent "
                        "concept; 1 retires it on the first")
    p.add_argument("--relabel", action="store_true",
                   help="judge and label every unlocked community on this pass, "
                        "whatever its overlap (held clusters included)")
    args = p.parse_args()
    if not args.list:
        # Before a database is opened: without the clustering packages there is no pass
        # to run. --list runs none: it reads the stored layer, in any install.
        extras.require_or_exit("graph", "kb-consolidate")
    hub_share = args.hub_share if args.hub_share > 0 else None
    min_lift = args.min_coherence_lift if args.min_coherence_lift > 0 else None

    # No URL is passed: the engine takes KB_DATABASE_URL, or the `[database] url` of the
    # kb.toml KB_CONFIG names, and raises KeyError naming the variable that is not set.
    engine = open_or_exit("kb-consolidate", env=env)
    try:
        start_schema(engine, "kb-consolidate")
        kb = engine.kb

        if args.list:
            for c in kb.active_concepts():
                indent = "  " if c["level"] else ""
                print(f"{indent}[{c['kind']:7}] {c['name']}  ({c['member_count']} members)")
            return

        if args.no_label:
            label_client = embedding_client = None
        else:
            # engine.env: the routing file a kb.toml names, as the daemon reads it.
            # A preview stores no vector, so its embedder must not record or adopt this
            # database's embedder: only --apply builds a write-path one.
            label_client, embedding_client = build_consolidation_clients(
                engine.env, kb=kb, writes=args.apply)
        r = run_once(kb, label_client, embedding_client=embedding_client,
                     knn_k=args.knn_k, knn_min_sim=args.min_sim,
                     resolution=args.resolution, min_memories=args.min_size,
                     split_cohesion=args.split_cohesion,
                     entity_share=args.entity_share, hub_share=hub_share,
                     min_coherence_lift=min_lift, entity_alpha=args.entity_alpha,
                     lobes=args.lobes, lobe_resolution=args.lobe_resolution,
                     lobe_label_share=args.lobe_label_share,
                     lobe_label_k=args.lobe_label_k,
                     lobe_min_cohesion=args.lobe_min_cohesion,
                     lobe_warm_start=args.lobe_warm_start,
                     lobe_hysteresis=args.lobe_hysteresis,
                     lobe_recluster_drift=args.lobe_recluster_drift,
                     lobe_revive_days=args.lobe_revive_days,
                     lobe_recluster=args.lobe_recluster,
                     concept_warm_start=args.concept_warm_start,
                     concept_hysteresis=args.hysteresis,
                     concept_revive_days=args.revive_days,
                     concept_label_reuse=args.concept_label_reuse,
                     concept_relabel_overlap=args.relabel_overlap,
                     concept_hold_days=args.hold_days, concept_strikes=args.strikes,
                     relabel=args.relabel,
                     apply=args.apply, trigger_reason="cli")
        gate = (f"coherence lift>={min_lift}" if min_lift is not None
                else f"hub_share={hub_share}" if hub_share is not None else "no cap")
        print(f"graph: {r['vertices']} vertices / {r['edges']} edges — "
              f"{r['communities']} communities, {r['kept']} kept, "
              f"{r['discarded']} discarded, {r['hub_dropped']} hub-dropped ({gate})")
        print(f"stability: {_concept_stability(r)}")
        if args.apply:
            print(f"applied run {r['run_id']}: created={r['created']} "
                  f"updated={r['updated']} retired={r['retired']}")
            if args.lobes:
                _print_lobe_summary(r)
            return
        for u in r["preview"]:
            n_mem = sum(1 for _, k, _ in u["members"] if k == "memory")
            indent = "  " if u["level"] else ""
            print(f"{indent}[{u['kind']:7}] {u['name']}  "
                  f"({n_mem} memories, {len(u['members']) - n_mem} entities)")
        if args.lobes:
            _print_lobe_preview(r)
        print(f"\nPreview only — re-run with --apply to persist "
              f"({len(r['retire'])} would retire).")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
