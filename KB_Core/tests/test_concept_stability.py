"""Concept stability: warm-started partition, revival, label reuse, held incoherent
verdicts and the two-strike rule (consolidate.run_once, concepts.find_communities).
All names are invented."""
import hashlib
import json
import random

import pytest

from kb_core.concepts import (MEMORY, build_graph, detect_communities, find_communities,
                              match_concepts)
from kb_core.consolidate import run_once
from kb_core.domain import NodeRecord
from kb_core.entities import MENTIONS

# Every stability mechanism off: the pass as it was before them.
OFF = {"concept_warm_start": False, "concept_revive_days": 0,
       "concept_label_reuse": False, "concept_hold_days": 0, "concept_strikes": 1}


# ---- pure: the partition ---------------------------------------------------------------

def _fixture_graph(seed: int, *, drop: "frozenset[str]" = frozenset()):
    """Six invented topics of eight notes each, every note mentioning two of its topic's
    three entities, with kNN edges inside a topic and a few noisy ones across."""
    rng = random.Random(seed)
    mention, knn = [], []
    topics = [f"t{t}" for t in range(6)]
    for t in topics:
        notes = [f"{t}-note{i}" for i in range(8)]
        ents = [f"{t}-ent{i}" for i in range(3)]
        for n in notes:
            for e in rng.sample(ents, 2):
                mention.append({"memory_id": n, "entity_id": e,
                                "weight": round(rng.uniform(0.5, 1.0), 3), "support": 5})
            for o in rng.sample([x for x in notes if x != n], 3):
                knn.append({"src": n, "dst": o, "sim": round(rng.uniform(0.6, 0.95), 3)})
    for _ in range(30):
        a, b = rng.sample(topics, 2)
        knn.append({"src": f"{a}-note{rng.randrange(8)}", "dst": f"{b}-note{rng.randrange(8)}",
                    "sim": round(rng.uniform(0.55, 0.7), 3)})
    mention = [e for e in mention if e["memory_id"] not in drop]
    knn = [e for e in knn if e["src"] not in drop and e["dst"] not in drop]
    return build_graph(mention, knn, hub_share=None)


def _digest(comms) -> str:
    rows = [[c["key"], c["level"], c["parent_key"],
             [[m, k, round(s, 3)] for m, k, s in c["members"]]] for c in comms]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


# Digests of `detect_communities` on these fixtures, computed with the code as it was
# before the warm start existed. A cold `find_communities` must reproduce them exactly.
PRE_CHANGE = {1: "55f306638df35f78", 2: "56108ef7385969d9", 3: "a5d8b23fca72455f"}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cold_partition_is_the_pre_change_partition(seed):
    g = _fixture_graph(seed)
    assert _digest(detect_communities(g, split_cohesion=0.3)) == PRE_CHANGE[seed]
    cold = find_communities(g, split_cohesion=0.3)
    assert _digest(cold["communities"]) == PRE_CHANGE[seed]
    assert cold["stats"]["partition_warm"] is False
    assert set(cold["partition"]) == set(g.vs["name"])     # every vertex stored


def _prev(found: dict) -> dict:
    part = found["partition"]
    return {"cell": {n: c for n, (c, s) in part.items()},
            "subcell": {n: s for n, (c, s) in part.items() if s is not None}}


@pytest.mark.parametrize("hysteresis", [0.0, 0.001, 0.5])
def test_warm_start_is_a_fixed_point(hysteresis):
    """Fed its own partition back with unchanged input, the warm start returns it: same
    partition, same communities, the kept partition chosen at every level."""
    g = _fixture_graph(1)
    first = find_communities(g, split_cohesion=0.3, previous=_prev(
        find_communities(g, split_cohesion=0.3)), hysteresis=hysteresis)
    again = find_communities(g, split_cohesion=0.3, previous=_prev(first),
                             hysteresis=hysteresis)
    assert again["partition"] == first["partition"]
    assert _digest(again["communities"]) == _digest(first["communities"])
    assert again["stats"]["partition_warm"] is True
    assert again["stats"]["partition_kept"] is True
    assert again["stats"]["subpartitions_replaced"] == 0
    assert again["stats"]["subpartitions_cold"] == 0


def _two_cliques():
    knn = [{"src": f"{g}{i}", "dst": f"{g}{j}", "sim": 0.9}
           for g in "ab" for i in range(5) for j in range(i + 1, 5)]
    knn.append({"src": "a0", "dst": "b0", "sim": 0.6})
    return build_graph([], knn)


def test_hysteresis_keeps_the_previous_partition_unless_clearly_better():
    """A previous partition with one note on the wrong side: with no margin the warm
    start moves it home (better quality), a large margin keeps the previous cells."""
    g = _two_cliques()
    wrong = {"cell": {**{f"a{i}": 0 for i in range(1, 5)}, "a0": 1,
                      **{f"b{i}": 1 for i in range(5)}}, "subcell": {}}
    moved = find_communities(g, min_memories=1, previous=wrong, hysteresis=0.0)
    assert moved["stats"]["partition_kept"] is False
    assert moved["partition"]["a0"][0] == moved["partition"]["a1"][0]
    kept = find_communities(g, min_memories=1, previous=wrong, hysteresis=10.0)
    assert kept["stats"]["partition_kept"] is True
    assert kept["partition"]["a0"][0] == kept["partition"]["b1"][0]


def test_a_new_vertex_joins_the_cell_it_is_most_linked_to():
    g = _two_cliques()
    known = {"cell": {**{f"a{i}": 0 for i in range(1, 5)},
                      **{f"b{i}": 1 for i in range(5)}}, "subcell": {}}   # a0 is new
    kept = find_communities(g, min_memories=1, previous=known, hysteresis=10.0)
    assert kept["partition"]["a0"][0] == kept["partition"]["a1"][0]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_warm_start_confines_a_small_edit(seed):
    """Removing one note from a settled warm partition: every community outside that
    note's topic comes back exactly as it was, and the level-0 cells all do."""
    g = _fixture_graph(seed)
    base = find_communities(g, split_cohesion=0.3,
                            previous=_prev(find_communities(g, split_cohesion=0.3)))
    drop = "t3-note5"
    warm = find_communities(_fixture_graph(seed, drop=frozenset({drop})),
                            split_cohesion=0.3, previous=_prev(base))

    def sets(found, level):
        return sorted(sorted(m for m, k, _ in c["members"] if k == MEMORY and m != drop)
                      for c in found["communities"] if c["level"] == level)
    assert sets(warm, 0) == sets(base, 0)
    assert [c for c in sets(warm, 1) if not c[0].startswith("t3-")] == \
        [c for c in sets(base, 1) if not c[0].startswith("t3-")]


def test_match_concepts_index_matches_the_full_scan():
    rng = random.Random(5)
    pool = [f"m{i}" for i in range(40)]
    comms = [{"key": f"c{i}", "members": [(m, MEMORY, 1.0) for m in rng.sample(pool, 8)]}
             for i in range(12)]
    prev = [{"id": f"p{i}", "memory_ids": rng.sample(pool, 8)} for i in range(30)]

    def brute(min_overlap):
        scored = []
        for c in comms:
            a = {m for m, _, _ in c["members"]}
            for p in prev:
                b = set(p["memory_ids"])
                j = len(a & b) / len(a | b)
                if j >= min_overlap:
                    scored.append((j, c["key"], p["id"]))
        scored.sort(key=lambda t: (-t[0], t[1]))
        out, used = {}, set()
        for _, k, pid in scored:
            if k not in out and pid not in used:
                out[k] = pid
                used.add(pid)
        return out
    for t in (0.0, 0.2, 0.3, 0.5):
        assert match_concepts(comms, prev, min_overlap=t) == brute(t)


# ---- the pass, on the test database ------------------------------------------------------

def _vec(axis):
    v = [0.0] * 1024
    v[axis] = 1.0
    return v


NAMES = ("Alder", "Birch", "Cedar")


def _note(kb, name, i, axis):
    m = kb.upsert(NodeRecord(source="agent", external_id=f"{name}{i}", type="note",
                             content=f"note about {name}", slug=f"{name.lower()}{i}",
                             title=f"{name} {i}"))
    kb.set_embedding(m.id, _vec(axis), embedded_hash=f"h{name}{i}")
    for ent in (f"{name}Repo", f"{name}Person"):
        e = kb.upsert_entity(ent, categories=["tool"])
        kb.link_entity(m.id, e.node.id, MENTIONS, weight=0.9)
    return m.id


def _seed(kb, sizes=None):
    """Invented clusters of notes, each glued by two entities and one embedding axis."""
    sizes = sizes or {n: 3 for n in NAMES}
    return {n: [_note(kb, n, i, NAMES.index(n)) for i in range(k)]
            for n, k in sizes.items()}


class Judge:
    """Coherent unless the cluster's name is in `incoherent`; counts calls per name."""
    def __init__(self, incoherent=()):
        self.incoherent = set(incoherent)
        self.calls: "dict[str, int]" = {}

    @property
    def total(self):
        return sum(self.calls.values())

    def complete(self, system_prompt, user_prompt, *, schema=None):
        name = next(n for n in NAMES if f"{n}Repo" in user_prompt)
        self.calls[name] = self.calls.get(name, 0) + 1
        return json.dumps({"coherent": name not in self.incoherent,
                           "name": f"{name} project", "kind": "project",
                           "description": f"notes about {name}"})

    def embed(self, texts):
        return [_vec(10 + NAMES.index(t.split()[0])) for t in texts]


def _row(kb, name):
    with kb._pool.connection() as conn:
        return conn.execute(
            "SELECT id, name, status, first_seen_at, label_locked, incoherent_strikes, "
            "label_basis, embedding IS NOT NULL AS has_embedding FROM concepts "
            "WHERE name = %s ORDER BY updated_at DESC LIMIT 1", (name,)).fetchone()


def _kill(kb, ids):
    with kb._pool.connection() as conn:
        conn.execute("UPDATE nodes SET dead_at = now() WHERE id = ANY(%s)", (list(ids),))


def _revive_notes(kb, ids):
    with kb._pool.connection() as conn:
        conn.execute("UPDATE nodes SET dead_at = NULL WHERE id = ANY(%s)", (list(ids),))


def test_revival_restores_identity_without_a_labeller_call(kb):
    notes = _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    birch = _row(kb, "Birch project")
    kb.set_concept_label(birch["id"], name="Birch project", kind="project")   # lock
    _kill(kb, notes["Birch"])
    gone = run_once(kb, Judge(), min_memories=3)
    assert gone["retired"] == 1 and _row(kb, "Birch project")["status"] == "retired"

    _revive_notes(kb, notes["Birch"])
    judge = Judge()
    back = run_once(kb, judge, min_memories=3)

    row = _row(kb, "Birch project")
    assert row["id"] == birch["id"] and row["status"] == "active"
    assert row["first_seen_at"] == birch["first_seen_at"] and row["label_locked"]
    assert row["has_embedding"]
    assert back["concepts_revived"] == 1 and back["created"] == 0
    assert judge.total == 0                  # revived and carried labels were all reused


def test_revival_off_mints_a_new_concept(kb):
    notes = _seed(kb)
    run_once(kb, Judge(), min_memories=3, **OFF)
    first = _row(kb, "Birch project")["id"]
    _kill(kb, notes["Birch"])
    run_once(kb, Judge(), min_memories=3, **OFF)
    _revive_notes(kb, notes["Birch"])
    back = run_once(kb, Judge(), min_memories=3, **OFF)
    assert back["created"] == 1 and back.get("concepts_revived") == 0
    assert _row(kb, "Birch project")["id"] != first


def test_a_revived_concept_is_judged_when_it_moved(kb):
    """Revival brings the id back whatever the overlap; the label is reused only within
    the relabel overlap of the set it was judged on."""
    notes = _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    birch = _row(kb, "Birch project")["id"]
    _kill(kb, notes["Birch"])
    run_once(kb, Judge(), min_memories=3)
    _revive_notes(kb, notes["Birch"])
    _note(kb, "Birch", 3, NAMES.index("Birch"))              # 3 of 4 notes: J 0.75
    judge = Judge()
    back = run_once(kb, judge, min_memories=3)
    assert back["concepts_revived"] == 1 and _row(kb, "Birch project")["id"] == birch
    assert judge.calls == {"Birch": 1}


def test_label_reuse_makes_no_call_on_an_unchanged_pass(kb):
    _seed(kb)
    first = Judge()
    run_once(kb, first, min_memories=3)
    assert first.total == 3
    judge = Judge()
    r = run_once(kb, judge, min_memories=3)
    assert judge.total == 0 and r["label_calls"] == 0 and r["labels_reused"] == 3
    assert r["created"] == 0 and r["retired"] == 0 and r["embed_failures"] == 0
    legacy = Judge()
    run_once(kb, legacy, min_memories=3, concept_label_reuse=False)
    assert legacy.total == 3                                  # off: judged every pass


def test_label_reuse_rejudges_past_the_threshold(kb):
    _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    _note(kb, "Alder", 3, NAMES.index("Alder"))              # Alder: J 3/4 = 0.75
    judge = Judge()
    r = run_once(kb, judge, min_memories=3)
    assert judge.calls == {"Alder": 1} and r["labels_reused"] == 2
    looser = Judge()
    _note(kb, "Cedar", 3, NAMES.index("Cedar"))              # Cedar: J 0.75 too
    run_once(kb, looser, min_memories=3, concept_relabel_overlap=0.7)
    assert looser.total == 0                                  # within a 0.7 overlap


def test_label_reuse_measures_drift_from_the_judged_basis(kb):
    """Each pass moves the cluster a little; the overlap is measured against the set the
    label was judged on, so small steps add up to a new judgment."""
    _seed(kb, {"Alder": 9, "Birch": 3})
    run_once(kb, Judge(), min_memories=3)
    calls = []
    for i in (9, 10, 11):                                    # 9/10, 9/11, then 9/12
        _note(kb, "Alder", i, NAMES.index("Alder"))
        judge = Judge()
        run_once(kb, judge, min_memories=3)
        calls.append(judge.calls.get("Alder", 0))
    assert calls == [0, 0, 1]


def test_relabel_forces_every_unlocked_judgment(kb):
    _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    judge = Judge()
    r = run_once(kb, judge, min_memories=3, relabel=True)
    assert judge.total == 3 and r["labels_reused"] == 0
    with kb._pool.connection() as conn:
        params = conn.execute("SELECT params FROM concept_runs WHERE id = %s",
                              (r["run_id"],)).fetchone()["params"]
    assert params["relabel"] is True


def test_placeholder_labels_are_judged_again(kb):
    _seed(kb)
    run_once(kb, None, min_memories=3)                       # placeholders only
    judge = Judge()
    run_once(kb, judge, min_memories=3)
    assert judge.total == 3
    assert {c["name"] for c in kb.active_concepts()} == {f"{n} project" for n in NAMES}


def test_a_held_incoherent_cluster_is_not_judged_again(kb):
    _seed(kb)
    first = Judge(incoherent={"Cedar"})
    r1 = run_once(kb, first, min_memories=3)
    assert r1["discarded"] == 1 and r1["holds_written"] == 1
    held = _row(kb, "Cedar project")
    assert held["status"] == "retired" and held["incoherent_strikes"] == 1
    assert {c["name"] for c in kb.active_concepts()} == {"Alder project", "Birch project"}

    # The judge would now say coherent; the held verdict is not asked again.
    judge = Judge()
    r2 = run_once(kb, judge, min_memories=3)
    assert judge.total == 0 and r2["held_incoherent"] == 1 and r2["discarded"] == 1
    assert "Cedar project" not in {c["name"] for c in kb.active_concepts()}


def test_a_held_cluster_is_judged_again_once_it_moves(kb):
    _seed(kb)
    run_once(kb, Judge(incoherent={"Cedar"}), min_memories=3)
    held = _row(kb, "Cedar project")["id"]
    _note(kb, "Cedar", 3, NAMES.index("Cedar"))              # J 0.75 against the verdict
    judge = Judge()
    r = run_once(kb, judge, min_memories=3)
    assert judge.calls == {"Cedar": 1}
    row = _row(kb, "Cedar project")
    assert row["status"] == "active" and row["id"] == held   # the held row becomes it
    assert row["incoherent_strikes"] == 0 and r["concepts_revived"] == 1


def test_hold_off_judges_an_incoherent_cluster_every_pass(kb):
    _seed(kb)
    run_once(kb, Judge(incoherent={"Cedar"}), min_memories=3, concept_hold_days=0)
    with kb._pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM concepts WHERE status = 'retired'"
                            ).fetchone()["n"] == 0
    judge = Judge(incoherent={"Cedar"})
    r = run_once(kb, judge, min_memories=3, concept_hold_days=0)
    assert judge.calls == {"Cedar": 1} and r["discarded"] == 1


def test_two_strikes_before_a_coherent_concept_is_retired(kb):
    _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    alder = _row(kb, "Alder project")["id"]
    _note(kb, "Alder", 3, NAMES.index("Alder"))              # moved: it is judged again
    judge = Judge(incoherent={"Alder"})
    first = run_once(kb, judge, min_memories=3)
    row = _row(kb, "Alder project")
    assert first["concept_strikes"] == 1 and first["retired"] == 0
    assert row["status"] == "active" and row["id"] == alder
    assert row["incoherent_strikes"] == 1

    second = run_once(kb, judge, min_memories=3)            # still moved from its basis
    row = _row(kb, "Alder project")
    assert judge.calls == {"Alder": 2}
    assert second["struck_out"] == 1 and second["retired"] == 1
    assert row["status"] == "retired" and row["incoherent_strikes"] == 2

    after = Judge()                                          # now held: not asked again
    third = run_once(kb, after, min_memories=3)
    assert after.total == 0 and third["held_incoherent"] == 1


def test_a_coherent_verdict_clears_the_strike(kb):
    _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    _note(kb, "Alder", 3, NAMES.index("Alder"))
    run_once(kb, Judge(incoherent={"Alder"}), min_memories=3)
    assert _row(kb, "Alder project")["incoherent_strikes"] == 1
    run_once(kb, Judge(), min_memories=3)
    row = _row(kb, "Alder project")
    assert row["status"] == "active" and row["incoherent_strikes"] == 0


def test_one_strike_retires_on_the_first_incoherent_verdict(kb):
    _seed(kb)
    run_once(kb, Judge(), min_memories=3, concept_strikes=1)
    _note(kb, "Alder", 3, NAMES.index("Alder"))
    r = run_once(kb, Judge(incoherent={"Alder"}), min_memories=3, concept_strikes=1)
    assert r["retired"] == 1 and r["concept_strikes"] == 0
    assert _row(kb, "Alder project")["status"] == "retired"


def test_dismissed_stays_dismissed_with_revival_and_reuse(kb):
    notes = _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    birch = _row(kb, "Birch project")["id"]
    kb.set_concept_status(birch, "dismissed")
    _kill(kb, notes["Birch"])
    run_once(kb, Judge(), min_memories=3)
    _revive_notes(kb, notes["Birch"])
    r = run_once(kb, Judge(), min_memories=3)
    assert r["dismissed_hits"] == 1 and r["concepts_revived"] == 0
    assert _row(kb, "Birch project")["status"] == "dismissed"


def test_member_overrides_follow_a_revived_concept(kb):
    notes = _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    birch = _row(kb, "Birch project")["id"]
    kb.override_concept_member(birch, notes["Birch"][0], "remove")
    _kill(kb, notes["Birch"])
    run_once(kb, Judge(), min_memories=3)
    _revive_notes(kb, notes["Birch"])
    run_once(kb, Judge(), min_memories=3)
    revived = next(c for c in kb.active_concepts() if c["id"] == birch)
    assert str(notes["Birch"][0]) not in {str(m) for m in revived["memory_ids"]}


def test_the_partition_is_stored_and_the_next_pass_starts_warm(kb):
    _seed(kb)
    first = run_once(kb, Judge(), min_memories=3)
    assert first["partition_warm"] is False
    with kb._pool.connection() as conn:
        stored = conn.execute("SELECT count(*) AS n FROM concept_partition").fetchone()["n"]
    assert stored == first["vertices"]
    again = run_once(kb, Judge(), min_memories=3)
    assert again["partition_warm"] is True and again["partition_kept"] is True
    cold = run_once(kb, Judge(), min_memories=3, concept_warm_start=False)
    assert cold["partition_warm"] is False


def test_preview_writes_no_stability_state(kb):
    _seed(kb)
    r = run_once(kb, Judge(incoherent={"Cedar"}), min_memories=3, apply=False)
    assert len(r["holds"]) == 1
    with kb._pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM concepts").fetchone()["n"] == 0
        assert conn.execute("SELECT count(*) AS n FROM concept_partition"
                            ).fetchone()["n"] == 0


def test_run_records_the_stability_params_and_stats(kb):
    _seed(kb)
    r = run_once(kb, Judge(), min_memories=3)
    with kb._pool.connection() as conn:
        row = conn.execute("SELECT params, stats FROM concept_runs WHERE id = %s",
                           (r["run_id"],)).fetchone()
    from kb_core.concepts import HYSTERESIS
    from kb_core.consolidate import (CONCEPT_HOLD_DAYS, CONCEPT_REVIVE_DAYS,
                                     CONCEPT_STRIKES, RELABEL_OVERLAP)
    p = row["params"]
    assert (p["concept_warm_start"], p["concept_hysteresis"], p["concept_revive_days"],
            p["concept_label_reuse"], p["concept_relabel_overlap"],
            p["concept_hold_days"], p["concept_strikes"], p["relabel"]) == \
        (True, HYSTERESIS, CONCEPT_REVIVE_DAYS, True, RELABEL_OVERLAP,
         CONCEPT_HOLD_DAYS, CONCEPT_STRIKES, False)
    for key in ("concepts_revived", "labels_reused", "label_calls", "held_incoherent",
                "concept_strikes", "struck_out", "left_unlabeled", "partition_warm",
                "partition_kept",
                "subpartitions_kept", "subpartitions_replaced", "holds_written"):
        assert key in row["stats"]


def _scenario(kb):
    """Four passes with every mechanism off, as a trace of what each pass did."""
    notes = _seed(kb)
    trace = []

    def step(judge):
        r = run_once(kb, judge, min_memories=3, **OFF)
        names = sorted((c["name"], len(c["memory_ids"])) for c in kb.active_concepts())
        trace.append([r["communities"], r["kept"], r["created"], r["updated"],
                      r["retired"], r["discarded"], judge.total, names])
    step(Judge())
    ids = {c["name"]: c["id"] for c in kb.active_concepts()}
    step(Judge(incoherent={"Cedar"}))
    _kill(kb, notes["Birch"])
    step(Judge())
    _revive_notes(kb, notes["Birch"])
    step(Judge())
    trace.append(sorted(n for n, i in ids.items()
                        if any(c["id"] == i for c in kb.active_concepts())))
    with kb._pool.connection() as conn:
        trace.append(conn.execute("SELECT status, count(*) AS n FROM concepts "
                                  "GROUP BY status ORDER BY status").fetchall())
    return trace


# The trace of `_scenario` produced by the pass before the stability mechanisms existed.
PRE_CHANGE_TRACE = (
    '[[3, 3, 3, 0, 0, 0, 3, [["Alder project", 3], ["Birch project", 3], ["Cedar proj'
    'ect", 3]]], [3, 2, 0, 2, 1, 1, 3, [["Alder project", 3], ["Birch project", 3]]],'
    ' [2, 2, 1, 1, 1, 0, 2, [["Alder project", 3], ["Cedar project", 3]]], [3, 3, 1, '
    '2, 0, 0, 3, [["Alder project", 3], ["Birch project", 3], ["Cedar project", 3]]],'
    ' ["Alder project"], [{"status": "active", "n": 3}, {"status": "retired", "n": 2}'
    ']]')


def test_all_switches_off_reproduce_the_pre_change_pass(kb):
    assert json.loads(json.dumps(_scenario(kb), default=str)) == \
        json.loads(PRE_CHANGE_TRACE)


def test_a_retired_row_without_a_recorded_verdict_is_judged_on_revival(kb):
    """Rows retired before label bases were recorded may have been retired because the
    labeller turned against them: revival brings the id back but asks once."""
    notes = _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    birch = _row(kb, "Birch project")["id"]
    _kill(kb, notes["Birch"])
    run_once(kb, Judge(), min_memories=3)
    with kb._pool.connection() as conn:
        conn.execute("UPDATE concepts SET label_basis = NULL WHERE id = %s", (birch,))
    _revive_notes(kb, notes["Birch"])
    judge = Judge()
    r = run_once(kb, judge, min_memories=3)
    assert judge.calls == {"Birch": 1} and r["concepts_revived"] == 1
    assert _row(kb, "Birch project")["id"] == birch


def test_an_active_row_without_a_recorded_basis_reuses_its_label(kb):
    """The first pass after the migration: active concepts have no basis yet, so the
    overlap is measured against their stored members and the basis is recorded."""
    _seed(kb)
    run_once(kb, Judge(), min_memories=3)
    with kb._pool.connection() as conn:
        conn.execute("UPDATE concepts SET label_basis = NULL")
    judge = Judge()
    run_once(kb, judge, min_memories=3)
    assert judge.total == 0
    assert all(_row(kb, f"{n} project")["label_basis"] for n in NAMES)


# ---- schema and wiring ---------------------------------------------------------------------

def test_0059_adds_the_stability_state(kb):
    from kb_core.db import MIGRATIONS_DIR
    with kb._pool.connection() as conn, conn.transaction(force_rollback=True):
        cols = {r["column_name"]: (r["data_type"], r["is_nullable"], r["column_default"])
                for r in conn.execute(
                    "SELECT column_name, data_type, is_nullable, column_default "
                    "FROM information_schema.columns WHERE table_name = 'concepts' "
                    "AND column_name IN ('label_basis', 'incoherent_strikes')")}
        assert cols == {"label_basis": ("ARRAY", "YES", None),
                        "incoherent_strikes": ("integer", "NO", "0")}
        part = {r["column_name"] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'concept_partition'")}
        assert part == {"node_id", "cell", "subcell"}
        # Replayed on a schema without it, an existing concept keeps its row and gets
        # no basis and no strikes.
        conn.execute("DROP TABLE concept_partition")
        conn.execute("DROP INDEX concepts_retired_recent")
        conn.execute("ALTER TABLE concepts DROP COLUMN label_basis, "
                     "DROP COLUMN incoherent_strikes")
        cid = conn.execute("INSERT INTO concepts (name, status, retired_at) "
                           "VALUES ('Example', 'retired', now()) RETURNING id"
                           ).fetchone()["id"]
        conn.execute((MIGRATIONS_DIR / "0059_concept_stability.sql").read_text())
        row = conn.execute("SELECT name, status, label_basis, incoherent_strikes "
                           "FROM concepts WHERE id = %s", (cid,)).fetchone()
        assert (row["name"], row["status"], row["label_basis"],
                row["incoherent_strikes"]) == ("Example", "retired", None, 0)


def test_cli_threads_the_stability_flags_and_env(kb, monkeypatch):
    import sys

    import kb_core.consolidate_cli as cli
    from kb_core.concepts import HYSTERESIS
    from kb_core.consolidate import (CONCEPT_HOLD_DAYS, CONCEPT_REVIVE_DAYS,
                                     CONCEPT_STRIKES, RELABEL_OVERLAP)
    from tests.conftest import TEST_DATABASE_URL

    seen = {}

    def fake_run_once(got_kb, got_label, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return {"vertices": 0, "edges": 0, "communities": 0, "kept": 0, "discarded": 0,
                "hub_dropped": 0, "preview": [], "retire": []}

    monkeypatch.setattr(cli, "run_once", fake_run_once)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label"])
    cli.main()
    assert (seen["concept_warm_start"], seen["concept_hysteresis"],
            seen["concept_revive_days"], seen["concept_label_reuse"],
            seen["concept_relabel_overlap"], seen["concept_hold_days"],
            seen["concept_strikes"], seen["relabel"]) == \
        (True, HYSTERESIS, CONCEPT_REVIVE_DAYS, True, RELABEL_OVERLAP,
         CONCEPT_HOLD_DAYS, CONCEPT_STRIKES, False)

    monkeypatch.setattr(sys, "argv", [
        "kb-consolidate", "--no-label", "--cold-start", "--hysteresis", "0.01",
        "--revive-days", "0", "--no-label-reuse", "--relabel-overlap", "0.6",
        "--hold-days", "0", "--strikes", "1", "--relabel"])
    cli.main()
    assert (seen["concept_warm_start"], seen["concept_hysteresis"],
            seen["concept_revive_days"], seen["concept_label_reuse"],
            seen["concept_relabel_overlap"], seen["concept_hold_days"],
            seen["concept_strikes"], seen["relabel"]) == \
        (False, 0.01, 0.0, False, 0.6, 0.0, 1, True)

    for k, v in {"KB_CONSOLIDATE_WARM_START": "off", "KB_CONSOLIDATE_HYSTERESIS": "0.2",
                 "KB_CONSOLIDATE_REVIVE_DAYS": "7", "KB_CONSOLIDATE_LABEL_REUSE": "no",
                 "KB_CONSOLIDATE_RELABEL_OVERLAP": "0.9",
                 "KB_CONSOLIDATE_HOLD_DAYS": "3", "KB_CONSOLIDATE_STRIKES": "3"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label"])
    cli.main()
    assert (seen["concept_warm_start"], seen["concept_hysteresis"],
            seen["concept_revive_days"], seen["concept_label_reuse"],
            seen["concept_relabel_overlap"], seen["concept_hold_days"],
            seen["concept_strikes"], seen["relabel"]) == \
        (False, 0.2, 7.0, False, 0.9, 3.0, 3, False)


def test_daemon_threads_the_stability_env(monkeypatch, capsys):
    from kb_core.concepts import HYSTERESIS
    from kb_core.consolidate import (CONCEPT_HOLD_DAYS, CONCEPT_REVIVE_DAYS,
                                     CONCEPT_STRIKES, RELABEL_OVERLAP)
    from tests.test_consolidate_lobes import _daemon_once

    seen = _daemon_once(monkeypatch, {})
    assert (seen["concept_warm_start"], seen["concept_hysteresis"],
            seen["concept_revive_days"], seen["concept_label_reuse"],
            seen["concept_relabel_overlap"], seen["concept_hold_days"],
            seen["concept_strikes"]) == \
        (True, HYSTERESIS, CONCEPT_REVIVE_DAYS, True, RELABEL_OVERLAP,
         CONCEPT_HOLD_DAYS, CONCEPT_STRIKES)
    assert "relabel" not in seen                          # operator flag: CLI only
    out = capsys.readouterr().out
    assert (f"warm_start=True hysteresis={HYSTERESIS} "
            f"revive_days={CONCEPT_REVIVE_DAYS:g} label_reuse=True "
            f"relabel_overlap={RELABEL_OVERLAP} hold_days={CONCEPT_HOLD_DAYS:g} "
            f"strikes={CONCEPT_STRIKES} ") in out
    assert "[consolidated] stability revived=" in out

    seen = _daemon_once(monkeypatch, {
        "KB_CONSOLIDATE_WARM_START": "0", "KB_CONSOLIDATE_HYSTERESIS": "0.05",
        "KB_CONSOLIDATE_REVIVE_DAYS": "0", "KB_CONSOLIDATE_LABEL_REUSE": "false",
        "KB_CONSOLIDATE_RELABEL_OVERLAP": "0.75", "KB_CONSOLIDATE_HOLD_DAYS": "0",
        "KB_CONSOLIDATE_STRIKES": "1"})
    assert (seen["concept_warm_start"], seen["concept_hysteresis"],
            seen["concept_revive_days"], seen["concept_label_reuse"],
            seen["concept_relabel_overlap"], seen["concept_hold_days"],
            seen["concept_strikes"]) == (False, 0.05, 0.0, False, 0.75, 0.0, 1)


def test_held_verdicts_work_without_label_reuse(kb):
    _seed(kb)
    run_once(kb, Judge(incoherent={"Cedar"}), min_memories=3, concept_label_reuse=False)
    judge = Judge()
    r = run_once(kb, judge, min_memories=3, concept_label_reuse=False)
    assert "Cedar" not in judge.calls and r["held_incoherent"] == 1
    assert judge.calls == {"Alder": 1, "Birch": 1}           # reuse off: judged again
    forced = Judge()
    run_once(kb, forced, min_memories=3, relabel=True)
    assert forced.calls == {"Alder": 1, "Birch": 1, "Cedar": 1}


def test_a_kept_partition_keeps_the_cold_pass_keys():
    """With canonical numbering a warm pass that keeps a cold pass's partition names its
    communities exactly as the cold pass did (the lobe and layout steps order by key)."""
    g = _fixture_graph(3)
    cold = find_communities(g, split_cohesion=0.3, canonical=True)
    warm = find_communities(g, split_cohesion=0.3, previous=_prev(cold), hysteresis=10.0,
                            canonical=True)
    assert warm["stats"]["partition_kept"] is True
    assert _digest(warm["communities"]) == _digest(cold["communities"])
