"""Concept lobes inside the consolidation pass: written with the concepts, carried
across passes, fail-open, gated naming, and the concepts_view read path."""
import json
import math
import sys
import types

import pytest

from kb_core import engine as E
from kb_core.consolidate import run_once
from kb_core.domain import NodeRecord
from kb_core.entities import MENTIONS
from kb_core.lobes import HYSTERESIS, RECLUSTER_DRIFT, REVIVE_DAYS

# Invented corpus: three groups of concepts plus one concept that links to nothing.
GROUPS = {"north": ["Acorn", "Birch", "Cedar"],
          "south": ["Delta", "Ember", "Fjord"],
          "east": ["Grove", "Heath", "Inlet"]}
LONE = "Juniper"
ALL = [n for names in GROUPS.values() for n in names] + [LONE]
# A concept that arrives later in some tests; it belongs with the north group.
LATE = "Kestrel"
NAMES = ALL + [LATE]
GROUP_OF = {n: g for g, names in GROUPS.items() for n in names}
GROUP_OF[LONE] = "lone"
GROUP_OF[LATE] = "north"
AXIS = {"north": 0, "south": 1, "east": 2, "lone": 3}
LOBE_NAME = {"north": "Woodland work", "south": "Coastal trips", "east": "Field notes"}
# Hysteresis 0 and recluster drift 0: re-cluster every pass with the old tiny tolerance,
# the behaviour before the stabiliser. Tests marked with it must hold both ways.
LEGACY = {"lobe_hysteresis": 0.0, "lobe_recluster_drift": 0.0}
BOTH = pytest.mark.parametrize("opts", [{}, LEGACY], ids=["default", "legacy"])


def _vec(parts):
    v = [0.0] * 1024
    for i, w in parts:
        v[i] += w
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _seed(kb, names=ALL):
    """Each concept: 3 memories glued by 2 entities; memory vectors are orthogonal per
    concept (no memory link crosses a concept), so lobes come from the label layer."""
    for name in names:
        i = NAMES.index(name)
        ents = [kb.upsert_entity(f"{name}{s}", categories=["tool"]) for s in ("Repo", "Person")]
        for j in range(3):
            m = kb.upsert(NodeRecord(source="agent", external_id=f"{name}{j}", type="note",
                                     content=f"note about {name}Repo",
                                     slug=f"{name.lower()}{j}", title=f"{name}{j}"))
            kb.set_embedding(m.id, _vec([(10 + i, 1.0), (100 + 3 * i + j, 0.05)]),
                             embedded_hash=f"h{name}{j}")
            for e in ents:
                kb.link_entity(m.id, e.node.id, MENTIONS, weight=0.9)


class LobeClient:
    """Labels a concept by its seeded entity, a lobe by the group of its concepts, and
    embeds a concept label on its group's axis. Counts both kinds of call."""
    def __init__(self, fail_lobes=False):
        self.fail_lobes = fail_lobes
        self.concept_calls = 0
        self.lobe_calls = 0

    def complete(self, system_prompt, user_prompt, *, schema=None):
        if "What area" in user_prompt:
            self.lobe_calls += 1
            if self.fail_lobes:
                raise RuntimeError("lobe labeller down")
            group = next(GROUP_OF[n] for n in ALL if f"- {n} project" in user_prompt)
            return json.dumps({"name": LOBE_NAME[group], "description": f"{group} things"})
        self.concept_calls += 1
        name = next(n for n in NAMES if f"{n}Repo" in user_prompt)
        return json.dumps({"coherent": True, "name": f"{name} project", "kind": "project",
                           "description": "seeded"})

    def embed(self, texts):
        out = []
        for t in texts:
            # A concept label ("Acorn project") or a placeholder ("AcornRepo / ...").
            name = next(n for n in NAMES if t.startswith(n))
            out.append(_vec([(AXIS[GROUP_OF[name]], 1.0), (50 + NAMES.index(name), 0.3)]))
        return out


def _lobes(kb, status="active"):
    with kb._pool.connection() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM concept_lobes WHERE status = %s ORDER BY position",
            (status,)).fetchall()]


def _concept_lobes(kb):
    with kb._pool.connection() as conn:
        rows = conn.execute("SELECT name, lobe_id FROM concepts WHERE status = 'active'"
                            ).fetchall()
    return {r["name"]: r["lobe_id"] for r in rows}


def _run_row(kb, run_id):
    with kb._pool.connection() as conn:
        return conn.execute("SELECT status, params, stats FROM concept_runs WHERE id = %s",
                            (run_id,)).fetchone()


def test_lobes_are_written_with_the_concepts(kb):
    _seed(kb)
    client = LobeClient()
    r = run_once(kb, client, min_memories=3)
    assert r["kept"] == 10 and r["lobes"] == 3 and r["lobes_new"] == 3
    assert r["lobe_error"] is None and r["lobes_retired"] == 0
    assert r["lobes_rejected"] == 0 and r["concepts_unassigned"] == 1    # the lone one
    assert client.lobe_calls == 3

    lobes = _lobes(kb)
    assert sorted(x["name"] for x in lobes) == sorted(LOBE_NAME.values())
    assert [x["position"] for x in lobes] == [0, 1, 2]
    assert sorted(x["color_index"] for x in lobes) == [0, 1, 2]
    assert all(x["name_source"] == "llm" and x["last_run_id"] == r["run_id"]
               for x in lobes)
    assert all(x["concept_count"] == 3 and x["member_count"] == 9 for x in lobes)

    by_id = {x["id"]: x["name"] for x in lobes}
    assigned = _concept_lobes(kb)
    for name in ALL[:-1]:
        assert by_id[assigned[f"{name} project"]] == LOBE_NAME[GROUP_OF[name]]
    assert assigned[f"{LONE} project"] is None          # linked to nothing: no lobe

    row = _run_row(kb, r["run_id"])
    assert row["status"] == "done"
    assert row["stats"]["lobes"] == 3 and row["stats"]["lobe_error"] is None
    assert row["stats"]["lobes_rejected"] == 0
    assert row["stats"]["concepts_unassigned"] == 1
    assert row["params"]["lobes"] is True
    assert row["params"]["lobe_resolution"] == 3.0
    assert row["params"]["lobe_min_cohesion"] == 0.12
    assert row["params"]["lobe_label_share"] == 0.40
    assert row["params"]["lobe_label_k"] == 3
    assert row["params"]["lobe_match_overlap"] == 0.3
    assert row["params"]["lobe_warm_start"] is True
    assert row["params"]["lobe_hysteresis"] == HYSTERESIS
    assert row["params"]["lobe_recluster_drift"] == RECLUSTER_DRIFT
    assert row["params"]["lobe_revive_days"] == REVIVE_DAYS
    assert row["params"]["lobe_recluster"] is False
    # A first pass has nothing to keep: it clusters from scratch.
    assert row["stats"]["lobe_reclustered"] is True and row["stats"]["lobes_placed"] == 0
    assert row["stats"]["lobes_revived"] == 0


@BOTH
def test_an_unchanged_second_pass_carries_everything_and_names_nothing(kb, opts):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3, **opts)
    before = _lobes(kb)
    assigned_before = _concept_lobes(kb)

    second = LobeClient()
    r = run_once(kb, second, min_memories=3, **opts)
    assert r["lobe_reclustered"] is (opts == LEGACY)

    assert second.lobe_calls == 0                      # carried 'llm' names cost nothing
    assert r["lobes"] == 3 and r["lobes_new"] == 0 and r["lobes_retired"] == 0
    after = _lobes(kb)
    keep = ("id", "name", "description", "name_source", "position", "color_index",
            "first_seen_at", "concept_count", "member_count")
    assert [{k: x[k] for k in keep} for x in after] == \
        [{k: x[k] for k in keep} for x in before]
    assert _concept_lobes(kb) == assigned_before


@BOTH
def test_a_lobe_retires_when_its_concepts_go(kb, opts):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3, **opts)
    east = {x["name"]: x["id"] for x in _lobes(kb)}[LOBE_NAME["east"]]
    with kb._pool.connection() as conn:
        conn.execute("DELETE FROM nodes WHERE title = ANY(%s)",
                     ([f"{n}{j}" for n in GROUPS["east"] for j in range(3)],))

    client = LobeClient()
    r = run_once(kb, client, min_memories=3, **opts)

    assert r["lobes"] == 2 and r["lobes_retired"] == 1 and r["lobes_new"] == 0
    assert client.lobe_calls == 0
    assert {x["name"] for x in _lobes(kb)} == {LOBE_NAME["north"], LOBE_NAME["south"]}
    assert [x["position"] for x in _lobes(kb)] == [0, 1]       # dense again
    retired = _lobes(kb, "retired")
    assert [x["id"] for x in retired] == [east] and retired[0]["retired_at"] is not None


class GroveOnItsOwn(LobeClient):
    """Embeds Grove (east) on an axis nothing else uses: it keeps no label link at all."""
    def embed(self, texts):
        out = super().embed(texts)
        return [_vec([(500, 1.0)]) if t.startswith("Grove") else v
                for t, v in zip(texts, out)]


class EastPulledApart(LobeClient):
    """Embeds Grove halfway between the east and north axes and Heath halfway between
    east and south: what is left of the east group (Grove with Inlet) keeps only a fifth
    of its link weight inside, while north and south keep more than half of theirs."""
    MIXED = {"Grove": "north", "Heath": "south"}

    def embed(self, texts):
        out = super().embed(texts)
        for i, t in enumerate(texts):
            for name, other in self.MIXED.items():
                if t.startswith(name):
                    out[i] = _vec([(AXIS["east"], 1.0), (AXIS[other], 1.0)])
        return out


@BOTH
def test_a_concept_that_loses_its_lobe_is_written_without_one(kb, opts):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3, **opts)
    east = {x["name"]: x["id"] for x in _lobes(kb)}[LOBE_NAME["east"]]
    assert _concept_lobes(kb)["Grove project"] == east

    # Label reuse off: this pass changes a concept's vector without changing its label,
    # which only re-embedding every kept concept (reuse off) reproduces.
    r = run_once(kb, GroveOnItsOwn(), min_memories=3, concept_label_reuse=False, **opts)

    assigned = _concept_lobes(kb)
    assert assigned["Grove project"] is None                  # had one, now NULL
    assert assigned["Heath project"] == assigned["Inlet project"] == east   # carried
    assert r["lobes"] == 3 and r["lobes_new"] == 0 and r["lobes_retired"] == 0
    assert r["concepts_unassigned"] == 2 and r["lobes_rejected"] == 0
    assert {x["name"]: x["concept_count"] for x in _lobes(kb)}[LOBE_NAME["east"]] == 2
    stats = _run_row(kb, r["run_id"])["stats"]
    assert stats["concepts_unassigned"] == 2 and stats["lobes_rejected"] == 0


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy", "default"])
def test_a_lobe_the_gate_rejects_is_retired_and_its_concepts_cleared(kb, legacy):
    """Legacy (hysteresis 0, drift 0) re-clusters every pass, as before; the default
    keeps the previous lobes (nothing drifted) and gates them, with the same outcome."""
    opts = LEGACY if legacy else {}
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3, **opts)
    before = {x["name"]: x["id"] for x in _lobes(kb)}

    # The default gate keeps the weakened east remnant (and carries the east lobe) ...
    # Label reuse off: these passes move vectors without changing labels (see above).
    opts = {**opts, "concept_label_reuse": False}
    kept = run_once(kb, EastPulledApart(), min_memories=3, apply=False, **opts)
    assert kept["lobes_rejected"] == 0 and len(kept["lobes"]) == 3
    assert any(g["carried"] and g["name"] == LOBE_NAME["east"] for g in kept["lobes"])

    # ... a stricter one rejects it: the east lobe retires, its concepts lose theirs.
    r = run_once(kb, EastPulledApart(), min_memories=3, lobe_min_cohesion=0.3, **opts)

    assert r["lobe_reclustered"] is legacy
    assert r["lobes"] == 2 and r["lobes_rejected"] == 1 and r["lobes_retired"] == 1
    assert r["lobes_new"] == 0
    assigned = _concept_lobes(kb)
    for name in ("Grove", "Heath", "Inlet", LONE):
        assert assigned[f"{name} project"] is None
    assert r["concepts_unassigned"] == 4
    assert before[LOBE_NAME["east"]] not in {x["id"] for x in _lobes(kb)}
    assert [x["position"] for x in _lobes(kb)] == [0, 1]       # dense
    unassigned = sum(1 for v in assigned.values() if v is None)
    assert r["concepts_unassigned"] == unassigned
    row = _run_row(kb, r["run_id"])
    assert row["params"]["lobe_min_cohesion"] == 0.3
    assert row["stats"]["lobes_rejected"] == r["lobes_rejected"]
    assert row["stats"]["concepts_unassigned"] == unassigned

    # Unchanged input, warm start from that result: the same lobes, the same
    # lobe-less concepts, and nothing new to name.
    again = EastPulledApart()
    r2 = run_once(kb, again, min_memories=3, lobe_min_cohesion=0.3, **opts)
    assert _concept_lobes(kb) == assigned
    assert r2["lobes_new"] == 0 and r2["lobes_retired"] == 0
    # A re-cluster sees the rejected candidate again; the incremental path, which
    # builds no candidates, rejects nothing (east's concepts are already lobe-less).
    assert r2["lobes_rejected"] == (1 if legacy else 0)
    assert r2["concepts_unassigned"] == 4
    assert again.lobe_calls == 0


def test_too_few_concepts_retire_every_lobe_and_clear_assignments(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    with kb._pool.connection() as conn:
        conn.execute("DELETE FROM nodes WHERE title = ANY(%s)",
                     ([f"{n}{j}" for n in ALL[2:] for j in range(3)],))
    r = run_once(kb, LobeClient(), min_memories=3)
    assert r["kept"] == 2 and r["lobes"] == 0 and r["lobes_retired"] == 3
    assert _lobes(kb) == []
    assert set(_concept_lobes(kb).values()) == {None}


def test_no_lobes_leaves_the_lobe_tables_empty(kb):
    _seed(kb)
    client = LobeClient()
    r = run_once(kb, client, min_memories=3, lobes=False)
    assert client.lobe_calls == 0
    assert _lobes(kb) == [] and _lobes(kb, "retired") == []
    assert set(_concept_lobes(kb).values()) == {None}
    assert not any(k.startswith("lobe") for k in r)
    row = _run_row(kb, r["run_id"])
    assert not any(k.startswith("lobe") for k in row["stats"])
    assert row["params"]["lobes"] is False


def test_lobes_off_leaves_existing_lobes_and_assignments_alone(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    before, assigned = _lobes(kb), _concept_lobes(kb)
    run_once(kb, LobeClient(), min_memories=3, lobes=False)
    assert _lobes(kb) == before
    assert _concept_lobes(kb) == assigned


def test_an_error_in_the_lobe_step_still_commits_the_concepts(kb, monkeypatch):
    import kb_core.consolidate as consolidate

    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    before, assigned = _lobes(kb), _concept_lobes(kb)

    def boom(*a, **k):
        raise RuntimeError("lobe boom")

    monkeypatch.setattr(consolidate, "detect_lobes", boom)
    r = run_once(kb, LobeClient(), min_memories=3)

    assert r["kept"] == 10 and "lobe boom" in r["lobe_error"]
    assert r["lobes"] is None
    row = _run_row(kb, r["run_id"])
    assert row["status"] == "done" and "lobe boom" in row["stats"]["lobe_error"]
    assert len(kb.active_concepts()) == 10
    assert _lobes(kb) == before                       # lobe tables untouched
    assert _concept_lobes(kb) == assigned             # concepts keep their lobe


def test_an_error_writing_lobes_rolls_back_only_the_lobes(kb, monkeypatch):
    from kb_core.knowledge_base import KnowledgeBase

    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    before, assigned = _lobes(kb), _concept_lobes(kb)

    def bad_write(self, conn, *a, **k):
        conn.execute("UPDATE concept_lobes SET name = 'half written'")
        raise RuntimeError("lobe write boom")

    monkeypatch.setattr(KnowledgeBase, "_apply_lobes", bad_write)
    r = run_once(kb, LobeClient(), min_memories=3)

    assert "lobe write boom" in r["lobe_error"] and r["lobes"] is None
    row = _run_row(kb, r["run_id"])
    assert row["status"] == "done" and "lobe write boom" in row["stats"]["lobe_error"]
    assert row["stats"]["lobe_reclustered"] is None and row["stats"]["lobe_drift"] is None
    assert len(kb.active_concepts()) == 10
    assert all(c["last_run_id"] == r["run_id"] for c in _concept_rows(kb))
    assert _lobes(kb) == before and _concept_lobes(kb) == assigned


def _concept_rows(kb):
    with kb._pool.connection() as conn:
        return conn.execute("SELECT * FROM concepts WHERE status = 'active'").fetchall()


def test_an_error_in_a_first_pass_writes_concepts_without_lobes(kb, monkeypatch):
    import kb_core.consolidate as consolidate

    _seed(kb)
    monkeypatch.setattr(consolidate, "detect_lobes",
                        lambda *a, **k: (_ for _ in ()).throw(KeyError("no such key")))
    r = run_once(kb, LobeClient(), min_memories=3)
    assert r["created"] == 10 and "KeyError" in r["lobe_error"]
    assert _lobes(kb) == []


def test_preview_writes_nothing_and_shows_the_lobes(kb):
    _seed(kb)
    client = LobeClient()
    r = run_once(kb, client, min_memories=3, apply=False)
    assert "run_id" not in r
    block = r["lobes"]
    assert [g["position"] for g in sorted(block, key=lambda g: g["position"])] == [0, 1, 2]
    assert {g["name"] for g in block} == set(LOBE_NAME.values())
    assert all(not g["carried"] and len(g["concepts"]) == 3 for g in block)
    assert r["lobes_new"] == 3
    with kb._pool.connection() as conn:
        for table in ("concept_runs", "concepts", "concept_lobes"):
            assert conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"] == 0


def test_preview_after_a_pass_marks_carried_lobes(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    client = LobeClient()
    r = run_once(kb, client, min_memories=3, apply=False)
    assert all(g["carried"] for g in r["lobes"]) and client.lobe_calls == 0


def test_failed_naming_falls_back_and_heals_on_the_next_pass(kb):
    _seed(kb)
    broken = LobeClient(fail_lobes=True)
    r = run_once(kb, broken, min_memories=3)
    assert broken.lobe_calls == 3 and r["lobe_label_failures"] == 3
    assert "lobe labeller down" in r["lobe_label_error"]
    lobes = _lobes(kb)
    assert all(x["name_source"] == "fallback" and x["description"] is None
               for x in lobes)
    assert all(" · " in x["name"] and x["name"].endswith("project") for x in lobes)

    healed = LobeClient()
    r = run_once(kb, healed, min_memories=3)
    assert healed.lobe_calls == 3 and r["lobe_label_failures"] == 0
    assert r["lobes_new"] == 0                        # same ids, now properly named
    assert {x["name"] for x in _lobes(kb)} == set(LOBE_NAME.values())
    assert [x["id"] for x in _lobes(kb)] == [x["id"] for x in lobes]


def test_a_bad_area_reply_falls_back_and_is_recorded(kb):
    """A reply that is not JSON is a failed call like any other (the placeholder name),
    and an applied pass records each one as a `reply_malformed` row."""
    class NotJsonAreas(LobeClient):
        def complete(self, system_prompt, user_prompt, *, schema=None):
            if "What area" in user_prompt:
                self.lobe_calls += 1
                return "not json"
            return super().complete(system_prompt, user_prompt, schema=schema)

    _seed(kb)
    r = run_once(kb, NotJsonAreas(), min_memories=3)
    lobes = _lobes(kb)
    assert lobes and all(x["name_source"] == "fallback" for x in lobes)
    stored = _run_row(kb, r["run_id"])["stats"]
    assert stored["lobe_label_failures"] >= 1
    rows = [x for x in kb.ingest_log(event="reply_malformed", limit=500)
            if x["detail"]["call"] == "lobe_label"]
    assert len(rows) == stored["lobe_label_failures"]


def test_no_label_client_uses_fallback_names(kb):
    _seed(kb)
    r = run_once(kb, None, embedding_client=LobeClient(), min_memories=3)
    assert r["lobes"] == 3 and r["lobe_label_failures"] == 0
    assert all(x["name_source"] == "fallback" for x in _lobes(kb))


def test_a_provider_outage_while_naming_aborts_the_pass(kb):
    from kb_core.ingest.inference import ProviderUnavailable

    class Outage(LobeClient):
        def complete(self, system_prompt, user_prompt, *, schema=None):
            if "What area" in user_prompt:
                raise ProviderUnavailable("agent offline", provider="agent")
            return super().complete(system_prompt, user_prompt, schema=schema)

    _seed(kb)
    with pytest.raises(ProviderUnavailable):
        run_once(kb, Outage(), min_memories=3)
    assert kb.provider_paused("agent") is not None
    assert kb.active_concepts() == [] and _lobes(kb) == []
    with kb._pool.connection() as conn:
        assert [r["status"] for r in conn.execute("SELECT status FROM concept_runs")] == \
            ["failed"]


def test_cold_start_flag_is_recorded_and_still_carries_ids(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    ids = [x["id"] for x in _lobes(kb)]
    r = run_once(kb, LobeClient(), min_memories=3, lobe_warm_start=False)
    assert _run_row(kb, r["run_id"])["params"]["lobe_warm_start"] is False
    assert [x["id"] for x in _lobes(kb)] == ids


def test_a_carried_concept_without_a_fresh_vector_uses_its_stored_one(kb):
    """Second pass with no embedding client at all: concept vectors come from the
    stored ones of the concepts they carry, so the label layer still finds the groups."""
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    ids = {x["id"] for x in _lobes(kb)}

    class NoEmbed(LobeClient):
        def embed(self, texts):
            raise RuntimeError("embedder down")

    r = run_once(kb, NoEmbed(), min_memories=3, concept_label_reuse=False)
    assert r["embed_failures"] == 10 and r["lobe_error"] is None
    assert {x["id"] for x in _lobes(kb)} == ids
    # With label reuse (the default) an unchanged label is not embedded again at all:
    # the stored vectors are used directly.
    r = run_once(kb, NoEmbed(), min_memories=3)
    assert r["embed_failures"] == 0 and r["labels_reused"] == 10
    assert {x["id"] for x in _lobes(kb)} == ids


def test_sub_concepts_take_their_parents_lobe():
    """The plan, on a stub KB: a level-1 child inherits its parent's lobe. An orphan
    child (its parent dropped this pass, e.g. dismissed) is clustered as the root that
    apply_concept_run makes it, in the same pass, so it joins the lobe its links
    point to instead of staying lobe-less for as long as the parent stays dropped."""
    from kb_core.concepts import MEMORY, build_graph
    from kb_core.consolidate import _plan_lobes

    keys = ["c0", "c1", "c2", "c3"]
    knn = [{"src": f"{k}-m{i}", "dst": f"{k}-m{j}", "sim": 1.0}
           for k in keys for i in range(3) for j in range(i + 1, 3)]
    knn += [{"src": "c0-m0", "dst": "c1-m0", "sim": 0.9},
            {"src": "c2-m0", "dst": "c3-m0", "sim": 0.9}]
    # The orphan's own memories, linked into c2's.
    knn += [{"src": f"c9-m{i}", "dst": f"c9-m{j}", "sim": 1.0}
            for i in range(3) for j in range(i + 1, 3)]
    knn += [{"src": "c9-m0", "dst": "c2-m1", "sim": 0.9}]
    graph = build_graph([], knn)

    def up(key, level=0, parent=None):
        root = key.split(".")[0]
        return {"key": key, "prev_id": None, "parent_key": parent, "level": level,
                "name": f"{key} name", "kind": "topic", "description": "",
                "members": [(f"{root}-m{i}", MEMORY, 1.0) for i in range(3)],
                "embedding": None}

    # c5 links to nothing, so it has no lobe, and neither has its child.
    upserts = [up(k) for k in keys] + [up("c5"), up("c0.0", 1, "c0"), up("c9.0", 1, "c9"),
                                       up("c5.0", 1, "c5")]
    stub = types.SimpleNamespace(
        previous_lobes=lambda **kw: {"lobes": [], "concept_lobes": {}},
        concept_embeddings=lambda ids: {})
    params = {"lobe_warm_start": True, "lobe_label_share": 0.4, "lobe_label_k": 3,
              "lobe_resolution": 1.25, "lobe_min_cohesion": 0.12,
              "lobe_match_overlap": 0.3}
    plan = _plan_lobes(stub, None, graph, upserts, params, system=None, errors=[])
    cr = plan["concept_lobe"]
    assert cr["c0"] == cr["c1"] != cr["c2"] == cr["c3"]
    assert cr["c0.0"] == cr["c0"]
    assert cr["c9.0"] == cr["c2"]
    assert "c5" not in cr and "c5.0" not in cr
    assert plan["stats"]["lobes"] == 2
    # The split of link weight across lobes: every concept with a link into a lobe has
    # one, a child has its parent's, and here no link crosses, so each is all its own.
    ca = plan["concept_affinity"]
    assert set(ca) == set(cr)
    assert all(ca[k] == {cr[k]: 1.0} for k in cr)
    assert ca["c0.0"] == ca["c0"] and ca["c0.0"] is not ca["c0"]
    assert {p["key"]: p["links"] for p in plan["lobes"]} == {cr["c0"]: {}, cr["c2"]: {}}
    assert plan["stats"]["concepts_unassigned"] == 1           # top level only: c5
    assert any("c9.0 name" in p["concepts"] for p in plan["preview"])


def test_the_plan_retires_a_previous_lobe_whose_concepts_the_gate_rejects():
    """The plan on a stub KB, warm-started from a previous lobe that held a pair the
    gate now rejects: the pair starts in that lobe, comes back lobe-less, and the
    lobe is retired. Nothing in the plan assumes every concept has a lobe."""
    from kb_core.consolidate import _plan_lobes
    from tests.test_lobes import _concepts, _fixture, _many

    sizes, cross, labels = _many(3)
    graph, comms = _fixture(_concepts(sizes), cross)
    weak = ["c19", "c22"]          # a pair an open gate keeps, cohesion under 0.12
    upserts = [{"key": c["key"], "prev_id": f"old-{c['key']}", "parent_key": None,
                "level": 0, "name": f"{c['key']} name", "kind": "topic",
                "description": "", "members": c["members"],
                "embedding": labels[c["key"]]} for c in comms]
    weak_memories = [m for c in comms if c["key"] in weak for m, _, _ in c["members"]]
    stub = types.SimpleNamespace(
        previous_lobes=lambda **kw: {
            "lobes": [{"id": "old-lobe", "name": "Old pair", "description": None,
                         "name_source": "llm", "position": 0, "color_index": 4,
                         "memory_ids": weak_memories}],
            "concept_lobes": {f"old-{k}": "old-lobe" for k in weak}},
        concept_embeddings=lambda ids: {})
    params = {"lobe_warm_start": True, "lobe_label_share": 0.4, "lobe_label_k": 3,
              "lobe_resolution": 3.0, "lobe_min_cohesion": 0.12,
              "lobe_match_overlap": 0.3}
    open_plan = _plan_lobes(stub, None, graph, upserts,
                              dict(params, lobe_min_cohesion=0.0), system=None,
                              errors=[])
    assert open_plan["concept_lobe"]["c19"] == open_plan["concept_lobe"]["c22"]

    plan = _plan_lobes(stub, None, graph, upserts, params, system=None, errors=[])
    cr = plan["concept_lobe"]
    assert "c19" not in cr and "c22" not in cr
    st = plan["stats"]
    assert st["lobes_rejected"] >= 1 and st["lobes_retired"] == 1
    assert st["concepts_unassigned"] == len(upserts) - len(cr)
    assert all(p["prev_id"] is None for p in plan["lobes"])
    assert sorted(p["position"] for p in plan["lobes"]) == list(range(st["lobes"]))


# ---- read path ------------------------------------------------------------------------

def test_concepts_view_carries_lobes_and_each_concepts_lobe(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    view = kb.concepts_view()
    lobes = view["lobes"]
    assert [x["position"] for x in lobes] == [0, 1, 2]
    assert set(lobes[0]) == {"id", "name", "description", "position", "color_index",
                               "concept_count", "member_count", "links"}
    assert all(isinstance(x["id"], str) for x in lobes)
    ids = {x["id"] for x in lobes}
    by_name = {c["name"]: c for c in view["concepts"]}
    assert by_name[f"{LONE} project"]["lobe_id"] is None
    for name in ALL[:-1]:
        assert by_name[f"{name} project"]["lobe_id"] in ids


def test_concepts_view_with_no_lobes_is_additive(kb):
    _seed(kb, ALL[:2])
    run_once(kb, LobeClient(), min_memories=3)
    view = kb.concepts_view(activity_days=7)
    assert view["lobes"] == []
    assert all(c["lobe_id"] is None and "activity" in c for c in view["concepts"])
    assert all(c["lobe_affinity"] is None for c in view["concepts"])


class BridgedClient(LobeClient):
    """LobeClient whose concept labels also share one weak common axis, so every concept
    has a faint label link to concepts outside its group, the lone one included."""
    def embed(self, texts):
        out = []
        for t in texts:
            name = next(n for n in NAMES if t.startswith(n))
            out.append(_vec([(AXIS[GROUP_OF[name]], 1.0), (50 + NAMES.index(name), 0.3),
                             (9, 0.3)]))
        return out


def _affinity_rows(kb):
    with kb._pool.connection() as conn:
        rows = conn.execute("SELECT name, lobe_id, lobe_affinity FROM concepts "
                            "WHERE status = 'active'").fetchall()
    return {r["name"]: r for r in rows}


def test_a_pass_writes_each_concepts_affinity_and_each_lobes_links(kb):
    """The columns, as stored: shares keyed by lobe id summing to 1; links keyed by lobe
    id, symmetric between the two rows. No link crosses a group in this corpus."""
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    lobes = _lobes(kb)
    rows = _affinity_rows(kb)
    assert rows[f"{LONE} project"]["lobe_affinity"] is None      # linked to nothing
    for name in ALL[:-1]:
        r = rows[f"{name} project"]
        assert r["lobe_affinity"] == {str(r["lobe_id"]): 1.0}
    assert len(lobes) == 3 and all(x["links"] == {} for x in lobes)


def test_links_that_cross_lobes_show_in_the_affinity_and_the_lobe_links(kb):
    _seed(kb)
    r = run_once(kb, BridgedClient(), min_memories=3)
    assert r["lobes"] == 3 and r["concepts_unassigned"] == 1
    lobes = _lobes(kb)
    ids = {str(x["id"]) for x in lobes}
    rows = _affinity_rows(kb)
    crossing = 0
    for name in ALL[:-1]:
        row = rows[f"{name} project"]
        shares = row["lobe_affinity"]
        assert set(shares) <= ids and str(row["lobe_id"]) in shares
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-5)
        assert max(shares, key=shares.get) == str(row["lobe_id"])
        crossing += len(shares) > 1
    assert crossing > 0
    # The lone concept has no lobe, yet its faint links into the lobes are a split too.
    lone = rows[f"{LONE} project"]
    assert lone["lobe_id"] is None and set(lone["lobe_affinity"]) <= ids
    assert sum(lone["lobe_affinity"].values()) == pytest.approx(1.0, abs=1e-5)
    by_id = {str(x["id"]): x["links"] for x in lobes}
    assert any(by_id.values())
    for a, links in by_id.items():
        assert a not in links and set(links) <= ids
        for b, w in links.items():
            assert w > 0 and by_id[b][a] == w
    # An unchanged second pass rewrites the same values (to the precision of the stored
    # label vectors it now reads back).
    run_once(kb, BridgedClient(), min_memories=3)
    again = _affinity_rows(kb)
    for name, row in rows.items():
        assert again[name]["lobe_affinity"] == pytest.approx(row["lobe_affinity"], abs=1e-5)
    for x in _lobes(kb):
        assert x["links"] == pytest.approx(by_id[str(x["id"])], abs=1e-6)


def test_the_stored_affinity_matches_the_pure_functions(kb):
    """What a pass stores is lobe_affinity / lobe_links over the pass's own weights."""
    import kb_core.consolidate as consolidate
    from kb_core.lobes import lobe_affinity, lobe_links

    seen = {}
    real = consolidate.detect_lobes

    def spy(*a, **k):
        seen["found"] = real(*a, **k)
        return seen["found"]

    _seed(kb)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(consolidate, "detect_lobes", spy)
        r = run_once(kb, BridgedClient(), min_memories=3)
    assert r["lobe_error"] is None
    found = seen["found"]
    lobe_of = {k: x["key"] for x in found["lobes"] for k in x["concepts"]}
    want = lobe_affinity(found["weights"], lobe_of)
    # Concept keys and lobe keys are run-local, so compare the rows as sets of shares.
    stored = sorted(sorted(v["lobe_affinity"].values())
                    for v in _affinity_rows(kb).values() if v["lobe_affinity"])
    assert stored and stored == sorted(sorted(v.values()) for v in want.values())
    pair_weights = sorted(w for row in lobe_links(found["weights"], lobe_of).values()
                          for w in row.values())
    assert pair_weights == sorted(w for x in _lobes(kb) for w in x["links"].values())


def test_a_plan_is_stored_under_the_lobe_ids_its_keys_became(kb):
    """Which lobe each share and each link is filed under, exactly: the plan speaks in
    run-local keys, the columns in lobe ids. A sub-concept's row is written like any
    other, and the view serves it equal to its parent's."""
    def up(key, name, parent=None):
        m = kb.upsert(NodeRecord(source="agent", external_id=f"plan-{key}", type="note",
                                 content=f"note for {name}", slug=f"plan_{key.replace('.', '_')}",
                                 title=name))
        return {"key": key, "prev_id": None, "parent_key": parent,
                "level": 1 if parent else 0, "name": name, "kind": "project",
                "description": "", "members": [(str(m.id), "memory", 1.0)],
                "embedding": None}

    def lobe(key, name, position, links):
        return {"key": key, "prev_id": None, "name": name, "description": "",
                "name_source": "fallback", "position": position, "color_index": position,
                "links": links}

    split = {"k-north": 0.6, "k-south": 0.3, "k-east": 0.1}
    plan = {
        "lobes": [lobe("k-north", "North", 0, {"k-south": 0.5, "k-east": 0.125}),
                  lobe("k-south", "South", 1, {"k-north": 0.5}),
                  lobe("k-east", "East", 2, {"k-north": 0.125})],
        "concept_lobe": {"a": "k-north", "a.0": "k-north", "b": "k-south", "c": "k-east"},
        "concept_affinity": {"a": split, "a.0": dict(split),
                             "b": {"k-south": 0.9, "k-north": 0.1}, "c": {"k-east": 1.0}},
    }
    run = kb.begin_concept_run({})
    res = kb.apply_concept_run(
        run, [up("a", "Alpha project"), up("b", "Beta project"), up("c", "Gamma project"),
              up("a.0", "Alpha part", parent="a")], [], lobes=plan)
    kb.finish_concept_run(run, status="done", stats={})
    assert res.get("lobe_error") is None
    lobes = {x["name"]: x for x in _lobes(kb)}
    north, south, east = (str(lobes[n]["id"]) for n in ("North", "South", "East"))
    rows = _affinity_rows(kb)
    want = {north: 0.6, south: 0.3, east: 0.1}
    assert rows["Alpha project"]["lobe_affinity"] == want
    assert rows["Alpha part"]["lobe_affinity"] == want
    assert str(rows["Alpha part"]["lobe_id"]) == north
    assert rows["Beta project"]["lobe_affinity"] == {south: 0.9, north: 0.1}
    assert rows["Gamma project"]["lobe_affinity"] == {east: 1.0}
    assert lobes["North"]["links"] == {south: 0.5, east: 0.125}
    assert lobes["South"]["links"] == {north: 0.5}
    assert lobes["East"]["links"] == {north: 0.125}
    view = kb.concepts_view()
    by_name = {c["name"]: c for c in view["concepts"]}
    assert by_name["Alpha part"]["parent_id"] == by_name["Alpha project"]["id"]
    assert by_name["Alpha part"]["lobe_affinity"] == by_name["Alpha project"]["lobe_affinity"] == want
    assert {x["name"]: x["links"] for x in view["lobes"]} == {
        "North": {south: 0.5, east: 0.125}, "South": {north: 0.5}, "East": {north: 0.125}}


def test_concepts_view_serves_affinity_and_lobe_links(kb):
    _seed(kb)
    run_once(kb, BridgedClient(), min_memories=3)
    view = kb.concepts_view()
    ids = {x["id"] for x in view["lobes"]}
    by_name = {c["name"]: c for c in view["concepts"]}
    lone = by_name[f"{LONE} project"]
    assert lone["lobe_id"] is None and set(lone["lobe_affinity"]) <= ids
    for name in ALL[:-1]:
        c = by_name[f"{name} project"]
        assert set(c["lobe_affinity"]) <= ids and c["lobe_id"] in c["lobe_affinity"]
        assert sum(c["lobe_affinity"].values()) == pytest.approx(1.0, abs=1e-5)
    links = {x["id"]: x["links"] for x in view["lobes"]}
    for a, row in links.items():
        assert a not in row and set(row) <= ids
        assert all(links[b][a] == w for b, w in row.items())
    assert any(links.values())


def test_concepts_view_before_any_pass_wrote_affinity_serves_none_and_empty(kb):
    """A database migrated but not yet consolidated again: the columns hold their
    defaults, and the view serves null and {} instead of failing."""
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    with kb._pool.connection() as conn:
        conn.execute("UPDATE concepts SET lobe_affinity = DEFAULT")
        conn.execute("UPDATE concept_lobes SET links = DEFAULT")
    view = kb.concepts_view()
    assert len(view["lobes"]) == 3 and all(x["links"] == {} for x in view["lobes"])
    assert all(c["lobe_affinity"] is None for c in view["concepts"])
    assert any(c["lobe_id"] for c in view["concepts"])


def test_concepts_view_hides_shares_and_links_into_lobes_that_are_not_active(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    with kb._pool.connection() as conn:
        gone = str(conn.execute(
            """INSERT INTO concept_lobes (name, status, retired_at)
               VALUES ('Old area', 'retired', now()) RETURNING id""").fetchone()["id"])
        extra = json.dumps({gone: 0.2})
        conn.execute("UPDATE concepts SET lobe_affinity = lobe_affinity || %s::jsonb "
                     "WHERE lobe_affinity IS NOT NULL", (extra,))
        conn.execute("UPDATE concept_lobes SET links = links || %s::jsonb "
                     "WHERE status = 'active'", (extra,))
    view = kb.concepts_view()
    assert all(gone not in (c["lobe_affinity"] or {}) for c in view["concepts"])
    assert all(gone not in x["links"] for x in view["lobes"])


def test_affinity_is_cleared_when_a_pass_finds_no_lobes(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    assert any(v["lobe_affinity"] for v in _affinity_rows(kb).values())
    with kb._pool.connection() as conn:
        conn.execute("DELETE FROM nodes WHERE title = ANY(%s)",
                     ([f"{n}{j}" for n in ALL[2:] for j in range(3)],))
    run_once(kb, LobeClient(), min_memories=3)
    rows = _affinity_rows(kb)
    assert rows and all(v["lobe_id"] is None and v["lobe_affinity"] is None
                        for v in rows.values())


def test_a_failed_lobe_write_leaves_affinity_and_links_as_they_were(kb, monkeypatch):
    from kb_core.knowledge_base import KnowledgeBase

    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    before = {k: v["lobe_affinity"] for k, v in _affinity_rows(kb).items()}
    links = {x["id"]: x["links"] for x in _lobes(kb)}

    def bad_write(self, conn, *a, **k):
        conn.execute("UPDATE concepts SET lobe_affinity = NULL")
        conn.execute("UPDATE concept_lobes SET links = '{}'")
        raise RuntimeError("lobe write boom")

    monkeypatch.setattr(KnowledgeBase, "_apply_lobes", bad_write)
    r = run_once(kb, LobeClient(), min_memories=3)
    assert "lobe write boom" in r["lobe_error"]
    assert {k: v["lobe_affinity"] for k, v in _affinity_rows(kb).items()} == before
    assert {x["id"]: x["links"] for x in _lobes(kb)} == links


# ---- parameters: CLI and daemon -------------------------------------------------------

def test_cli_preview_prints_the_lobes(kb, monkeypatch, capsys):
    from tests.conftest import TEST_DATABASE_URL
    import kb_core.consolidate_cli as cli

    _seed(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    client = LobeClient()
    monkeypatch.setattr(cli, "build_consolidation_clients",
                        lambda env, kb=None, writes=True: (client, client))
    monkeypatch.setattr(sys, "argv", ["kb-consolidate"])
    cli.main()
    out = capsys.readouterr().out
    assert "lobes: 3 (new=3" in out
    assert "rejected=0 unassigned=1" in out
    for name in LOBE_NAME.values():
        assert f"{name}  [new]" in out
    assert _lobes(kb) == []


def test_cli_threads_lobe_flags_and_env(kb, monkeypatch):
    from tests.conftest import TEST_DATABASE_URL
    import kb_core.consolidate_cli as cli

    seen = {}

    def fake_run_once(got_kb, got_label, **kwargs):
        seen.update(kwargs)
        return {"vertices": 0, "edges": 0, "communities": 0, "kept": 0, "discarded": 0,
                "hub_dropped": 0, "preview": [], "retire": []}

    monkeypatch.setattr(cli, "run_once", fake_run_once)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setenv("KB_CONSOLIDATE_LOBE_LABEL_SHARE", "0.6")
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label", "--no-lobes",
                                      "--lobe-resolution", "2.0", "--lobe-label-k", "5",
                                      "--lobe-min-cohesion", "0.2",
                                      "--lobe-cold-start", "--lobe-hysteresis", "0.07",
                                      "--lobe-recluster-drift", "0.4",
                                      "--lobe-revive-days", "9", "--lobe-recluster"])
    cli.main()
    assert seen["lobes"] is False and seen["lobe_resolution"] == 2.0
    assert seen["lobe_label_share"] == 0.6 and seen["lobe_label_k"] == 5
    assert seen["lobe_min_cohesion"] == 0.2
    assert seen["lobe_warm_start"] is False
    assert seen["lobe_hysteresis"] == 0.07 and seen["lobe_recluster_drift"] == 0.4
    assert seen["lobe_revive_days"] == 9 and seen["lobe_recluster"] is True

    monkeypatch.setenv("KB_CONSOLIDATE_LOBES", "off")
    monkeypatch.setenv("KB_CONSOLIDATE_LOBE_WARM_START", "0")
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label"])
    cli.main()
    assert seen["lobes"] is False and seen["lobe_warm_start"] is False
    assert seen["lobe_resolution"] == 3.0 and seen["lobe_label_k"] == 3
    assert seen["lobe_min_cohesion"] == 0.12
    assert seen["lobe_hysteresis"] == HYSTERESIS
    assert seen["lobe_recluster_drift"] == RECLUSTER_DRIFT
    assert seen["lobe_revive_days"] == REVIVE_DAYS and seen["lobe_recluster"] is False

    monkeypatch.setenv("KB_CONSOLIDATE_LOBE_HYSTERESIS", "0")
    monkeypatch.setenv("KB_CONSOLIDATE_LOBE_RECLUSTER_DRIFT", "0")
    monkeypatch.setenv("KB_CONSOLIDATE_LOBE_REVIVE_DAYS", "0")
    cli.main()
    assert seen["lobe_hysteresis"] == 0.0 and seen["lobe_recluster_drift"] == 0.0
    assert seen["lobe_revive_days"] == 0

    monkeypatch.setenv("KB_CONSOLIDATE_LOBE_MIN_COHESION", "0")
    cli.main()
    assert seen["lobe_min_cohesion"] == 0.0


def test_cli_no_lobes_apply_leaves_tables_empty(kb, monkeypatch, never_written):
    from tests.conftest import TEST_DATABASE_URL
    import kb_core.consolidate_cli as cli

    _seed(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label", "--apply",
                                      "--no-lobes"])
    cli.main()
    assert "graph: " in never_written("lobes:").out
    assert _lobes(kb) == [] and len(kb.active_concepts()) == 10


def _daemon_once(monkeypatch, env: dict) -> dict:
    import kb_core.consolidate_daemon as daemon

    prompts = []
    kb = types.SimpleNamespace(consolidation_signal=lambda: {"probe": "stub"},
                               sweep_orphaned_concept_runs=lambda: 0,
                               claim_consolidation_requests=lambda: [],
                               release_consolidation_requests=lambda ids: None,
                               finish_consolidation_requests=lambda ids, run_id, error: None,
                               prompt=lambda name: prompts.append(name) or "stub")
    seen = {"prompts": prompts}
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(E, "open_pool", lambda dsn: object())
    monkeypatch.setattr(E, "migrate_pool", lambda value: None)
    monkeypatch.setattr(E, "KnowledgeBase", lambda value, registry, **_kw: kb)
    monkeypatch.setattr(E, "default_registry", lambda: object())
    monkeypatch.setattr(daemon, "build_consolidation_clients",
                        lambda env, pool=None, kb=None: (object(), object()))

    def fake_run_once(got_kb, got_label, **kwargs):
        seen.update(kwargs)
        return {"run_id": 1, "communities": 1, "kept": 1, "created": 1, "updated": 0,
                "retired": 0, "discarded": 0, "lobes": 2, "lobes_new": 0,
                "lobes_retired": 0, "lobes_rejected": 3, "concepts_unassigned": 7,
                "lobes_revived": 1, "lobe_reclustered": False, "lobe_drift": 0.05,
                "lobes_placed": 2, "lobe_label_failures": 0, "lobe_error": None}

    monkeypatch.setattr(daemon, "run_once", fake_run_once)
    monkeypatch.setattr(daemon, "should_consolidate", lambda s, **kw: (True, "churn"))
    monkeypatch.setattr(daemon, "_open_listen", lambda dsn: types.SimpleNamespace(closed=False))
    monkeypatch.setattr(daemon, "_wait", lambda listen, seconds: (_ for _ in ()).throw(
        KeyboardInterrupt))
    daemon.main()
    return seen


def test_daemon_threads_lobe_defaults(monkeypatch, capsys):
    from kb_core.lobes import LOBE_SYSTEM_FILE

    seen = _daemon_once(monkeypatch, {})
    assert seen["lobes"] is True and seen["lobe_resolution"] == 3.0
    assert seen["lobe_label_share"] == 0.40 and seen["lobe_label_k"] == 3
    assert seen["lobe_min_cohesion"] == 0.12
    assert seen["lobe_warm_start"] is True
    assert seen["lobe_hysteresis"] == HYSTERESIS
    assert seen["lobe_recluster_drift"] == RECLUSTER_DRIFT
    assert seen["lobe_revive_days"] == REVIVE_DAYS
    assert "lobe_recluster" not in seen                  # operator flag: CLI only
    assert LOBE_SYSTEM_FILE in seen["prompts"]            # preflighted at start
    out = capsys.readouterr().out
    assert "lobe_resolution=3.0 " in out and "lobe_min_cohesion=0.12 " in out
    assert f"lobe_hysteresis={HYSTERESIS} " in out
    assert f"lobe_recluster_drift={RECLUSTER_DRIFT} " in out
    assert f"lobe_revive_days={REVIVE_DAYS} " in out
    assert "revived=1 reclustered=False drift=0.05 placed=2 " in out
    assert "lobes=2 new=0 retired=0 rejected=3 unassigned=7" in out


def test_daemon_threads_lobe_env(monkeypatch):
    from kb_core.lobes import LOBE_SYSTEM_FILE

    seen = _daemon_once(monkeypatch, {"KB_CONSOLIDATE_LOBES": "false",
                                      "KB_CONSOLIDATE_LOBE_RESOLUTION": "1.5",
                                      "KB_CONSOLIDATE_LOBE_LABEL_SHARE": "0.25",
                                      "KB_CONSOLIDATE_LOBE_LABEL_K": "4",
                                      "KB_CONSOLIDATE_LOBE_MIN_COHESION": "0.3",
                                      "KB_CONSOLIDATE_LOBE_WARM_START": "no",
                                      "KB_CONSOLIDATE_LOBE_HYSTERESIS": "0.2",
                                      "KB_CONSOLIDATE_LOBE_RECLUSTER_DRIFT": "0.5",
                                      "KB_CONSOLIDATE_LOBE_REVIVE_DAYS": "3"})
    assert seen["lobe_hysteresis"] == 0.2 and seen["lobe_recluster_drift"] == 0.5
    assert seen["lobe_revive_days"] == 3
    assert seen["lobes"] is False and seen["lobe_resolution"] == 1.5
    assert seen["lobe_label_share"] == 0.25 and seen["lobe_label_k"] == 4
    assert seen["lobe_min_cohesion"] == 0.3
    assert seen["lobe_warm_start"] is False
    assert LOBE_SYSTEM_FILE not in seen["prompts"]


def test_a_broken_lobe_prompt_overlay_aborts_before_any_write(kb, tmp_path):
    from kb_core.knowledge_base import KnowledgeBase
    from kb_core.policy import Policy, PolicyError, Prompts
    from kb_core.registry import default_registry

    _seed(kb)
    (tmp_path / "lobe_label.system.md").write_text("{{include:missing.md}}")
    broken = KnowledgeBase(kb._pool, default_registry(),
                           policy=Policy(prompts=Prompts(str(tmp_path))))
    with pytest.raises(PolicyError):
        run_once(broken, LobeClient(), min_memories=3)
    with kb._pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM concept_runs").fetchone()["n"] == 0
    run_once(broken, LobeClient(), min_memories=3, lobes=False)   # off: not read


# ---- stability: drift, incremental placement, revival, split and merge ---------------

def _leiden_spy(monkeypatch) -> list:
    """Counts Leiden runs over the CONCEPT graph (kb_core.lobes), not the memory graph."""
    import kb_core.lobes as lobes_mod

    calls = []
    real = lobes_mod._leiden

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(lobes_mod, "_leiden", spy)
    return calls


def _delete(kb, names):
    with kb._pool.connection() as conn:
        conn.execute("DELETE FROM nodes WHERE title = ANY(%s)",
                     ([f"{n}{j}" for n in names for j in range(3)],))


def test_an_unchanged_pass_runs_no_lobe_leiden(kb, monkeypatch):
    _seed(kb)
    calls = _leiden_spy(monkeypatch)
    run_once(kb, LobeClient(), min_memories=3)
    assert calls                                      # the first pass clusters
    calls.clear()
    r = run_once(kb, LobeClient(), min_memories=3)
    assert calls == []
    assert r["lobe_reclustered"] is False and r["lobe_drift"] == 0.0
    assert r["lobes_placed"] == 0 and r["lobes"] == 3


def test_a_new_concept_is_placed_into_its_lobe_without_leiden_or_naming(kb, monkeypatch):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    north = {x["name"]: x["id"] for x in _lobes(kb)}[LOBE_NAME["north"]]
    _seed(kb, [LATE])
    calls = _leiden_spy(monkeypatch)
    client = LobeClient()
    r = run_once(kb, client, min_memories=3)
    assert calls == [] and client.lobe_calls == 0
    assert r["lobe_reclustered"] is False and r["lobes_placed"] == 1
    assert r["lobe_drift"] == pytest.approx(3 / 33, abs=1e-6)   # 3 new of 33 memories
    assert r["lobes_new"] == 0 and r["lobes_retired"] == 0
    assert _concept_lobes(kb)[f"{LATE} project"] == north
    assert {x["name"]: x["concept_count"] for x in _lobes(kb)}[LOBE_NAME["north"]] == 4
    stats = _run_row(kb, r["run_id"])["stats"]
    assert stats["lobe_reclustered"] is False and stats["lobes_placed"] == 1
    assert stats["lobe_drift"] == r["lobe_drift"]


def test_drift_accumulates_across_passes_and_triggers_a_recluster(kb, monkeypatch):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    calls = _leiden_spy(monkeypatch)
    _delete(kb, [LONE])                               # 3 of 30 memories gone
    r1 = run_once(kb, LobeClient(), min_memories=3)
    assert r1["lobe_reclustered"] is False and calls == []
    assert r1["lobe_drift"] == pytest.approx(0.1, abs=1e-6)
    _delete(kb, ["Inlet"])                            # 3 of 27 more: 0.1 + 0.111 > 0.15
    r2 = run_once(kb, LobeClient(), min_memories=3)
    assert r2["lobe_reclustered"] is True and calls
    assert r2["lobe_drift"] == pytest.approx(0.1 + 3 / 27, abs=1e-6)
    calls.clear()
    r3 = run_once(kb, LobeClient(), min_memories=3)  # reset: nothing new since
    assert r3["lobe_reclustered"] is False and r3["lobe_drift"] == 0.0 and calls == []
    # A preview decides the same way and writes nothing that moves the next decision.
    assert run_once(kb, LobeClient(), min_memories=3, apply=False)["lobe_drift"] == 0.0


def test_a_higher_drift_threshold_holds_the_recluster_back(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    _delete(kb, [LONE])
    run_once(kb, LobeClient(), min_memories=3, lobe_recluster_drift=0.25)
    _delete(kb, ["Inlet"])
    r = run_once(kb, LobeClient(), min_memories=3, lobe_recluster_drift=0.25)
    assert r["lobe_reclustered"] is False and r["lobe_drift"] > 0.15


def test_the_operator_can_force_a_recluster(kb, monkeypatch):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    ids = [x["id"] for x in _lobes(kb)]
    calls = _leiden_spy(monkeypatch)
    client = LobeClient()
    r = run_once(kb, client, min_memories=3, lobe_recluster=True)
    assert r["lobe_reclustered"] is True and calls and r["lobe_drift"] == 0.0
    assert [x["id"] for x in _lobes(kb)] == ids and client.lobe_calls == 0
    assert _run_row(kb, r["run_id"])["params"]["lobe_recluster"] is True


def _retire_east(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    east = next(x for x in _lobes(kb) if x["name"] == LOBE_NAME["east"])
    _delete(kb, GROUPS["east"])
    r = run_once(kb, LobeClient(), min_memories=3)
    assert r["lobes_retired"] == 1
    with kb._pool.connection() as conn:
        stored = conn.execute("SELECT count(*) AS n FROM concept_lobe_members "
                              "WHERE lobe_id = %s", (east["id"],)).fetchone()["n"]
    assert stored == 9                                # its last membership is kept
    return east


def test_a_retired_lobe_whose_cluster_reforms_comes_back_as_itself(kb):
    east = _retire_east(kb)
    _seed(kb, GROUPS["east"])                         # the same memories come back
    client = LobeClient()
    r = run_once(kb, client, min_memories=3)
    assert r["lobe_reclustered"] is True             # 9 of 30 memories are new
    assert r["lobes_revived"] == 1 and r["lobes_new"] == 0 and client.lobe_calls == 0
    back = next(x for x in _lobes(kb) if x["id"] == east["id"])
    keep = ("name", "description", "name_source", "color_index", "first_seen_at")
    assert {k: back[k] for k in keep} == {k: east[k] for k in keep}
    assert back["retired_at"] is None and back["concept_count"] == 3
    assert _lobes(kb, "retired") == []
    assigned = _concept_lobes(kb)
    assert all(assigned[f"{n} project"] == east["id"] for n in GROUPS["east"])


@pytest.mark.parametrize("days_ago,revive_days,revived", [
    (29, 30, True), (31, 30, False), (0, 0, False)])
def test_revival_respects_the_day_limit(kb, days_ago, revive_days, revived):
    east = _retire_east(kb)
    with kb._pool.connection() as conn:
        conn.execute("UPDATE concept_lobes SET retired_at = now() - make_interval(days => %s)"
                     " WHERE id = %s", (days_ago, east["id"]))
    _seed(kb, GROUPS["east"])
    client = LobeClient()
    r = run_once(kb, client, min_memories=3, lobe_revive_days=revive_days)
    assert r["lobes_revived"] == (1 if revived else 0)
    assert r["lobes_new"] == (0 if revived else 1)
    assert client.lobe_calls == (0 if revived else 1)
    ids = {x["id"] for x in _lobes(kb)}
    assert (east["id"] in ids) is revived and len(ids) == 3


def _plan_with(monkeypatch, previous, groups):
    """_plan_lobes on a stub KB with detect_lobes replaced by a fixed answer, so the id
    carry-over is tested on its own. Each concept cN has memories cN-m0..2."""
    import kb_core.consolidate as consolidate
    from kb_core.concepts import MEMORY

    keys = sorted({k for g in groups for k in g})
    upserts = [{"key": k, "prev_id": None, "parent_key": None, "level": 0,
                "name": f"{k} name", "kind": "topic", "description": "",
                "members": [(f"{k}-m{i}", MEMORY, 1.0) for i in range(3)],
                "embedding": None} for k in keys]
    found = {"lobes": [{"key": f"r{i}", "concepts": sorted(g)} for i, g in enumerate(groups)],
             "links": {}, "tokens": {},
             "stats": {"lobes_rejected": 0, "modularity": None, "kept_previous": None,
                       "placed": 0}}
    monkeypatch.setattr(consolidate, "detect_lobes", lambda *a, **k: found)
    stub = types.SimpleNamespace(
        previous_lobes=lambda **kw: {"lobes": previous, "concept_lobes": {}, "retired": [],
                                     "concepts": {}, "drift": 0.0},
        concept_embeddings=lambda ids: {})
    params = {"lobe_warm_start": True, "lobe_label_share": 0.4, "lobe_label_k": 3,
              "lobe_resolution": 3.0, "lobe_min_cohesion": 0.12,
              "lobe_match_overlap": 0.3}
    plan = consolidate._plan_lobes(stub, None, None, upserts, params, system=None,
                                   errors=[])
    return {tuple(next(r["concepts"] for r in found["lobes"] if r["key"] == p["key"])):
            p for p in plan["lobes"]}, plan["stats"]


def _prev(lobe_id, concepts, color):
    return {"id": lobe_id, "name": f"{lobe_id} name", "description": None,
            "name_source": "llm", "position": 0, "color_index": color,
            "memory_ids": [f"{k}-m{i}" for k in concepts for i in range(3)]}


@pytest.mark.parametrize("order", ["small-first", "large-first"])
def test_on_a_split_the_part_with_the_larger_overlap_keeps_the_id(monkeypatch, order):
    big, small = ["c0", "c1", "c2"], ["c3", "c4"]
    groups = [small, big] if order == "small-first" else [big, small]
    planned, stats = _plan_with(monkeypatch, [_prev("whole", big + small, 5)], groups)
    assert planned[tuple(big)]["prev_id"] == "whole"
    assert planned[tuple(big)]["color_index"] == 5
    assert planned[tuple(small)]["prev_id"] is None
    assert stats["lobes_new"] == 1 and stats["lobes_retired"] == 0


@pytest.mark.parametrize("order", ["small-first", "large-first"])
def test_on_a_merge_the_larger_contributor_keeps_the_id(monkeypatch, order):
    big, small = ["c0", "c1", "c2"], ["c3", "c4"]
    previous = [_prev("small", small, 7), _prev("big", big, 2)]
    if order == "large-first":
        previous.reverse()
    planned, stats = _plan_with(monkeypatch, previous, [big + small])
    merged = planned[tuple(big + small)]
    assert merged["prev_id"] == "big" and merged["color_index"] == 2
    assert merged["name"] == "big name"
    assert stats["lobes_new"] == 0 and stats["lobes_retired"] == 1


def test_lobe_members_snapshot_follows_each_kept_lobe(kb):
    _seed(kb)
    run_once(kb, LobeClient(), min_memories=3)
    prev = {x["id"]: {str(m) for m in x["memory_ids"]}
            for x in kb.previous_lobes()["lobes"]}
    with kb._pool.connection() as conn:
        rows = conn.execute("SELECT lobe_id, node_id FROM concept_lobe_members").fetchall()
    stored: dict = {}
    for row in rows:
        stored.setdefault(str(row["lobe_id"]), set()).add(str(row["node_id"]))
    assert {str(k): v for k, v in prev.items()} == stored and len(stored) == 3


class RoutedLobeClient(LobeClient):
    """LobeClient on the route `claude-cli:m1` whose area labeller answers `lobe_reply`."""
    provider = "claude-cli"
    model = "m1"

    def __init__(self, lobe_reply):
        super().__init__()
        self.lobe_reply = lobe_reply

    def complete(self, system_prompt, user_prompt, *, schema=None):
        if "What area" in user_prompt:
            self.lobe_calls += 1
            return self.lobe_reply
        return super().complete(system_prompt, user_prompt, schema=schema)


def _bad_elsewhere_on_the_route():
    """One bad reply of another call on the same route, as a daemon would get it."""
    from kb_core.reply import MalformedReply, parse_reply, watch

    with pytest.raises(MalformedReply) as info:
        with watch(RoutedLobeClient("x"), "describe_entity"):
            parse_reply("not json", {"type": "object"})
    return info.value


@pytest.mark.parametrize("lobe_reply", [
    "not json", json.dumps({"name": "Woodland work", "description": "d"})],
    ids=["bad", "good"])
def test_a_previews_area_replies_leave_the_routes_streak_where_it_was(kb, lobe_reply):
    # A preview records nothing, so the area labeller's replies in one neither count
    # toward the route's streak of bad replies nor reset it, as the concept labeller's.
    _seed(kb)
    for _ in range(9):
        _bad_elsewhere_on_the_route()
    client = RoutedLobeClient(lobe_reply)
    r = run_once(kb, client, min_memories=3, apply=False)
    assert client.lobe_calls >= 1 and r["lobes"]          # a preview lists its lobes
    assert _bad_elsewhere_on_the_route().brake is True        # still the tenth
    assert kb.provider_paused("claude-cli") is None
