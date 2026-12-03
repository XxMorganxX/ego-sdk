"""kb_core.lobes: concept lobes, ring order and placeholder names. Pure (no DB)."""
import itertools
import json
import random

import pytest

from kb_core.concepts import MEMORY, build_graph
from kb_core.lobes import (MIN_COHESION, _adjacency_of, _cohesion, _gate,
                             blended_weights, build_lobe_prompt, detect_lobes,
                             fallback_lobe_name, lobe_affinity, lobe_links,
                             own_lobe_share, parse_lobe, ring_order)


def _concepts(sizes: "dict[str, int]") -> "dict[str, list[str]]":
    """{concept key: [memory ids]} with `n` invented memories per concept."""
    return {k: [f"{k}-m{i}" for i in range(n)] for k, n in sizes.items()}


def _fixture(concepts: "dict[str, list[str]]", cross: "list[tuple[str, str, float]]",
             *, shuffle: "random.Random | None" = None):
    """A consolidation graph where each concept's memories form a tight clique and
    `cross` adds one memory<->memory edge of the given weight between two concepts.
    Returns (graph, communities) in the shapes build_graph / detect_communities give."""
    knn = []
    for mems in concepts.values():
        for a, b in itertools.combinations(mems, 2):
            knn.append({"src": a, "dst": b, "sim": 1.0})
    for ca, cb, w in cross:
        knn.append({"src": concepts[ca][0], "dst": concepts[cb][-1], "sim": w})
    comms = [{"key": k, "members": [(m, MEMORY, 1.0) for m in mems]}
             for k, mems in concepts.items()]
    if shuffle is not None:
        shuffle.shuffle(knn)
        shuffle.shuffle(comms)
        for c in comms:
            shuffle.shuffle(c["members"])
    return build_graph([], knn), comms


def _axis(*parts: "tuple[int, float]", dim: int = 8) -> "list[float]":
    v = [0.0] * dim
    for i, w in parts:
        v[i] = w
    return v


def _groups(result) -> "set[frozenset[str]]":
    return {frozenset(r["concepts"]) for r in result["lobes"]}


TWO_GROUPS = {"a1": 4, "a2": 4, "a3": 4, "b1": 4, "b2": 4, "b3": 4}
TWO_GROUP_CROSS = [("a1", "a2", 0.9), ("a2", "a3", 0.9), ("a1", "a3", 0.8),
                   ("b1", "b2", 0.9), ("b2", "b3", 0.9), ("b1", "b3", 0.8)]
TWO_GROUP_LABELS = {"a1": _axis((0, 1.0), (1, 0.1)), "a2": _axis((0, 1.0), (1, 0.2)),
                    "a3": _axis((0, 1.0), (1, 0.3)), "b1": _axis((2, 1.0), (3, 0.1)),
                    "b2": _axis((2, 1.0), (3, 0.2)), "b3": _axis((2, 1.0), (3, 0.3))}
A, B = frozenset({"a1", "a2", "a3"}), frozenset({"b1", "b2", "b3"})
# The two-group fixtures run at a coarser resolution than the default. Under the RB
# null model a lobe can hold at most about 1/resolution of the link weight, so at the
# default (sized for a few dozen concepts) two groups of three would each split.
RES = 1.25


def test_two_obvious_groups_split():
    graph, comms = _fixture(_concepts(TWO_GROUPS), TWO_GROUP_CROSS)
    r = detect_lobes(graph, comms, TWO_GROUP_LABELS, resolution=RES)
    assert _groups(r) == {A, B}
    assert [x["key"] for x in r["lobes"]] == ["r0", "r1"]
    assert r["lobes"][0]["concepts"] == ["a1", "a2", "a3"]    # same size: smallest key
    assert r["links"] == {}                                    # nothing crosses
    s = r["stats"]
    assert s["concepts"] == 6 and s["lobe_sizes"] == [3, 3]
    assert s["memory_edges"] == 6 and s["label_edges"] == 6
    assert s["modularity"] > 0.4
    assert s["lobe_cohesion"] == [1.0, 1.0]                 # nothing leaves either
    assert s["lobes_rejected"] == 0 and s["concepts_unassigned"] == 0


def test_a_bridge_concept_leaning_one_way_joins_that_side_and_links_the_lobes():
    sizes = dict(TWO_GROUPS, x=4)
    cross = TWO_GROUP_CROSS + [("x", "a1", 0.9), ("x", "a2", 0.9), ("x", "b1", 0.3)]
    graph, comms = _fixture(_concepts(sizes), cross)
    r = detect_lobes(graph, comms, {}, resolution=RES)
    assert _groups(r) == {A | {"x"}, B}
    assert set(r["links"]) == {("r0", "r1")} and r["links"][("r0", "r1")] > 0


def test_an_even_bridge_concept_belongs_to_no_lobe_and_links_nothing():
    """x is tied equally to both sides. Leiden leaves it alone, and since nothing folds a
    lone concept into a neighbour any more it stays lobe-less; a lobe-less concept
    takes no part in lobe-to-lobe links, so the two lobes are not linked."""
    sizes = dict(TWO_GROUPS, x=4)
    cross = TWO_GROUP_CROSS + [("x", "a1", 0.5), ("x", "b1", 0.5)]
    graph, comms = _fixture(_concepts(sizes), cross)
    r = detect_lobes(graph, comms, {}, resolution=RES)
    assert _groups(r) == {A, B}
    assert r["stats"]["concepts_unassigned"] == 1
    assert r["links"] == {}


def test_the_label_layer_alone_finds_the_groups():
    graph, comms = _fixture(_concepts(TWO_GROUPS), [])
    r = detect_lobes(graph, comms, TWO_GROUP_LABELS, resolution=RES)
    assert r["stats"]["memory_edges"] == 0
    assert _groups(r) == {A, B}


def test_the_memory_layer_alone_finds_the_groups():
    graph, comms = _fixture(_concepts(TWO_GROUPS), TWO_GROUP_CROSS)
    r = detect_lobes(graph, comms, {k: None for k in TWO_GROUPS}, resolution=RES)
    assert r["stats"]["label_edges"] == 0
    assert _groups(r) == {A, B}


def test_label_share_zero_follows_memories_and_one_follows_labels():
    """The two layers disagree: memories say {a1,a2,a3 | b1,b2,b3}, labels say
    {a1,a2,b1 | a3,b2,b3}. The share decides which one wins outright."""
    graph, comms = _fixture(_concepts(TWO_GROUPS), TWO_GROUP_CROSS)
    labels = {"a1": _axis((0, 1.0), (1, 0.1)), "a2": _axis((0, 1.0), (1, 0.2)),
              "b1": _axis((0, 1.0), (1, 0.3)), "a3": _axis((2, 1.0), (3, 0.1)),
              "b2": _axis((2, 1.0), (3, 0.2)), "b3": _axis((2, 1.0), (3, 0.3))}
    memory_view = detect_lobes(graph, comms, labels, label_share=0.0, resolution=RES)
    label_view = detect_lobes(graph, comms, labels, label_share=1.0, resolution=RES)
    assert _groups(memory_view) == {A, B}
    assert _groups(label_view) == {frozenset({"a1", "a2", "b1"}),
                                   frozenset({"a3", "b2", "b3"})}


def test_missing_embeddings_fall_back_to_memory_links():
    graph, comms = _fixture(_concepts(TWO_GROUPS), TWO_GROUP_CROSS)
    labels = dict(TWO_GROUP_LABELS, a2=None, b3=None)
    labels.pop("b1")
    r = detect_lobes(graph, comms, labels, resolution=RES)
    assert _groups(r) == {A, B}


def _hangers_on():
    """Four tight groups of three, plus x and y: each linked thinly to one concept of
    every group and to each other, strongly to nothing. Leiden leaves both alone."""
    groups = {g: [f"{g}1", f"{g}2", f"{g}3"] for g in "pqst"}
    sizes = {k: 3 for names in groups.values() for k in names}
    sizes.update(x=3, y=3)
    cross = [(a, b, 1.0) for names in groups.values()
             for a, b in itertools.combinations(names, 2)]
    cross += [("x", "y", 0.1)]
    cross += [("x", names[0], 0.25) for names in groups.values()]
    cross += [("y", names[1], 0.25) for names in groups.values()]
    return groups, sizes, cross


def test_a_concept_leiden_leaves_alone_belongs_to_no_lobe():
    """x and y have links (so the linkless rule does not apply), but no group wants them.
    Nothing folds them into their strongest neighbour any more: they stay lobe-less."""
    groups, sizes, cross = _hangers_on()
    graph, comms = _fixture(_concepts(sizes), cross)
    r = detect_lobes(graph, comms, {})
    assert _groups(r) == {frozenset(names) for names in groups.values()}
    assert r["stats"]["concepts_unassigned"] == 2
    assert r["stats"]["lobes_rejected"] == 0       # alone, not rejected by the gate
    assert all(not {"x", "y"} & set(x["concepts"]) for x in r["lobes"])
    # Lobe-less concepts take no part in lobe-to-lobe links.
    assert r["links"] == {}


def test_cohesion_is_internal_over_internal_plus_cross():
    # 0-1 tight and alone; 2-3 weakly paired, each strongly tied outside; 4-5 a pair.
    adj = [{1: 1.0}, {0: 1.0},
           {3: 0.1, 4: 0.5}, {2: 0.1, 5: 0.5},
           {2: 0.5, 5: 1.0}, {3: 0.5, 4: 1.0}, {}]
    assert _cohesion([0, 1], adj) == pytest.approx(1.0)
    assert _cohesion([2, 3], adj) == pytest.approx(0.1 / 1.1)
    assert _cohesion([4, 5], adj) == pytest.approx(1.0 / 2.0)
    assert _cohesion([6], adj) == 0.0


def test_the_gate_rejects_a_weak_pair_and_keeps_a_tight_one():
    adj = [{1: 1.0}, {0: 1.0},
           {3: 0.1, 4: 0.5}, {2: 0.1, 5: 0.5},
           {2: 0.5, 5: 1.0}, {3: 0.5, 4: 1.0}, {}, {}]
    # 6 is linkless inside the 4-5 cell; 7 is a cell of its own.
    membership = [0, 0, 1, 1, 2, 2, 2, 3]
    gated, rejected = _gate(membership, adj, 0.12)
    assert rejected == 1                         # only {2, 3}; a singleton is not counted
    # {0, 1} and {4, 5} kept; 2, 3, the linkless 6 and 7 each alone; numbered by first
    # appearance.
    assert gated == [0, 0, 1, 2, 3, 3, 4, 5]
    # Renumbering the cells does not change the answer.
    assert _gate([7, 7, 3, 3, 5, 5, 5, 1], adj, 0.12) == (gated, 1)
    # 0 turns the cohesion test off; size and linkless rules stay.
    open_gate, none = _gate(membership, adj, 0.0)
    assert none == 0 and open_gate[2] == open_gate[3] and open_gate[6] != open_gate[4]
    # A higher bar also drops {4, 5} (cohesion 0.5); {0, 1} (1.0) still passes.
    strict, two = _gate(membership, adj, 0.6)
    assert two == 2 and strict[0] == strict[1] and strict[4] != strict[5]


@pytest.mark.parametrize("seed", [3, 7, 14])
def test_weak_lobes_are_rejected_and_tight_ones_kept(seed):
    """On a larger fixture: the lobes an open gate keeps with cohesion under the bar are
    gone at the default gate and their concepts are lobe-less, while a cohesive pair
    stays a lobe."""
    sizes, cross, labels = _many(seed)
    graph, comms = _fixture(_concepts(sizes), cross)
    open_gate = detect_lobes(graph, comms, labels, min_cohesion=0)
    gated = detect_lobes(graph, comms, labels)
    weak = [set(x["concepts"]) for x, c in zip(open_gate["lobes"],
                                                open_gate["stats"]["lobe_cohesion"])
            if c < MIN_COHESION]
    assert weak
    assigned = {k for x in gated["lobes"] for k in x["concepts"]}
    assert all(not (w & assigned) for w in weak)
    assert gated["stats"]["lobes_rejected"] >= len(weak)
    assert gated["stats"]["concepts_unassigned"] == len(sizes) - len(assigned)
    assert all(c >= MIN_COHESION for c in gated["stats"]["lobe_cohesion"])
    tight_pairs = {frozenset(x["concepts"]) for x in gated["lobes"]
                   if len(x["concepts"]) == 2}
    assert tight_pairs & _groups(open_gate)


def test_gate_zero_keeps_every_group_of_two_or_more():
    sizes, cross, labels = _many(7)
    graph, comms = _fixture(_concepts(sizes), cross)
    r = detect_lobes(graph, comms, labels, min_cohesion=0)
    s = r["stats"]
    assert s["lobes_rejected"] == 0
    assert min(s["lobe_sizes"]) >= 2
    assert min(s["lobe_cohesion"]) < MIN_COHESION   # the default gate would drop it
    assert s["concepts_unassigned"] == len(sizes) - sum(s["lobe_sizes"])


def test_a_concept_with_no_link_at_all_belongs_to_no_lobe():
    sizes = dict(TWO_GROUPS, lone=4)
    graph, comms = _fixture(_concepts(sizes), TWO_GROUP_CROSS)
    r = detect_lobes(graph, comms, dict(TWO_GROUP_LABELS, lone=None), resolution=RES)
    assert _groups(r) == {A, B}
    assert all("lone" not in x["concepts"] for x in r["lobes"])


def test_a_linkless_concept_warm_started_into_a_lobe_still_belongs_to_none():
    """A carried concept that lost every link keeps no lobe, whatever the start: a warm
    start that puts it beside linked concepts gives the cold answer, and feeding that back
    in changes nothing."""
    sizes = dict(TWO_GROUPS, lone=4)
    graph, comms = _fixture(_concepts(sizes), TWO_GROUP_CROSS)
    labels = dict(TWO_GROUP_LABELS, lone=None)
    cold = detect_lobes(graph, comms, labels, resolution=RES)
    initial = {"a1": "A", "a2": "A", "a3": "A", "lone": "A",
               "b1": "B", "b2": "B", "b3": "B"}
    warm = detect_lobes(graph, comms, labels, resolution=RES, initial=initial)
    assert _groups(warm) == _groups(cold) == {A, B}
    assert warm["stats"]["lobe_sizes"] == [3, 3]
    again = detect_lobes(graph, comms, labels, resolution=RES, initial={
        k: r["key"] for r in warm["lobes"] for k in r["concepts"]} | {"lone": "r0"})
    assert _groups(again) == {A, B}


def test_fewer_than_min_concepts_returns_no_lobes():
    graph, comms = _fixture(_concepts({"a1": 3, "a2": 3, "a3": 3}),
                            [("a1", "a2", 0.9), ("a2", "a3", 0.9)])
    r = detect_lobes(graph, comms, {}, resolution=RES, min_concepts=4)
    assert r["lobes"] == [] and r["links"] == {}
    assert r["stats"]["concepts_unassigned"] == 3
    assert detect_lobes(graph, comms, {}, resolution=RES, min_concepts=3)["lobes"]


def test_no_link_anywhere_returns_no_lobes():
    graph, comms = _fixture(_concepts(TWO_GROUPS), [])
    r = detect_lobes(graph, comms, {})
    assert r["lobes"] == [] and r["stats"]["concepts_unassigned"] == 6


def _many(seed: int = 7, n: int = 24):
    """A larger invented corpus: n concepts in loose groups with random cross links and
    random label vectors, so Leiden has real choices to make."""
    rng = random.Random(seed)
    sizes = {f"c{i:02d}": rng.randint(3, 9) for i in range(n)}
    keys = sorted(sizes)
    cross = []
    for a, b in itertools.combinations(keys, 2):
        same = int(a[1:]) % 4 == int(b[1:]) % 4
        if rng.random() < (0.5 if same else 0.08):
            cross.append((a, b, round(rng.uniform(0.3, 1.0), 3)))
    labels = {k: [rng.gauss(1.0 if j == int(k[1:]) % 4 else 0.0, 0.6) for j in range(6)]
              for k in keys}
    return sizes, cross, labels


def test_output_is_independent_of_input_order():
    sizes, cross, labels = _many()
    concepts = _concepts(sizes)
    graph, comms = _fixture(concepts, cross)
    base = detect_lobes(graph, comms, labels)
    assert base["stats"]["lobes_rejected"] > 0          # the gate is part of it
    assert base["stats"]["concepts_unassigned"] > 0
    for s in range(5):
        rng = random.Random(s)
        g2, c2 = _fixture(concepts, cross, shuffle=rng)
        items = list(labels.items())
        rng.shuffle(items)
        assert detect_lobes(g2, c2, dict(items)) == base


# Seeds 5 and 36 are fixtures where raw Leiden, re-run from its own output with
# initial_membership, still moves (measured with leidenalg 0.12): the fixed-point loop in
# lobes._settle is what makes them idempotent. Most of these also have candidate
# lobes the gate rejects, whose concepts are lobe-less and start alone on the warm
# re-run; the result must still come back exactly.
@pytest.mark.parametrize("seed,n", [(1, 24), (5, 24), (7, 24), (11, 24), (23, 24),
                                    (36, 24), (3, 36), (14, 36), (35, 36)])
def test_warm_start_from_its_own_result_is_idempotent(seed, n):
    sizes, cross, labels = _many(seed, n)
    graph, comms = _fixture(_concepts(sizes), cross)
    cold = detect_lobes(graph, comms, labels)
    assert len(cold["lobes"]) >= 2
    # Tokens are opaque: previous lobe ids, not the run-local keys. Lobe-less
    # concepts get no token, as the consolidation pass gives them none.
    initial = {k: f"lobe-{r['key']}-id" for r in cold["lobes"] for k in r["concepts"]}
    warm = detect_lobes(graph, comms, labels, initial=initial)
    assert warm["lobes"] == cold["lobes"]
    assert warm["links"] == cold["links"]
    same = ("lobe_sizes", "lobe_cohesion", "lobes_rejected", "concepts_unassigned",
            "modularity")
    assert {k: warm["stats"][k] for k in same} == {k: cold["stats"][k] for k in same}
    again = detect_lobes(graph, comms, labels,
                           initial={k: r["key"] for r in warm["lobes"]
                                    for k in r["concepts"]})
    assert again["lobes"] == warm["lobes"]


def test_idempotence_fixtures_exercise_the_gate():
    """The parametrised idempotence test above is only a test of the gate if some of its
    fixtures have rejections."""
    rejected = []
    for seed, n in [(5, 24), (7, 24), (3, 36), (14, 36), (35, 36)]:
        sizes, cross, labels = _many(seed, n)
        graph, comms = _fixture(_concepts(sizes), cross)
        rejected.append(detect_lobes(graph, comms, labels)["stats"]["lobes_rejected"])
    assert all(x > 0 for x in rejected)


# (seed, n) = (24, 36) and (36, 24) end their settle loop on the quality guard with a
# discarded candidate that has more weak cells than the returned partition holds back
# (measured with leidenalg 0.12); a count taken from that candidate over-reports.
@pytest.mark.parametrize("seed,n", [(36, 24), (24, 36), (48, 24), (5, 24), (3, 36)])
def test_lobes_rejected_counts_only_candidates_left_lobe_less(seed, n):
    """`lobes_rejected` describes the returned result: each counted candidate is a
    group of two or more concepts that all have no lobe, so the count can never need
    more lobe-less concepts than there are, and a warm re-run reports the same."""
    sizes, cross, labels = _many(seed, n)
    graph, comms = _fixture(_concepts(sizes), cross)
    cold = detect_lobes(graph, comms, labels)
    s = cold["stats"]
    assert s["lobes_rejected"] > 0
    assert 2 * s["lobes_rejected"] <= s["concepts_unassigned"]
    initial = {k: f"id-{r['key']}" for r in cold["lobes"] for k in r["concepts"]}
    warm = detect_lobes(graph, comms, labels, initial=initial)
    assert warm["lobes"] == cold["lobes"]
    assert warm["stats"]["lobes_rejected"] == s["lobes_rejected"]


def test_lobes_rejected_ignores_a_discarded_candidate():
    """Seed 36: the first gate rejects one pair; the loop's next candidate has a second
    weak pair, one of whose concepts sits in a returned lobe, and is discarded on
    quality. Only the pair whose concepts are lobe-less in the result counts."""
    sizes, cross, labels = _many(36, 24)
    graph, comms = _fixture(_concepts(sizes), cross)
    s = detect_lobes(graph, comms, labels)["stats"]
    assert s["settle_rounds"] == 1
    assert s["lobes_rejected"] == 1


def test_a_later_settle_step_may_regroup_a_concept_the_first_gate_rejected():
    """The gate runs inside the settle loop, not once after it (that is what keeps warm
    start idempotent). The documented consequence, pinned here so a change to it is a
    conscious one: on this fixture the first gate rejects the pair {c15, c16}, a later
    Leiden step puts c16 in a new cell with c22, which passes the gate, and c02 (whose
    lobe passed the first gate) ends lobe-less. Every returned lobe passes, and
    the result reproduces itself from a warm start."""
    sizes, cross, labels = _many(52, 24)
    graph, comms = _fixture(_concepts(sizes), cross)
    first = detect_lobes(graph, comms, labels, min_cohesion=0)
    weak = [c for x, c in zip(first["lobes"], first["stats"]["lobe_cohesion"])
            if set(x["concepts"]) == {"c15", "c16"}]
    assert weak and weak[0] < MIN_COHESION
    r = detect_lobes(graph, comms, labels)
    groups = [set(x["concepts"]) for x in r["lobes"]]
    assert {"c16", "c22"} in groups
    assert all("c02" not in g for g in groups)
    assert all(c >= MIN_COHESION for c in r["stats"]["lobe_cohesion"])
    initial = {k: f"id-{x['key']}" for x in r["lobes"] for k in x["concepts"]}
    assert detect_lobes(graph, comms, labels, initial=initial)["lobes"] == r["lobes"]


def test_a_lobe_that_falls_under_the_gate_is_dropped_on_a_warm_start():
    """Warm-start from a partition the open gate produced: its weak lobes (cohesion
    under the bar) come back lobe-less, the rest stays as it was, and feeding that
    result back in changes nothing."""
    sizes, cross, labels = _many(3)
    graph, comms = _fixture(_concepts(sizes), cross)
    before = detect_lobes(graph, comms, labels, min_cohesion=0)
    weak = {frozenset(x["concepts"]) for x, c in zip(before["lobes"],
                                                     before["stats"]["lobe_cohesion"])
            if c < MIN_COHESION}
    assert weak
    initial = {k: f"old-{r['key']}" for r in before["lobes"] for k in r["concepts"]}
    after = detect_lobes(graph, comms, labels, initial=initial)
    assigned = {k for x in after["lobes"] for k in x["concepts"]}
    assert all(not (w & assigned) for w in weak)
    assert all(c >= MIN_COHESION for c in after["stats"]["lobe_cohesion"])
    again = detect_lobes(graph, comms, labels,
                           initial={k: r["key"] for r in after["lobes"]
                                    for k in r["concepts"]})
    assert again["lobes"] == after["lobes"]


def test_warm_start_from_an_arbitrary_partition_settles_to_a_fixed_point():
    sizes, cross, labels = _many(5)
    graph, comms = _fixture(_concepts(sizes), cross)
    arbitrary = {k: str(i % 3) for i, k in enumerate(sorted(sizes))}
    first = detect_lobes(graph, comms, labels, initial=arbitrary)
    second = detect_lobes(graph, comms, labels,
                            initial={k: r["key"] for r in first["lobes"]
                                     for k in r["concepts"]})
    assert second["lobes"] == first["lobes"]


def test_warm_start_keeps_the_previous_split_a_cold_start_might_not_choose():
    """A partition that is as good as any other stays put when warm-started: two equal
    ways to cut a ring of four, and warm start keeps whichever one it was given."""
    sizes = {k: 4 for k in ("p", "q", "r", "s", "t", "u")}
    ring = [("p", "q", 1.0), ("q", "r", 1.0), ("r", "s", 1.0), ("s", "t", 1.0),
            ("t", "u", 1.0), ("u", "p", 1.0)]
    graph, comms = _fixture(_concepts(sizes), ring)
    one = {"p": "x", "q": "x", "r": "x", "s": "y", "t": "y", "u": "y"}
    other = {"q": "x", "r": "x", "s": "x", "t": "y", "u": "y", "p": "y"}
    for initial in (one, other):
        r = detect_lobes(graph, comms, {}, resolution=1.0, initial=initial)
        expected = {frozenset(k for k, t in initial.items() if t == tok)
                    for tok in ("x", "y")}
        assert _groups(r) == expected


def test_higher_resolution_never_yields_fewer_lobes():
    """Four tight pairs, linked loosely into two halves: a coarse resolution finds the
    halves, a fine one the pairs, and the count never drops along the way, up to the
    point where Leiden starts leaving concepts alone. Past it the count falls, because
    nothing folds a lone concept back into a lobe any more."""
    sizes = {k: 4 for k in ("a", "b", "c", "d", "e", "f", "g", "h")}
    cross = [("a", "b", 1.0), ("c", "d", 1.0), ("e", "f", 1.0), ("g", "h", 1.0),
             ("a", "c", 0.15), ("b", "d", 0.15), ("e", "g", 0.15), ("f", "h", 0.15),
             ("d", "e", 0.01)]
    graph, comms = _fixture(_concepts(sizes), cross)
    counts = [len(detect_lobes(graph, comms, {}, resolution=res)["lobes"])
              for res in (0.25, 0.5, 1.0, 1.25, 2.0, 4.0)]
    assert counts == sorted(counts)
    assert counts[0] <= 2 and counts[-1] == 4
    too_fine = detect_lobes(graph, comms, {}, resolution=8.0)
    assert len(too_fine["lobes"]) < 4
    assert too_fine["stats"]["concepts_unassigned"] > 0


# ---- ring order ---------------------------------------------------------------------

def _ring_score(ring, links):
    def w(a, b):
        return links.get((a, b), 0.0) + links.get((b, a), 0.0)
    return sum(w(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring)))


def test_ring_order_maximises_adjacent_link_weight():
    links = {("r0", "r2"): 5.0, ("r2", "r1"): 4.0, ("r1", "r3"): 3.0,
             ("r3", "r4"): 2.0, ("r4", "r0"): 1.0, ("r0", "r1"): 0.1}
    lobes = ["r0", "r1", "r2", "r3", "r4"]
    ring = ring_order(lobes, links)
    best = max(_ring_score(("r0", *p), links)
               for p in itertools.permutations(lobes[1:]))
    assert sorted(ring) == lobes and ring[0] == "r0"
    assert _ring_score(ring, links) == pytest.approx(best)
    assert ring_order(lobes, links) == ring                  # deterministic


def test_ring_order_is_greedy_but_complete_beyond_eight_lobes():
    lobes = [f"r{i}" for i in range(11)]
    links = {(f"r{i}", f"r{i + 1}"): 1.0 for i in range(10)}
    ring = ring_order(lobes, links)
    assert sorted(ring) == sorted(lobes)
    assert ring_order(lobes, links) == ring


def test_carried_lobes_keep_their_order_when_one_is_inserted():
    previous = ["w", "x", "y", "z"]
    links = {("new", "y"): 2.0, ("new", "z"): 2.0, ("new", "w"): 0.5}
    ring = ring_order(["x", "new", "y", "z", "w"], links, previous=previous)
    assert ring == ["w", "x", "y", "new", "z"]


def test_carried_lobes_keep_their_order_when_one_is_removed():
    ring = ring_order(["z", "w", "y"], {("w", "z"): 9.0}, previous=["w", "x", "y", "z"])
    assert ring == ["w", "y", "z"]


def test_ring_order_with_no_carried_lobe_starts_afresh():
    links = {("a", "c"): 3.0, ("c", "b"): 2.0}
    assert ring_order(["a", "b", "c"], links, previous=["gone"]) == \
        ring_order(["a", "b", "c"], links)


# ---- names ----------------------------------------------------------------------------

def test_fallback_lobe_name():
    assert fallback_lobe_name(["Garden plans", "Bike repairs", "Tax forms"]) == \
        "Garden plans · Bike repairs"
    assert fallback_lobe_name(["Garden plans"]) == "Garden plans"
    assert fallback_lobe_name(["Garden plans", "Garden plans", "Tax forms"]) == \
        "Garden plans · Tax forms"
    assert fallback_lobe_name([]) == "unnamed lobe"


def test_lobe_prompt_lists_every_concept_and_parse_reads_the_reply():
    system, user = build_lobe_prompt(
        [{"name": "Garden plans", "kind": "project", "description": "Raised beds.",
          "member_count": 12},
         {"name": "Bike repairs", "kind": "topic", "description": "",
          "member_count": 4}], system="SYS")
    assert system == "SYS"
    assert "- Garden plans (project, 12 members): Raised beds." in user
    assert "- Bike repairs (topic, 4 members)" in user
    assert parse_lobe(json.dumps({"name": "  Home  life ", "description": "d"})) == \
        {"name": "Home life", "description": "d"}
    with pytest.raises(ValueError):
        parse_lobe(json.dumps({"name": " ", "description": "d"}))


# ---- stability: hysteresis, incremental placement, legacy mode -----------------------

def _tokens(result) -> "dict[str, str]":
    return {k: f"id-{r['key']}" for r in result["lobes"] for k in r["concepts"]}


# Digests of detect_lobes BEFORE hysteresis and incremental placement existed (computed
# with that code and leidenalg 0.12 on these invented fixtures): a cold run, a warm run
# with three concepts gone, a warm run where three concepts start alone as new ones do,
# and a warm run from an arbitrary partition. Hysteresis 0 must reproduce every one.
LEGACY_DIGESTS = {
    (1, 24): ["de6a438c4df2841d", "2b9c565ddda1b341", "6faaf7b8b2803c83", "6faaf7b8b2803c83"],
    (5, 24): ["cb515e3546c96e7e", "817dffdeebb49d0f", "59a6d01311057b3d", "a7ef0db9cf5c1a28"],
    (7, 24): ["6ed28721a9fd7ca4", "c7901f0b4b5c55eb", "4119e2a369d44f74", "5eef28a04531e120"],
    (36, 24): ["d0eae12994d8ff0a", "19f7b1e6178029b4", "38890571d9adcabb", "ab09e9f01ebeaa7c"],
    (3, 36): ["dbe593a502ca3925", "88f9fc4330318003", "9c13108af6943058", "bb417d66b6b1d782"],
    (14, 36): ["3b0dc8067d7042e1", "d3db34f4e9ea8976", "4b4192988784a890", "cdb1c64055397214"],
}
_LEGACY_STATS = ("concepts", "memory_edges", "label_edges", "edges", "modularity",
                 "lobe_sizes", "lobe_cohesion", "lobes_rejected", "concepts_unassigned",
                 "settle_rounds")


def _digest(r) -> str:
    import hashlib
    body = [r["lobes"], sorted([a, b, round(w, 9)] for (a, b), w in r["links"].items()),
            {k: r["stats"][k] for k in _LEGACY_STATS}]
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


@pytest.mark.parametrize("seed,n", sorted(LEGACY_DIGESTS))
def test_hysteresis_zero_reproduces_the_previous_behaviour(seed, n):
    sizes, cross, labels = _many(seed, n)
    graph, comms = _fixture(_concepts(sizes), cross)
    keys = sorted(sizes)

    def run(cs, initial=None, new=None):
        return detect_lobes(graph, cs, labels, initial=initial, new=new, hysteresis=0.0)

    cold = run(comms)
    tokens = {k: f"t{r['key']}" for r in cold["lobes"] for k in r["concepts"]}
    rng = random.Random(seed)
    drop = set(rng.sample(keys, 3))
    fresh = set(rng.sample(sorted(set(keys) - drop), 3))
    got = [cold,
           run([c for c in comms if c["key"] not in drop],
               {k: v for k, v in tokens.items() if k not in drop}),
           run(comms, {k: v for k, v in tokens.items() if k not in fresh}, new=fresh),
           run(comms, {k: str(i % 3) for i, k in enumerate(keys)})]
    assert [_digest(r) for r in got] == LEGACY_DIGESTS[(seed, n)]
    assert all(r["tokens"] == {} for r in got)       # Leiden always wins at 0
    assert [r["stats"]["path"] for r in got] == ["cold"] + ["recluster"] * 3


def _a3_moved_to_b():
    """The two-group fixture warm-started from a worse partition that still passes the
    gate: a3 sits with the b group. Leiden would move it back."""
    graph, comms = _fixture(_concepts(TWO_GROUPS), TWO_GROUP_CROSS)
    initial = {"a1": "A", "a2": "A", "a3": "B", "b1": "B", "b2": "B", "b3": "B"}
    return graph, comms, initial


def test_hysteresis_keeps_the_previous_lobes_under_a_small_gain_and_switches_under_a_large_one():
    graph, comms, initial = _a3_moved_to_b()
    probe = detect_lobes(graph, comms, TWO_GROUP_LABELS, resolution=RES, initial=initial,
                         hysteresis=1e9)
    s = probe["stats"]
    assert s["path"] == "recluster" and s["kept_previous"] is True
    gain = (s["quality_candidate"] - s["quality_kept"]) / abs(s["quality_kept"])
    assert gain > 0
    # Below the margin: the previous partition stands, carried by its tokens.
    kept = detect_lobes(graph, comms, TWO_GROUP_LABELS, resolution=RES, initial=initial,
                        hysteresis=gain * 1.05)
    assert _groups(kept) == {frozenset({"a1", "a2"}), frozenset({"a3", "b1", "b2", "b3"})}
    assert kept["stats"]["kept_previous"] is True
    assert sorted(kept["tokens"].values()) == ["A", "B"]
    # Above it: the re-cluster wins, and it is exactly what the legacy rule returns.
    switched = detect_lobes(graph, comms, TWO_GROUP_LABELS, resolution=RES,
                            initial=initial, hysteresis=gain * 0.95)
    assert _groups(switched) == {A, B}
    assert switched["stats"]["kept_previous"] is False and switched["tokens"] == {}
    legacy = detect_lobes(graph, comms, TWO_GROUP_LABELS, resolution=RES,
                          initial=initial, hysteresis=0.0)
    assert switched["lobes"] == legacy["lobes"]


@pytest.mark.parametrize("seed,n", [(1, 24), (5, 24), (36, 24), (3, 36), (14, 36)])
@pytest.mark.parametrize("hysteresis", [0.03, 0.10])
def test_a_result_under_hysteresis_is_a_fixed_point(seed, n, hysteresis):
    """Perturb the input (three concepts gone, three new and placed), run with
    hysteresis, then feed the result back with unchanged input: it comes back exactly,
    whether the previous partition was kept or the re-cluster won."""
    sizes, cross, labels = _many(seed, n)
    graph, comms = _fixture(_concepts(sizes), cross)
    keys = sorted(sizes)
    cold = detect_lobes(graph, comms, labels)
    rng = random.Random(seed + 1)
    drop = set(rng.sample(keys, 3))
    fresh = set(rng.sample(sorted(set(keys) - drop), 3))
    sub = [c for c in comms if c["key"] not in drop]
    first = detect_lobes(graph, sub, labels, hysteresis=hysteresis, new=fresh,
                         initial={k: v for k, v in _tokens(cold).items()
                                  if k not in drop | fresh})
    again = detect_lobes(graph, sub, labels, hysteresis=hysteresis,
                         initial=_tokens(first))
    assert again["lobes"] == first["lobes"]
    assert again["stats"]["lobes_rejected"] == first["stats"]["lobes_rejected"]
    assert again["stats"]["kept_previous"] is True          # nothing better by the margin
    inc = detect_lobes(graph, sub, labels, recluster=False, initial=_tokens(first))
    assert inc["lobes"] == first["lobes"]


def test_the_gate_still_applies_to_a_kept_partition():
    """An enormous margin keeps the previous partition whatever Leiden finds, but its
    lobes that no longer pass the gate are still dropped (their concepts lobe-less)."""
    sizes, cross, labels = _many(3)
    graph, comms = _fixture(_concepts(sizes), cross)
    before = detect_lobes(graph, comms, labels, min_cohesion=0)
    weak = {frozenset(x["concepts"]) for x, c in zip(before["lobes"],
                                                     before["stats"]["lobe_cohesion"])
            if c < MIN_COHESION}
    assert weak
    for recluster in (True, False):
        after = detect_lobes(graph, comms, labels, initial=_tokens(before),
                             hysteresis=1e9, recluster=recluster)
        assert after["stats"]["kept_previous"] is (True if recluster else None)
        assert _groups(after) == _groups(before) - weak
        assert all(c >= MIN_COHESION for c in after["stats"]["lobe_cohesion"])


def _with_newcomer(cross_x):
    sizes = dict(TWO_GROUPS, x=4, y=4)
    cross = TWO_GROUP_CROSS + cross_x
    graph, comms = _fixture(_concepts(sizes), cross)
    initial = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "b3": "B"}
    return graph, comms, initial


def _no_leiden(monkeypatch):
    import kb_core.lobes as lobes_mod

    def boom(*a, **k):
        raise AssertionError("Leiden must not run on the incremental path")
    monkeypatch.setattr(lobes_mod, "_leiden", boom)
    monkeypatch.setattr(lobes_mod.leidenalg, "find_partition", boom)


def test_a_new_concept_joins_the_lobe_it_is_most_linked_to_without_leiden(monkeypatch):
    _no_leiden(monkeypatch)
    graph, comms, initial = _with_newcomer([("x", "a1", 0.9), ("x", "a2", 0.9),
                                            ("x", "b1", 0.2)])
    r = detect_lobes(graph, comms, {}, resolution=RES, initial=initial, new={"x", "y"},
                     recluster=False)
    assert _groups(r) == {A | {"x"}, B}
    assert r["stats"]["path"] == "incremental" and r["stats"]["placed"] == 1
    assert sorted(r["tokens"].values()) == ["A", "B"]
    assert all(c >= MIN_COHESION for c in r["stats"]["lobe_cohesion"])
    # Only new concepts are placed: the same concept, carried without a lobe, stays out.
    carried = detect_lobes(graph, comms, {}, resolution=RES, initial=initial, new=set(),
                           recluster=False)
    assert _groups(carried) == {A, B} and carried["stats"]["placed"] == 0


def test_a_new_concept_with_a_negligible_share_into_any_lobe_stays_lobe_less(monkeypatch):
    _no_leiden(monkeypatch)
    # x is tied mostly to y, which has no lobe; its link into A is a small share.
    graph, comms, initial = _with_newcomer([("x", "y", 1.0), ("x", "a1", 0.2)])
    r = detect_lobes(graph, comms, {}, resolution=RES, initial=initial, new={"x", "y"},
                     recluster=False)
    assert _groups(r) == {A, B} and r["stats"]["placed"] == 0
    assert r["stats"]["concepts_unassigned"] == 2
    # The share rule is what holds it back: with no share floor it joins A.
    loose = detect_lobes(graph, comms, {}, resolution=RES, initial=initial, new={"x"},
                         recluster=False, place_share=0.0)
    assert frozenset(A | {"x"}) in _groups(loose)


def test_a_new_concept_stays_lobe_less_when_the_lobe_would_fail_the_gate(monkeypatch):
    _no_leiden(monkeypatch)
    graph, comms, initial = _with_newcomer([("x", "a1", 0.9), ("x", "y", 0.8)])
    open_gate = detect_lobes(graph, comms, {}, resolution=RES, initial=initial,
                             new={"x"}, recluster=False, min_cohesion=0)
    alone = detect_lobes(graph, comms, {}, resolution=RES, initial=initial, new=set(),
                         recluster=False, min_cohesion=0)
    with_x = dict(zip(map(frozenset, (lobe["concepts"] for lobe in open_gate["lobes"])),
                      open_gate["stats"]["lobe_cohesion"]))[frozenset(A | {"x"})]
    without = dict(zip(map(frozenset, (lobe["concepts"] for lobe in alone["lobes"])),
                       alone["stats"]["lobe_cohesion"]))[A]
    assert with_x < without
    bar = (with_x + without) / 2
    r = detect_lobes(graph, comms, {}, resolution=RES, initial=initial, new={"x"},
                     recluster=False, min_cohesion=bar)
    assert A in _groups(r) and r["stats"]["placed"] == 0
    assert all("x" not in lobe["concepts"] for lobe in r["lobes"])


def test_the_incremental_path_drops_lobes_below_two_concepts_or_the_gate(monkeypatch):
    _no_leiden(monkeypatch)
    graph, comms = _fixture(_concepts(TWO_GROUPS), TWO_GROUP_CROSS)
    # A previous lobe of which only one concept is left, and one that never cohered.
    initial = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "C", "b3": "C"}
    sub = [c for c in comms if c["key"] != "b1"]
    r = detect_lobes(graph, sub, {}, resolution=RES, initial={
        k: v for k, v in initial.items() if k != "b1"}, recluster=False)
    assert _groups(r) == {A, frozenset({"b2", "b3"})}
    lone = detect_lobes(graph, comms, {}, resolution=RES,
                        initial={"a1": "A", "a2": "A", "a3": "A", "b1": "B"},
                        recluster=False)
    assert _groups(lone) == {A}


def test_no_forced_membership_on_any_path():
    """Defaults stay resolution 3.0 and gate 0.12, and no path folds a concept into a
    lobe it does not earn: a linkless concept and an evenly split one stay out."""
    import inspect
    sig = inspect.signature(detect_lobes).parameters
    assert sig["resolution"].default == 3.0 and sig["min_cohesion"].default == 0.12
    sizes = dict(TWO_GROUPS, x=4, lone=4)
    cross = TWO_GROUP_CROSS + [("x", "a1", 0.5), ("x", "b1", 0.5)]
    graph, comms = _fixture(_concepts(sizes), cross)
    initial = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "b2": "B", "b3": "B",
               "lone": "A"}
    for kwargs in ({}, {"initial": initial},
                   {"initial": initial, "new": {"x", "lone"}, "recluster": False},
                   {"initial": initial, "new": {"x", "lone"}, "place_share": 0.6}):
        r = detect_lobes(graph, comms, {}, resolution=RES, **kwargs)
        assigned = {k for lobe in r["lobes"] for k in lobe["concepts"]}
        assert "lone" not in assigned, kwargs
        if kwargs.get("recluster") is not False:
            assert "x" not in assigned, kwargs


# ---- lobe affinity and lobe links ------------------------------------------------------

# Invented weights: two lobes, a bridge inside "north" that also reaches "south", and a
# lobe-less concept "free" tied to both.
AFF_WEIGHTS = {("n1", "n2"): 0.30, ("n1", "n3"): 0.20, ("n2", "n3"): 0.10,
               ("s1", "s2"): 0.25, ("n3", "s1"): 0.10, ("n3", "s2"): 0.05,
               ("free", "n1"): 0.06, ("free", "s1"): 0.02, ("alone", "free"): 0.04}
AFF_LOBES = {"n1": "north", "n2": "north", "n3": "north", "s1": "south", "s2": "south",
             "free": None}


def test_affinity_rows_sum_to_one_and_cover_only_linked_lobes():
    aff = lobe_affinity(AFF_WEIGHTS, AFF_LOBES)
    for row in aff.values():
        assert sum(row.values()) == pytest.approx(1.0, abs=1e-5)
        assert all(0 < v <= 1 for v in row.values())
    assert aff["n2"] == {"north": 1.0}                   # no link leaves its lobe
    assert aff["n3"] == {"north": pytest.approx(0.30 / 0.45, abs=1e-6),
                         "south": pytest.approx(0.15 / 0.45, abs=1e-6)}
    assert aff["s2"] == {"north": pytest.approx(0.05 / 0.30, abs=1e-6),
                         "south": pytest.approx(0.25 / 0.30, abs=1e-6)}


def test_affinity_leaves_lobe_less_weight_out_of_the_denominator():
    aff = lobe_affinity(AFF_WEIGHTS, AFF_LOBES)
    # n1 also links to the lobe-less "free" (0.06); that weight counts for no lobe.
    assert aff["n1"] == {"north": 1.0}
    # A lobe-less concept gets a row over the lobes it reaches; its link to another
    # lobe-less concept is ignored.
    assert aff["free"] == {"north": 0.75, "south": 0.25}
    # Linked only to a lobe-less concept: no weight into any lobe, so no row.
    assert "alone" not in aff


def test_affinity_at_the_own_lobe_matches_own_lobe_share():
    adj = _adjacency_of(AFF_WEIGHTS)
    aff = lobe_affinity(AFF_WEIGHTS, AFF_LOBES)
    lobeless = {k for k, v in AFF_LOBES.items() if v is None} | {"alone"}
    checked = 0
    for key, lobe in AFF_LOBES.items():
        if lobe is None:
            continue
        own = own_lobe_share(adj, key, AFF_LOBES)
        to_lobeless = sum(w for o, w in adj[key].items() if o in lobeless)
        if to_lobeless == 0:
            # Same denominator: the two agree.
            assert aff[key][lobe] == pytest.approx(own, abs=1e-6)
            checked += 1
        else:
            # own_lobe_share divides by all link weight, affinity by weight into lobes.
            total = sum(adj[key].values())
            assert aff[key][lobe] == pytest.approx(own * total / (total - to_lobeless),
                                                   abs=1e-6)
            assert aff[key][lobe] > own
    assert checked == 3                 # n2, n3, s2; n1 and s1 also reach "free"


def test_affinity_with_no_weights_or_no_lobes_is_empty():
    assert lobe_affinity({}, AFF_LOBES) == {}
    assert lobe_affinity(AFF_WEIGHTS, {}) == {}
    assert lobe_affinity(AFF_WEIGHTS, {k: None for k in AFF_LOBES}) == {}
    assert lobe_affinity({("a", "b"): 0.0}, {"a": "north", "b": "north"}) == {}


def test_affinity_is_a_pure_function_of_its_input():
    shuffled = dict(reversed(list(AFF_WEIGHTS.items())))
    a, b = lobe_affinity(AFF_WEIGHTS, AFF_LOBES), lobe_affinity(shuffled, AFF_LOBES)
    assert json.dumps(a) == json.dumps(b)
    assert list(a["n3"]) == ["north", "south"]


def test_lobe_links_sum_the_weight_between_two_lobes_symmetrically():
    links = lobe_links(AFF_WEIGHTS, AFF_LOBES)
    assert links == {"north": {"south": pytest.approx(0.15)},
                     "south": {"north": pytest.approx(0.15)}}
    assert links["north"]["south"] == links["south"]["north"]
    # A third lobe nothing links to still has an entry.
    more = dict(AFF_LOBES, e1="east", e2="east")
    weights = {**AFF_WEIGHTS, ("e1", "e2"): 0.4}
    assert lobe_links(weights, more)["east"] == {}
    assert all(lobe not in row for lobe, row in lobe_links(weights, more).items())


def test_lobe_links_empty_cases():
    assert lobe_links({}, {}) == {}
    assert lobe_links({}, AFF_LOBES) == {"north": {}, "south": {}}
    assert lobe_links(AFF_WEIGHTS, {}) == {}
    assert lobe_links(AFF_WEIGHTS, {k: None for k in AFF_LOBES}) == {}


def test_detect_lobes_returns_the_weights_its_links_and_affinity_come_from():
    """The weights detect_lobes hands back are blended_weights, and lobe_links over them
    with the detected assignment reproduces its pair `links`."""
    sizes = dict(TWO_GROUPS, x=4)
    cross = TWO_GROUP_CROSS + [("x", "a1", 0.5), ("x", "b1", 0.4)]
    graph, comms = _fixture(_concepts(sizes), cross)
    r = detect_lobes(graph, comms, {}, resolution=1.0)
    assert r["weights"] == blended_weights(graph, comms, {})
    lobe_of = {k: x["key"] for x in r["lobes"] for k in x["concepts"]}
    assert lobe_of["x"] == lobe_of["a1"] != lobe_of["b1"]
    per_lobe = lobe_links(r["weights"], lobe_of)
    for (a, b), w in r["links"].items():
        assert per_lobe[a][b] == per_lobe[b][a] == pytest.approx(w, abs=1e-9)
    assert sum(len(v) for v in per_lobe.values()) == 2 * len(r["links"])
    aff = lobe_affinity(r["weights"], lobe_of)
    assert set(aff) == set(lobe_of)
    assert aff["a2"] == {lobe_of["a2"]: 1.0}
    assert aff["x"][lobe_of["a1"]] > aff["x"][lobe_of["b1"]] > 0
    adj = _adjacency_of(r["weights"])
    for key, lobe in lobe_of.items():                 # no lobe-less concept here
        assert aff[key][lobe] == pytest.approx(own_lobe_share(adj, key, lobe_of), abs=1e-6)


def test_a_lobe_less_concept_still_has_an_affinity_row():
    """At a finer resolution the bridge is left without a lobe; its split is still
    reported, over the two lobes it reaches, with no own entry to single out."""
    sizes = dict(TWO_GROUPS, x=4)
    cross = TWO_GROUP_CROSS + [("x", "a1", 0.5), ("x", "b1", 0.4)]
    graph, comms = _fixture(_concepts(sizes), cross)
    r = detect_lobes(graph, comms, {}, resolution=RES)
    lobe_of = {k: x["key"] for x in r["lobes"] for k in x["concepts"]}
    assert "x" not in lobe_of and r["links"] == {}
    aff = lobe_affinity(r["weights"], lobe_of)
    assert set(aff["x"]) == {"r0", "r1"}
    assert sum(aff["x"].values()) == pytest.approx(1.0, abs=1e-5)
    assert aff["x"][lobe_of["a1"]] > aff["x"][lobe_of["b1"]]
    # Its neighbours' rows ignore it: all of their weight into lobes stays at home.
    assert aff["a1"] == {lobe_of["a1"]: 1.0} and aff["b1"] == {lobe_of["b1"]: 1.0}
    assert lobe_links(r["weights"], lobe_of) == {"r0": {}, "r1": {}}


def test_no_lobes_means_no_weights():
    graph, comms = _fixture(_concepts({"a1": 3, "a2": 3}), [("a1", "a2", 0.9)])
    assert detect_lobes(graph, comms, {})["weights"] == {}
