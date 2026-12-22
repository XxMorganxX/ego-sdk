"""Pure helpers for concept lobes: clusters of top-level concepts, found by running
Leiden a second time over a graph whose vertices are concepts. No DB, no network, no
file I/O (mirrors concepts.py) — independently testable.

A lobe answers "which concepts belong together". Two signals link a pair of concepts:

  memory layer — consolidation-graph edges between memories whose homes are different
                 concepts, size-normalised so two big concepts are not linked merely
                 because they are big;
  label layer  — cosine similarity of the concepts' label embeddings, each concept
                 keeping only its few nearest neighbours.

Each layer is scaled to total weight 1 and the two are blended. Memory links between
concepts are sparse by construction (a community keeps most of its edge weight inside),
which is why the label layer carries a fixed share instead of being an afterthought.

Lobe identity across runs is NOT decided here: `detect_lobes` returns run-local keys
(r0, r1, ...) and the consolidation pass carries ids by memory overlap, the same way
concept ids are carried (`concepts.match_concepts`).
"""
from __future__ import annotations

import itertools
import math

from kb_core import extras

# The clustering packages come with the graph extra. Without them this module still
# imports, so its constants and pure helpers stay usable, and any use of either package
# raises the one-line MissingExtra.
try:
    import igraph
    import leidenalg
except ModuleNotFoundError as error:
    igraph = leidenalg = extras.stand_in("graph", "concept clustering", error)

from kb_core.concepts import MEMORY
from kb_core.reply import parse_reply

# Leiden from a warm start is not idempotent by itself: the refinement step is random
# and aggregate-level moves can find an improvement the previous run's last iteration
# did not see, so feeding a result back in as `initial` could move it. The fix is a
# fixed-point loop with a quality guard (see `_settle`): a candidate partition replaces
# the current one only when it is better by more than this relative margin.
WARM_TOLERANCE = 1e-6
# Bound on the fixed-point loop. Each accepted step strictly raises quality, so the loop
# always reaches a fixed point on its own; the cap only bounds the worst case.
MAX_SETTLE_ROUNDS = 10
# Default cohesion gate: a candidate lobe is kept only when at least this share of the
# link weight touching its concepts stays inside it (see `_gate`).
MIN_COHESION = 0.12
# Stabiliser defaults (see `detect_lobes` and consolidate._plan_lobes):
#   HYSTERESIS       a re-cluster replaces the kept partition only when its quality is
#                    better by more than this share (relative); 0 = always replace;
#   RECLUSTER_DRIFT  Leiden runs only once the accumulated concept drift reaches this;
#                    below it, new concepts are placed into the existing lobes;
#   REVIVE_DAYS      a lobe retired within this many days can come back as itself.
HYSTERESIS = 0.10
RECLUSTER_DRIFT = 0.15
REVIVE_DAYS = 30
# Incremental placement: a new concept joins the lobe it is most linked to only when at
# least this share of its own link weight goes there (below it, it is linked about as
# much to everything else, and stays lobe-less).
MIN_PLACE_SHARE = 0.25

LOBE_SYSTEM_FILE = "lobe_label.system.md"

LOBE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["name", "description"],
}

# What the code reads from a reply (kb_core.reply): the name. `description` is defaulted.
LOBE_READS: dict = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}

MAX_LOBE_NAME = 80


def detect_lobes(graph: "igraph.Graph", communities: "list[dict]",
                   embeddings: "dict[str, list[float] | None]", *,
                   label_share: float = 0.40, label_k: int = 3,
                   resolution: float = 3.0, min_cohesion: float = MIN_COHESION,
                   min_concepts: int = 4,
                   initial: "dict[str, object] | None" = None,
                   new: "set[str] | None" = None, recluster: bool = True,
                   hysteresis: float = HYSTERESIS,
                   place_share: float = MIN_PLACE_SHARE,
                   seed: int = 42) -> dict:
    """Cluster top-level concepts into lobes. Not every concept gets one.

    Three paths, chosen by the caller (consolidate._plan_lobes):

      cold         no warm start (`initial` empty or None): Leiden from scratch, settled
                   (`_settle`). `recluster` and `hysteresis` play no part.
      incremental  warm start with `recluster=False`: NO Leiden call. The previous
                   lobes (concepts sharing a token) are kept as they are, gated (a lobe
                   that no longer passes is dropped, its concepts lobe-less), and each
                   concept in `new` that starts alone is placed (`_place`).
      re-cluster   warm start with `recluster=True`. The kept partition P is what the
                   incremental path returns; the candidate C is P settled by Leiden.
                   Both are scored on THIS pass's concept graph (RB quality at this
                   resolution), and C replaces P only when
                   q(C) > q(P) + hysteresis * |q(P)|. `hysteresis <= 0` is the legacy
                   rule: the start is the previous lobes WITHOUT placement and the
                   settled partition always wins, which is exactly the pre-hysteresis
                   behaviour (the settle loop itself only accepts a gain over 1e-6).

    Every path returns a fixed point: feeding a result back in as `initial` (no `new`)
    with unchanged input returns it. In the re-cluster path the kept partition fed back
    is P itself, so C and the comparison come out the same again.

    `stats` adds "path" (cold / incremental / recluster), "placed" (concepts placed
    into a lobe by `_place`), "kept_previous" (the re-cluster path kept P; None on the
    other paths) and "quality_kept" / "quality_candidate" (re-cluster path only).
    The result adds "tokens", {lobe key: warm-start token} for each lobe of a returned
    partition that came from the warm start (incremental, or P kept); empty when the
    lobes came from Leiden. A caller may carry a lobe's identity by its token.

    `graph` is the consolidation graph from `build_graph` (vertices carry `name` and
    `kind`, edges `weight`). `communities` are this pass's kept TOP-LEVEL communities,
    `{key, members: [(node_id, kind, score)]}`. `embeddings` maps a community key to its
    label vector (or None). `initial` is an optional warm start, `{key: lobe_token}`:
    concepts sharing a token start in one lobe, a concept without one (lobe-less
    last time, new, or without any link this pass) starts alone.

    A candidate lobe (a cell of the Leiden partition) is kept only when it holds at
    least two linked concepts and its cohesion — internal / (internal + cross) of the
    blended link weight, see `_gate` — is at least `min_cohesion` (0 turns the cohesion
    test off; the size rule stays). The concepts of a rejected candidate, a concept
    Leiden leaves alone and a concept with no link at all belong to no lobe. There is
    no rule that folds a lobe-less concept into a lobe, but the gate runs inside the
    settle loop (`_settle`), so a later Leiden step may still place a concept the first
    gate rejected in a new cell, and that cell is a lobe if it passes the gate in turn
    (it may take a concept away from a lobe that passed before). Every returned lobe
    passes the gate. `stats["lobes_rejected"]` counts the candidates the gate holds
    back in the result: cells of a Leiden step from the returned partition that fail the
    gate and whose concepts are all lobe-less in it.

    Returns `{"lobes": [{"key", "concepts"}], "links": {(ra, rb): weight},
    "weights": {(concept a, concept b): weight}, "stats": {...}}`. Lobe keys are numbered
    after the gate by descending size, then smallest concept key, so the output is a pure
    function of the input. `links` sums the blended weight between concepts of two
    different lobes (lobe-less concepts take no part). `weights` are the blended link
    weights the lobes were found on (what `blended_weights` returns), for
    `lobe_affinity` / `lobe_links`. Fewer than `min_concepts` concepts, or no link
    anywhere, returns no lobes and no weights."""
    keys = sorted({c["key"] for c in communities})
    stats = {"concepts": len(keys), "memory_edges": 0, "label_edges": 0, "edges": 0,
             "modularity": None, "lobe_sizes": [], "lobe_cohesion": [],
             "lobes_rejected": 0, "concepts_unassigned": len(keys),
             "settle_rounds": 0, "path": None, "placed": 0, "kept_previous": None,
             "quality_kept": None, "quality_candidate": None}
    empty = {"lobes": [], "links": {}, "tokens": {}, "weights": {}, "stats": stats}
    if len(keys) < max(min_concepts, 1):
        return empty

    memory = _memory_layer(graph, communities)
    label = _label_layer(keys, embeddings, label_k)
    stats["memory_edges"], stats["label_edges"] = len(memory), len(label)
    weights = _blend(memory, label, label_share)
    stats["edges"] = len(weights)
    if not weights:
        return empty

    index = {k: i for i, k in enumerate(keys)}
    pairs = sorted(weights)
    cg = igraph.Graph(n=len(keys), edges=[(index[a], index[b]) for a, b in pairs],
                      edge_attrs={"weight": [weights[p] for p in pairs]})
    adj = _adjacency(len(keys), [(index[a], index[b], weights[(a, b)])
                                 for a, b in pairs])

    # A concept with no link this pass starts alone even if it carries a lobe token:
    # Leiden gains nothing by moving a vertex of degree 0, so a warm start would otherwise
    # leave it in its old lobe and the answer would depend on cold vs warm start.
    linked = {i for i, row in enumerate(adj) if row}
    warm = {k: t for k, t in (initial or {}).items() if k in index and index[k] in linked}
    from_warm = False                # the returned partition is the warm-start one
    if not warm:
        stats["path"] = "cold"
        membership, rounds, rejected = _settle(cg, adj, None, resolution=resolution,
                                               seed=seed, min_cohesion=min_cohesion)
    elif recluster and hysteresis <= 0:
        stats["path"] = "recluster"
        membership, rounds, rejected = _settle(cg, adj, _initial_membership(keys, warm),
                                               resolution=resolution, seed=seed,
                                               min_cohesion=min_cohesion)
    else:
        kept, rejected = _gate(_initial_membership(keys, warm), adj, min_cohesion)
        fresh = sorted(index[k] for k in (new or ()) if k in index)
        kept, stats["placed"] = _place(kept, fresh, adj, min_cohesion=min_cohesion,
                                       min_share=place_share)
        membership, rounds, from_warm = kept, 0, True
        if not recluster:
            stats["path"] = "incremental"
        else:
            stats["path"] = "recluster"
            cand, rounds, cand_rejected = _settle(cg, adj, kept, resolution=resolution,
                                                  seed=seed, min_cohesion=min_cohesion)
            qk = _quality(cg, kept, resolution)
            qc = _quality(cg, cand, resolution)
            stats["quality_kept"], stats["quality_candidate"] = round(qk, 6), round(qc, 6)
            if cand != kept and qc > qk + hysteresis * abs(qk):
                membership, rejected, from_warm = cand, cand_rejected, False
                stats["placed"] = 0          # the settled partition replaces them
            else:
                # The count describes the returned partition, as _settle's does.
                rejected = (cand_rejected if cand == kept else _held_back(
                    _leiden(cg, kept, resolution=resolution, seed=seed), kept, adj,
                    min_cohesion))
            stats["kept_previous"] = from_warm
    stats["settle_rounds"], stats["lobes_rejected"] = rounds, rejected

    cells: "dict[int, list[str]]" = {}
    for i, cell in enumerate(membership):
        cells.setdefault(cell, []).append(keys[i])
    # The settled partition is already gated: every cell of two or more holds linked
    # concepts only and passed the cohesion test; everything else is alone.
    groups = [sorted(g) for g in cells.values() if len(g) >= 2]
    groups.sort(key=lambda g: (-len(g), g[0]))
    lobes = [{"key": f"r{n}", "concepts": g} for n, g in enumerate(groups)]
    lobe_of = {k: r["key"] for r in lobes for k in r["concepts"]}
    # A warm-start cell holds the concepts of one previous lobe (one token) plus any
    # concepts placed into it (no token), so its token is well defined.
    tokens = ({r["key"]: next(warm[k] for k in r["concepts"] if k in warm)
               for r in lobes if any(k in warm for k in r["concepts"])}
              if from_warm else {})

    links: "dict[tuple[str, str], float]" = {}
    for (a, b), w in weights.items():
        ra, rb = lobe_of.get(a), lobe_of.get(b)
        if ra is None or rb is None or ra == rb:
            continue
        pair = (ra, rb) if _rkey(ra) < _rkey(rb) else (rb, ra)
        links[pair] = links.get(pair, 0.0) + w
    stats["modularity"] = round(cg.modularity(membership, weights="weight"), 6)
    stats["lobe_sizes"] = [len(r["concepts"]) for r in lobes]
    stats["lobe_cohesion"] = [
        round(_cohesion([index[k] for k in r["concepts"]], adj), 6) for r in lobes]
    stats["concepts_unassigned"] = len(keys) - len(lobe_of)
    return {"lobes": lobes, "links": links, "tokens": tokens, "weights": weights,
            "stats": stats}


def _rkey(lobe_key: str) -> "tuple[int, str]":
    """Numeric order for run-local keys (r2 before r10); any other id sorts as text."""
    if lobe_key.startswith("r") and lobe_key[1:].isdigit():
        return (int(lobe_key[1:]), "")
    return (1 << 30, lobe_key)


def _memory_layer(graph: "igraph.Graph",
                  communities: "list[dict]") -> "dict[tuple[str, str], float]":
    """Step 1 + 2: each memory's home is the passed community it scores highest in (ties
    to the smallest key); memory<->memory edges whose endpoints have different homes add
    their weight to that concept pair, normalised by sqrt(s_a * s_b) where s_x is the
    total raw cross weight touching concept x."""
    home: "dict[str, tuple[float, str]]" = {}
    for c in communities:
        for nid, kind, score in c["members"]:
            if kind != MEMORY:
                continue
            best = home.get(nid)
            cand = (float(score), c["key"])
            if best is None or cand[0] > best[0] or (cand[0] == best[0]
                                                    and cand[1] < best[1]):
                home[nid] = cand
    if graph.vcount() == 0 or not home:
        return {}
    names, kinds = graph.vs["name"], graph.vs["kind"]
    raw: "dict[tuple[str, str], float]" = {}
    for e in graph.es:
        s, t = e.source, e.target
        if kinds[s] != MEMORY or kinds[t] != MEMORY:
            continue
        hs, ht = home.get(names[s]), home.get(names[t])
        if hs is None or ht is None or hs[1] == ht[1]:
            continue
        pair = tuple(sorted((hs[1], ht[1])))
        raw[pair] = raw.get(pair, 0.0) + float(e["weight"])
    strength: "dict[str, float]" = {}
    for (a, b), w in raw.items():
        strength[a] = strength.get(a, 0.0) + w
        strength[b] = strength.get(b, 0.0) + w
    return {p: w / math.sqrt(strength[p[0]] * strength[p[1]])
            for p, w in raw.items() if w > 0}


def _label_layer(keys: "list[str]", embeddings: "dict[str, list[float] | None]",
                 k: int) -> "dict[tuple[str, str], float]":
    """Step 3: each concept with an embedding keeps its `k` most similar concepts (ties
    by key); the layer is the union of those pairs, weight = cosine, negatives dropped."""
    if k <= 0:
        return {}
    unit: "dict[str, list[float]]" = {}
    for key in keys:
        vec = embeddings.get(key)
        if vec is None:
            continue
        vec = [float(x) for x in vec]
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            unit[key] = [x / norm for x in vec]
    have = sorted(unit)
    sim: "dict[tuple[str, str], float]" = {}
    for a, b in itertools.combinations(have, 2):
        sim[(a, b)] = sum(x * y for x, y in zip(unit[a], unit[b]))
    out: "dict[tuple[str, str], float]" = {}
    for a in have:
        nearest = sorted(((sim[tuple(sorted((a, b)))], b) for b in have if b != a),
                         key=lambda t: (-t[0], t[1]))[:k]
        for s, b in nearest:
            if s > 0:
                out[tuple(sorted((a, b)))] = s
    return out


def _blend(memory: dict, label: dict, label_share: float) -> dict:
    """Step 4: scale each non-empty layer to total weight 1, then mix. One empty layer
    leaves the other alone; zero-weight pairs are not links."""
    def norm(layer: dict) -> dict:
        total = sum(layer.values())
        return {p: w / total for p, w in layer.items()} if total > 0 else {}
    m, lab = norm(memory), norm(label)
    if not m:
        return lab
    if not lab:
        return m
    share = min(1.0, max(0.0, float(label_share)))
    out: "dict[tuple[str, str], float]" = {}
    for p, w in m.items():
        out[p] = out.get(p, 0.0) + (1.0 - share) * w
    for p, w in lab.items():
        out[p] = out.get(p, 0.0) + share * w
    return {p: w for p, w in out.items() if w > 0}


def _adjacency(n: int, edges) -> "list[dict[int, float]]":
    adj: "list[dict[int, float]]" = [dict() for _ in range(n)]
    for a, b, w in edges:
        adj[a][b] = adj[a].get(b, 0.0) + w
        adj[b][a] = adj[b].get(a, 0.0) + w
    return adj


def _initial_membership(keys: "list[str]", initial: dict) -> "list[int]":
    """Warm-start membership over the sorted keys: concepts sharing a token share a
    cell, a concept without one starts alone. Dense ints (leidenalg needs < n)."""
    cell_of: "dict[object, int]" = {}
    out: "list[int]" = []
    for k in keys:
        token = initial.get(k)
        if token is None:
            out.append(len(cell_of))
            cell_of[("__alone__", k)] = out[-1]
            continue
        if token not in cell_of:
            cell_of[token] = len(cell_of)
        out.append(cell_of[token])
    return out


def _canonical(membership: "list[int]") -> "list[int]":
    """Renumber cells by first appearance, so equal partitions compare equal."""
    seen: "dict[int, int]" = {}
    return [seen.setdefault(c, len(seen)) for c in membership]


def _cohesion(cell: "list[int]", adj: "list[dict[int, float]]") -> float:
    """internal / (internal + cross): `internal` sums the link weight between two
    vertices of `cell` (each pair once), `cross` the weight between a vertex of `cell`
    and any vertex outside it. 0.0 when nothing touches the cell. Summed in vertex order
    so the value does not depend on how the input was ordered."""
    inside = set(cell)
    internal = cross = 0.0
    for v in sorted(cell):
        for o in sorted(adj[v]):
            if o in inside:
                if o > v:
                    internal += adj[v][o]
            else:
                cross += adj[v][o]
    total = internal + cross
    return internal / total if total > 0 else 0.0


def _gate(membership: "list[int]", adj: "list[dict[int, float]]",
          min_cohesion: float) -> "tuple[list[int], int]":
    """Keep a cell as a candidate lobe only when it holds at least two linked vertices
    and its cohesion is >= min_cohesion (min_cohesion <= 0 skips the cohesion test).
    Every vertex of a rejected cell, and every linkless vertex wherever it sits, is put
    alone. Deterministic, a function of the partition (not of how its cells are
    numbered). Returns (canonical membership, number of cells of two or more linked
    vertices that the cohesion test rejected)."""
    cells: "dict[int, list[int]]" = {}
    for v, c in enumerate(membership):
        if adj[v]:
            cells.setdefault(c, []).append(v)
    keep = [-1] * len(membership)           # -1: alone
    rejected = 0
    for c, cell in cells.items():
        if len(cell) < 2:
            continue
        if min_cohesion > 0 and _cohesion(cell, adj) < min_cohesion:
            rejected += 1
            continue
        for v in cell:
            keep[v] = c
    out: "list[int]" = []
    seen: "dict[object, int]" = {}
    for v, c in enumerate(keep):
        token = ("alone", v) if c < 0 else c
        out.append(seen.setdefault(token, len(seen)))
    return out, rejected


def _place(membership: "list[int]", fresh: "list[int]", adj: "list[dict[int, float]]", *,
           min_cohesion: float, min_share: float) -> "tuple[list[int], int]":
    """Incremental placement, no Leiden: each vertex in `fresh` (in the order given)
    that stands alone in the gated `membership` joins the lobe (a cell of two or more)
    it has the most link weight to (ties to the cell with the smallest vertex), but only
    when that weight is at least `min_share` of all its link weight and the lobe with
    it added still passes the cohesion test (`min_cohesion` <= 0 skips that test).
    Otherwise it stays alone. Adding a vertex changes only its new lobe's cohesion, so
    every lobe still passes the gate afterwards. Returns (canonical membership, number
    placed)."""
    out = list(membership)
    cells: "dict[int, list[int]]" = {}
    for v, c in enumerate(out):
        cells.setdefault(c, []).append(v)
    placed = 0
    for v in fresh:
        if len(cells[out[v]]) != 1 or not adj[v]:
            continue
        total = sum(adj[v].values())
        into: "dict[int, float]" = {}
        for o, w in adj[v].items():
            if len(cells[out[o]]) >= 2:
                into[out[o]] = into.get(out[o], 0.0) + w
        if not into:
            continue
        best = max(into, key=lambda c: (into[c], -min(cells[c])))
        if into[best] < min_share * total:
            continue
        if min_cohesion > 0 and _cohesion(cells[best] + [v], adj) < min_cohesion:
            continue
        cells.pop(out[v])
        out[v] = best
        cells[best].append(v)
        placed += 1
    return _canonical(out), placed


def _quality(cg, membership, resolution: float) -> float:
    return leidenalg.RBConfigurationVertexPartition(
        cg, initial_membership=membership, weights="weight",
        resolution_parameter=resolution).quality()


def _leiden(cg, start, *, resolution: float, seed: int) -> "list[int]":
    part = leidenalg.find_partition(
        cg, leidenalg.RBConfigurationVertexPartition, weights="weight",
        resolution_parameter=resolution, seed=seed,
        **({"initial_membership": start} if start is not None else {}))
    return list(part.membership)


def _settle(cg, adj, start, *, resolution: float, seed: int,
            min_cohesion: float) -> "tuple[list[int], int, int]":
    """Partition the concept graph and return a FIXED POINT of one gated warm step.

    step(P) = gate(Leiden(initial=P)) (see `_gate`), accepted only when its quality beats
    P's by more than WARM_TOLERANCE (relative); otherwise P stands. Starting from the
    gated cold Leiden result (or from the gated `start`, the warm-start assignment),
    steps repeat until one changes nothing. Because the returned partition is a fixed
    point of a deterministic step, feeding it back in as `initial` with unchanged input
    returns it unchanged — the idempotence warm start needs, which raw Leiden with
    initial_membership does not guarantee (its refinement is random, so a re-run from
    its own output can still move).

    The gate sits INSIDE the step, not after the loop, for the same reason: a concept
    the gate rejects is lobe-less in the result and so starts alone on the next warm
    start. Gating only the final partition would leave the loop's fixed point with that
    concept inside a rejected cell, and the warm re-run would start from a different
    partition than the one that produced the result. With the gate in the step, the
    returned partition is exactly what a warm start from its own lobes rebuilds.

    A consequence: the loop's later Leiden steps start from a gated partition, in which
    every rejected concept stands alone, and are free to move such a concept into a cell
    again, so the result can differ from "settle without the gate, then filter". That
    is the price of idempotence: filtering only the final partition is not reproduced by
    a warm start from its own lobes, because the warm start cannot know which
    lobe-less concepts sat together in a rejected cell.

    Every accepted step strictly raises quality, so the loop ends; MAX_SETTLE_ROUNDS
    only bounds it. Returns (membership, rounds, rejected). `rejected` is computed from
    the returned partition alone (see `_held_back`), so an idempotent warm re-run, which
    returns the same partition, reports the same count."""
    if start is None:
        current, _ = _gate(_leiden(cg, None, resolution=resolution, seed=seed),
                           adj, min_cohesion)
    else:
        current, _ = _gate(start, adj, min_cohesion)
    q = _quality(cg, current, resolution)
    rounds = 0
    raw = None                      # Leiden from `current`, when the loop computed it
    for rounds in range(1, MAX_SETTLE_ROUNDS + 1):
        raw = _leiden(cg, current, resolution=resolution, seed=seed)
        cand, _ = _gate(raw, adj, min_cohesion)
        if cand == current:
            break
        cq = _quality(cg, cand, resolution)
        if cq <= q + WARM_TOLERANCE * max(1.0, abs(q)):
            break
        current, q, raw = cand, cq, None
    if raw is None:                 # the loop ran out of rounds on an accepted step
        raw = _leiden(cg, current, resolution=resolution, seed=seed)
    return current, rounds, _held_back(raw, current, adj, min_cohesion)


def _held_back(raw: "list[int]", result: "list[int]", adj: "list[dict[int, float]]",
               min_cohesion: float) -> int:
    """How many candidate lobes the gate holds back in `result`: cells of `raw` (a
    Leiden step started from `result`) that the cohesion test rejects and whose vertices
    are all lobe-less (alone) in `result`. A rejected cell that shares a concept with
    a returned lobe is not counted: that concept has a lobe."""
    size: "dict[int, int]" = {}
    for c in result:
        size[c] = size.get(c, 0) + 1
    cells: "dict[int, list[int]]" = {}
    for v, c in enumerate(raw):
        if adj[v]:
            cells.setdefault(c, []).append(v)
    return sum(1 for cell in cells.values()
               if len(cell) >= 2 and min_cohesion > 0
               and _cohesion(cell, adj) < min_cohesion
               and all(size[result[v]] == 1 for v in cell))


def ring_order(lobes: "list[str]", links: "dict[tuple[str, str], float]",
               previous: "list[str] | None" = None) -> "list[str]":
    """Order lobes around a ring so strongly linked lobes sit next to each other.

    With no previous order: maximise the summed link weight of adjacent pairs —
    exhaustive up to 8 lobes (the first lobe fixed, which removes rotations; ties to
    the lexicographically smallest order), greedy insertion beyond that. With a previous
    order: lobes found in it keep their relative circular order (starting from the
    first of them) and each new lobe is inserted in the gap that maximises its link
    weight to its two neighbours (ties to the earliest gap). Deterministic."""
    lobes = list(dict.fromkeys(lobes))

    def w(a, b):
        return links.get((a, b), 0.0) + links.get((b, a), 0.0)

    carried = [p for p in (previous or []) if p in set(lobes)]
    if not carried:
        if len(lobes) <= 2:
            return list(lobes)
        if len(lobes) <= 8:
            first, rest = lobes[0], lobes[1:]
            best, best_score = None, -1.0
            for perm in itertools.permutations(rest):
                ring = (first, *perm)
                score = sum(w(ring[i], ring[(i + 1) % len(ring)])
                            for i in range(len(ring)))
                if score > best_score + 1e-12:
                    best, best_score = list(ring), score
            return best
        ring, todo = [lobes[0]], lobes[1:]
    else:
        ring, todo = list(dict.fromkeys(carried)), [r for r in lobes if r not in carried]
    for r in todo:
        gaps = range(len(ring))
        best_gap = max(gaps, key=lambda i: (w(ring[i], r) + w(r, ring[(i + 1) % len(ring)]),
                                            -i))
        ring.insert(best_gap + 1, r)
    return ring


def blended_weights(graph: "igraph.Graph", communities: "list[dict]",
                    embeddings: "dict[str, list[float] | None]", *,
                    label_share: float = 0.40,
                    label_k: int = 3) -> "dict[tuple[str, str], float]":
    """The concept-to-concept link weights `detect_lobes` clusters, on their own: the
    memory layer and the label layer, each scaled to total weight 1 and blended. Keys are
    sorted concept-key pairs; zero-weight pairs are absent. Same inputs as `detect_lobes`."""
    keys = sorted({c["key"] for c in communities})
    return _blend(_memory_layer(graph, communities), _label_layer(keys, embeddings, label_k),
                  label_share)


# ---- lobe affinity: how a concept's links split across the lobes -------------------------
#
# A concept has one lobe (or none). These two are the continuous picture behind that hard
# assignment, read off the same blended weights: where each concept's link weight goes,
# lobe by lobe, and how much weight runs between each pair of lobes. Pure arithmetic on
# the weights and an assignment; no clustering.

def lobe_affinity(weights: "dict[tuple[str, str], float]",
                  lobe_of: "dict[str, str | None]") -> "dict[str, dict[str, float]]":
    """Per concept, the share of its link weight that goes to the concepts of each lobe:
    `{concept key: {lobe: share}}`.

    `weights` are blended link weights (`blended_weights`), `lobe_of` maps a concept key
    to its lobe (absent or None: lobe-less). A concept's row covers every lobe it has a
    link into, its own included; shares are in [0, 1] and sum to 1, both to the 6 places
    they are rounded to (a share under 5e-7 is stored as 0.0). Weight to lobe-less
    concepts is left out of the denominator, so the row describes the split among lobes
    only. A lobe the concept has no link into is absent from its row. A concept with no
    link into any lobe has no row. A lobe-less concept gets a row like any other (it has
    no "own" entry).

    The own-lobe entry equals `own_lobe_share` for a concept none of whose links go to a
    lobe-less concept; with such links it is larger, because `own_lobe_share` divides by
    all of the concept's link weight. Shares are rounded to 6 places and lobes listed in
    key order, so equal inputs give byte-equal output."""
    out: "dict[str, dict[str, float]]" = {}
    adj = _adjacency_of(weights)
    for key in sorted(adj):
        pull: "dict[str, float]" = {}
        for other, w in adj[key].items():
            lobe = lobe_of.get(other)
            if lobe is not None:
                pull[lobe] = pull.get(lobe, 0.0) + w
        total = sum(pull.values())
        if total <= 0:
            continue
        out[key] = {lobe: round(pull[lobe] / total, 6)
                    for lobe in sorted(pull, key=lambda x: _rkey(str(x)))}
    return out


def lobe_links(weights: "dict[tuple[str, str], float]",
               lobe_of: "dict[str, str | None]") -> "dict[str, dict[str, float]]":
    """Per lobe, the blended link weight between its concepts and each other lobe's:
    `{lobe: {other lobe: weight}}`.

    Symmetric (`out[a][b] == out[b][a]`); a lobe never lists itself, and a pair with no
    link between them is absent. Every lobe named in `lobe_of` has an entry, `{}` when
    nothing links it to another lobe. Links to or from lobe-less concepts take no part.
    The same sums as `detect_lobes`' `links`, keyed per lobe; rounded to 9 places."""
    total: "dict[tuple[str, str], float]" = {}
    for (a, b), w in weights.items():
        la, lb = lobe_of.get(a), lobe_of.get(b)
        if la is None or lb is None or la == lb or not w > 0:
            continue
        pair = (la, lb) if _rkey(str(la)) < _rkey(str(lb)) else (lb, la)
        total[pair] = total.get(pair, 0.0) + float(w)
    lobes = sorted({v for v in lobe_of.values() if v is not None},
                   key=lambda x: _rkey(str(x)))
    out: "dict[str, dict[str, float]]" = {lobe: {} for lobe in lobes}
    for (la, lb) in sorted(total, key=lambda p: (_rkey(str(p[0])), _rkey(str(p[1])))):
        w = round(total[(la, lb)], 9)
        out[la][lb] = w
        out[lb][la] = w
    return out


def _adjacency_of(weights) -> "dict[str, dict[str, float]]":
    """{key: {neighbour: weight}} over the positive links of `weights`, symmetric."""
    adj: "dict[str, dict[str, float]]" = {}
    for (a, b), w in weights.items():
        if a == b or not w > 0:
            continue
        adj.setdefault(a, {})[b] = adj.setdefault(b, {}).get(a, 0.0) + float(w)
        adj[b][a] = adj[a][b]
    return adj


def own_lobe_share(adj, key: str, lobe_of: "dict[str, str | None]") -> float:
    """The share of `key`'s link weight that goes to concepts of its own lobe (0 without
    a lobe or a link)."""
    lobe = lobe_of.get(key)
    total = sum(adj.get(key, {}).values())
    if lobe is None or total <= 0:
        return 0.0
    return sum(w for o, w in adj[key].items() if lobe_of.get(o) == lobe) / total


def fallback_lobe_name(concept_names: "list[str]") -> str:
    """A placeholder name: the two largest concepts' names joined with " · " (one name
    for a one-concept lobe). `concept_names` is largest-first; a name repeated by two
    concepts is used once."""
    names = [n.strip() for n in concept_names if n and n.strip()]
    names = list(dict.fromkeys(names))[:2]
    return " · ".join(names) if names else "unnamed lobe"


def build_lobe_prompt(concepts: "list[dict]", *, system: str) -> "tuple[str, str]":
    """concepts: [{name, kind, description, member_count}], largest first. `system` is
    the resolved system prompt (production: `kb.prompt(LOBE_SYSTEM_FILE)`)."""
    lines = ["concepts in this lobe:"]
    for c in concepts:
        desc = (c.get("description") or "").strip()
        line = f"- {c['name']} ({c.get('kind') or 'other'}, {c['member_count']} members)"
        lines.append(f"{line}: {desc}" if desc else line)
    return system, "\n".join(lines) + "\n\nWhat area do these concepts share?"


def parse_lobe(reply: str) -> dict:
    """{name, description} from the labeler's JSON reply. A reply that is not JSON, or
    whose `name` is missing, null or not text, raises MalformedReply; a name that is empty
    once its white space is collapsed is still a ValueError (a reply of the right shape that
    names nothing). A missing or null `description` is empty."""
    data = parse_reply(reply, LOBE_SCHEMA, reads=LOBE_READS)
    name = " ".join(data["name"].split())
    if not name:
        raise ValueError("lobe label reply has an empty name")
    return {"name": name[:MAX_LOBE_NAME],
            "description": str(data.get("description") or "").strip()}
