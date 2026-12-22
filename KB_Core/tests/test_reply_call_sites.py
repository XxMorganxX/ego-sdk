"""Every structured model call in the engine reads its reply through the one check.

A call that asks a model for JSON passes `schema=` to `complete`; each such call must sit
inside `with watch(client, <call name>):` (kb_core.reply), which stamps a bad reply with the
call and its route and counts bad replies in a row per route. The parse inside the block
is `parse_reply` or a parser built on it; this test ties the call sites to the check, as
tests/test_reply.py ties the read shapes to the declared ones.

Read from the source with `ast`, so a new call site that forgets `watch` fails here before
it ever meets a bad reply."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = (ROOT / "src" / "kb_core", ROOT / "dashboard")

# Structured completion calls per file, relative to ROOT. Every other file has none.
EXPECTED = {
    "src/kb_core/ingest/llm.py": 1,
    "src/kb_core/ingest/promotion.py": 1,
    "src/kb_core/denoise_instances.py": 1,
    "src/kb_core/knowledge_base.py": 2,
    "src/kb_core/consolidate.py": 2,
    "dashboard/api/app.py": 1,
}

CALL_NAMES = {"meaning_gate", "denoise_instances", "merge_judge", "describe_entity",
              "concept_label", "lobe_label", "curate_parse"}


# A router that is given no database and no sink, with why nothing is recorded there.
ROUTERS_THAT_RECORD_NOTHING = {
    "src/kb_core/embed_backfill.py":
        "reads the embedder's config for its key; builds no client and makes no call",
}
# A client built by a factory outside the router, with why its calls are not recorded.
CLIENTS_BUILT_OUTSIDE_THE_ROUTER = {
    "src/kb_core/inference_probe.py":
        "the start-up probe: one embedding of a fixed word, before any database is open",
}
CLIENT_FACTORIES = {"build_inference_client", "build_completion_client",
                    "build_embedding_client"}
ROUTER_MODULE = "src/kb_core/inference_routing.py"


def _files():
    for tree in TREES:
        yield from sorted(tree.rglob("*.py"))


def _parents(tree: ast.AST) -> dict:
    out = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            out[child] = node
    return out


def _is_watch(expr: ast.AST) -> bool:
    """A call to `watch`, written as the bare name or as an attribute (`reply.watch`)."""
    if not isinstance(expr, ast.Call):
        return False
    f = expr.func
    return (isinstance(f, ast.Name) and f.id == "watch") or \
        (isinstance(f, ast.Attribute) and f.attr == "watch")


def _structured_completions(tree: ast.AST, parents: dict):
    """Each `<x>.complete(..., schema=...)` call that is a call site, with whether it lies
    inside a `with watch(...)`. A call written inside a function itself named `complete`
    is a client or a limiter passing the call on: transport, not a call site."""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "complete"
                and any(k.arg == "schema" for k in node.keywords)):
            continue
        watched = transport = False
        up = parents.get(node)
        while up is not None:
            if isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and up.name == "complete":
                transport = True
                break
            if isinstance(up, (ast.With, ast.AsyncWith)) \
                    and any(_is_watch(item.context_expr) for item in up.items):
                watched = True
            up = parents.get(up)
        if not transport:
            yield node, watched


def test_every_structured_completion_is_watched():
    counts: dict = {}
    unwatched: list = []
    for path in _files():
        tree = ast.parse(path.read_text(), filename=str(path))
        rel = path.relative_to(ROOT).as_posix()
        for node, watched in _structured_completions(tree, _parents(tree)):
            counts[rel] = counts.get(rel, 0) + 1
            if not watched:
                unwatched.append(f"{rel}:{node.lineno}")
    assert unwatched == []
    assert counts == EXPECTED


def test_the_twelve_calls_have_distinct_names():
    literals: set = set()
    pass_name = False
    for rel in EXPECTED:
        tree = ast.parse((ROOT / rel).read_text())
        for node in ast.walk(tree):
            if not (_is_watch(node) and len(node.args) >= 2):
                continue
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                literals.add(arg.value)
            elif rel == "src/kb_core/ingest/llm.py" and isinstance(arg, ast.Attribute) \
                    and arg.attr == "name" and isinstance(arg.value, ast.Name) \
                    and arg.value.id == "p":
                pass_name = True
    assert literals == CALL_NAMES
    # The five enrichment passes are watched under their own pass names.
    assert pass_name


def _calls_to(tree: ast.AST, names: set):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else None)
            if name in names:
                yield node


def test_every_router_is_told_where_to_record_its_calls():
    """Token counts are recorded by the clients a router builds, in the database the
    router was given (`pool=`) or through the sink it was given (`usage=`). A router built
    with neither records nothing, silently, so each one is either given one or named
    above with the reason."""
    silent: dict = {}
    for path in _files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in _calls_to(tree, {"InferenceRouter"}):
            if not {k.arg for k in node.keywords} & {"pool", "usage"}:
                silent[rel] = silent.get(rel, 0) + 1
    assert set(silent) == set(ROUTERS_THAT_RECORD_NOTHING), silent
    assert all(count == 1 for count in silent.values()), silent


def test_no_client_is_built_outside_the_router_except_the_probe():
    """A client built by a factory directly has no sink: its calls would go uncounted and
    no ceiling would ever see them. Only the router calls the factories, and the start-up
    probe, which is named above."""
    outside: dict = {}
    for path in _files():
        rel = path.relative_to(ROOT).as_posix()
        if rel == ROUTER_MODULE:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in _calls_to(tree, CLIENT_FACTORIES):
            outside[rel] = outside.get(rel, 0) + 1
    assert set(outside) == set(CLIENTS_BUILT_OUTSIDE_THE_ROUTER), outside
