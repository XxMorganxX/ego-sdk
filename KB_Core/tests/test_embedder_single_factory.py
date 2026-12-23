"""Every embedder a shipped process uses is built by the one factory, for a database.

`kb_core.embedder.build_embedder` is where a vector's width and its maker are checked. A
caller that built its own client, or asked a router for the bare one, would store vectors
with neither check. So this reads the shipped trees and fails when one does.

Evaluation tools and one-off scripts measure the local model directly and are outside the
shipped trees; they are not read here.
"""
import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The trees a shipped process runs code from.
SHIPPED = ("KB_Core/src", "KB_Core/dashboard", "KB_Connectors/src", "KB_MCP/src",
           "KB_Retrieval/src", "KB_Agent/src", "KB_SDK/src")

# The two modules that turn a routing decision into a client object.
CLIENT_BUILDERS = {"KB_Core/src/kb_core/ingest/inference.py",
                   "KB_Core/src/kb_core/inference_routing.py"}
# Files still building a client of their own. Empty: every shipped tree, the MCP server's
# included, is held to the same rule.
PENDING = ()

FACTORY = "KB_Core/src/kb_core/embedder.py"
# Callers that hold an engine and ask it, which asks the factory.
THROUGH_THE_ENGINE = {"KB_Core/src/kb_core/embed_backfill.py",
                      "KB_Core/src/kb_core/entity_resolve_daemon.py"}

# name -> where its `kb` goes when passed by position (None: keyword only).
# `query_embedders` (kb_core.memories.query) is the read path's call of the factory, and
# `embedders_from_env` is the MCP server's wrapper around it; the server's one shipped
# caller hands it the tenant proxy, so each search is checked against its own database.
BOUND_TO_A_DATABASE = {"build_embedder": 1, "build_embedding_enricher": 1,
                       "build_consolidation_clients": None, "_build_enrichers": None,
                       "embedders_from_env": 1, "query_embedders": 1}


def _shipped_files():
    for root in SHIPPED:
        assert (REPO / root).is_dir(), root
        for path in sorted((REPO / root).rglob("*.py")):
            yield path.relative_to(REPO).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _called_name(call: ast.Call) -> "str | None":
    """The name a call expression calls: `f(...)` and `module.f(...)` are both `f`.
    Parsed, not searched as text, so a mention in a comment or a docstring is not a call."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _calls(tree, names):
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and _called_name(n) in names]


def test_embedding_clients_are_constructed_in_two_places():
    clients = {"HTTPInferenceClient", "OpenAICompatibleEmbeddingClient"}
    found = {rel for rel, tree in _shipped_files() if _calls(tree, clients)}
    assert found == CLIENT_BUILDERS | set(PENDING), (
        f"a client constructed outside the routing layer: "
        f"{sorted(found - CLIENT_BUILDERS - set(PENDING))}")


def test_only_the_factory_asks_a_router_for_an_embedder():
    found = {}
    for rel, tree in _shipped_files():
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "embedder"]
        if calls:
            found[rel] = calls
    assert set(found) == {FACTORY} | THROUGH_THE_ENGINE, (
        f".embedder() called outside the factory: "
        f"{sorted(set(found) - {FACTORY} - THROUGH_THE_ENGINE)}")
    for rel in THROUGH_THE_ENGINE:
        for call in found[rel]:
            receiver = call.func.value
            assert isinstance(receiver, ast.Name) and receiver.id == "engine", (
                f"{rel} asks something other than its engine for an embedder")


def _bound_kb(call: ast.Call, position: "int | None") -> "ast.expr | None":
    """The expression a call passes as `kb`, by keyword or at `position`, else None."""
    for keyword in call.keywords:
        if keyword.arg == "kb":
            return keyword.value
    if position is not None and len(call.args) > position:
        return call.args[position]
    return None


def test_every_shipped_embedder_is_bound_to_a_database():
    unbound, seen = [], set()
    for rel, tree in _shipped_files():
        for call in _calls(tree, set(BOUND_TO_A_DATABASE)):
            name = _called_name(call)
            seen.add(name)
            kb = _bound_kb(call, BOUND_TO_A_DATABASE[name])
            if kb is None or (isinstance(kb, ast.Constant) and kb.value is None):
                unbound.append(f"{rel}: {name}(...) at the call in "
                               f"{ast.unparse(call)[:60]!r}")
    assert not unbound, "an embedder built with no database to answer to:\n" + "\n".join(unbound)
    # Each name is really called somewhere: a rename would otherwise leave this test
    # passing over nothing.
    assert seen == set(BOUND_TO_A_DATABASE)
