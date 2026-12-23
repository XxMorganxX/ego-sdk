"""The helpers that moved into the engine are still reachable from the server, as the same
objects, and the server holds no second copy of any of them.

The framing of untrusted text, the size cap and the query-vector recipe live in
`kb_core.memories` so that the engine's own memory API shares them with this server. Every
name the server had for them stays importable from `kb_mcp.server`; a copy left behind
would let the two surfaces drift apart, so the server's source is read for definitions.
"""
import ast
from pathlib import Path

import kb_mcp.server as srv
from kb_core.memories import framing, query

# The server's name -> the engine's object.
MOVED = {
    "_Frame": framing.Frame,
    "FRAMED_FIELDS": framing.FRAMED_FIELDS,
    "UNTRUSTED_NOTE": framing.UNTRUSTED_NOTE,
    "_FRAME_PAIR": framing._FRAME_PAIR,
    "unframe": framing.unframe,
    "MAX_CONTENT_BYTES": query.MAX_CONTENT_BYTES,
    "_check_size": query.check_size,
    "EMBED_CLIP": query.EMBED_CLIP,
    "QueryVectors": query.QueryVectors,
    "NO_VECTORS": query.NO_VECTORS,
    "make_query_embedders": query.make_query_embedders,
}


def test_moved_names_are_still_importable_from_the_server():
    for name, engine_object in MOVED.items():
        assert getattr(srv, name) is engine_object, name


def test_the_server_defines_none_of_the_moved_names():
    tree = ast.parse(Path(srv.__file__).read_text(encoding="utf-8"))
    defined = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    engine_names = {"Frame", "check_size", "query_embedders"}
    assert defined & (set(MOVED) | engine_names) == set()


def test_the_server_builds_its_query_embedder_through_the_engine():
    """`embedders_from_env` reaches the factory only through `query_embedders`: the server
    calls neither `build_embedder` nor `make_query_embedders` itself."""
    tree = ast.parse(Path(srv.__file__).read_text(encoding="utf-8"))
    called = {node.func.id for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "query_embedders" in called
    assert called & {"build_embedder", "make_query_embedders"} == set()
