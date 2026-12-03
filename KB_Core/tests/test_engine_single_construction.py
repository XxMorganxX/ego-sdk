"""A KnowledgeBase is constructed in exactly one place.

Every shipped process goes through kb_core.engine.Engine, so there is one way in to
migrate, size and configure. Evaluation tools and one-off scripts are not shipped
processes and are listed here as the only exceptions.
"""
import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The trees a shipped process runs code from.
SHIPPED = ("KB_Core/src", "KB_Core/dashboard", "KB_Connectors/src", "KB_MCP/src",
           "KB_Retrieval/src", "KB_Agent/src", "KB_SDK/src")
ONLY = "KB_Core/src/kb_core/engine.py"
# Evaluation harnesses and one-off scripts build their own KnowledgeBase on purpose: they
# pin a policy, a snapshot or a scratch database that no install's config describes.
TOOL_EXCEPTIONS = ("evals", "KB_Core/scripts", "KB_Retrieval/scripts", "scripts")


def _constructions(path):
    """The `KnowledgeBase(...)` call expressions in one file, by name or by attribute
    (`knowledge_base.KnowledgeBase(...)`). Parsed, not searched as text, so a mention in a
    comment, a docstring or an annotation is not a construction."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and (
        (isinstance(n.func, ast.Name) and n.func.id == "KnowledgeBase") or
        (isinstance(n.func, ast.Attribute) and n.func.attr == "KnowledgeBase"))]


def test_knowledge_base_is_constructed_only_in_the_engine():
    found = {}
    for root in SHIPPED:
        assert (REPO / root).is_dir(), root
        for path in sorted((REPO / root).rglob("*.py")):
            calls = _constructions(path)
            if calls:
                found[path.relative_to(REPO).as_posix()] = len(calls)
    assert found == {ONLY: 1}, f"KnowledgeBase( outside the engine: {sorted(set(found) - {ONLY})}"


def test_the_listed_exceptions_are_outside_every_shipped_tree():
    for tool in TOOL_EXCEPTIONS:
        assert not any(tool == s or tool.startswith(s + "/") for s in SHIPPED)
