"""This package stands on its own.

It is exported to a repository of its own and installed beside the engine, so four things
have to stay true: it imports nothing from the engine but the connector contract and the
pure helpers, it declares every third-party package it imports, every module in it imports
on a machine with no database driver (the tenant agent runs the stamp module on one), and
the constants that stored ids are derived from are exactly what they were when this code
lived inside the engine.
"""
import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from uuid import UUID

SRC = Path(__file__).resolve().parents[1] / "src" / "kb_connectors"

CORE_SURFACE = {"kb_core.connectors", "kb_core.domain", "kb_core.identity", "kb_core.paths"}
THIRD_PARTY = {"frontmatter", "pydantic"}


def test_the_package_imports_only_the_core_contract_and_its_declared_dependencies():
    """This package is exported to a repository of its own, so everything it imports has
    to be the engine's contract, its own code, or a dependency it declares."""
    seen = set()
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                seen.add(node.module)
            elif isinstance(node, ast.Import):
                seen |= {alias.name for alias in node.names}
    core = {m for m in seen if m.split(".")[0] == "kb_core"}
    other = {m.split(".")[0] for m in seen} - {"kb_core", "kb_connectors"} - sys.stdlib_module_names
    assert core <= CORE_SURFACE, core - CORE_SURFACE
    assert other == THIRD_PARTY


def test_declared_dependencies_are_what_is_imported():
    project = tomllib.loads((SRC.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    names = {re.split(r"[<>=!~ \[]", dep, maxsplit=1)[0] for dep in project["project"]["dependencies"]}
    assert names == {"ego-os-core", "python-frontmatter", "pydantic"}
    assert project["project"]["name"] == "ego-os-connectors"
    assert project["tool"]["uv"]["sources"]["ego-os-core"] == {"path": "../KB_Core", "editable": True}


def test_every_module_imports_without_a_database_driver():
    modules = ["kb_connectors", "kb_connectors.obsidian", "kb_connectors.obsidian.adapter",
               "kb_connectors.obsidian.parser", "kb_connectors.obsidian.stamp",
               "kb_connectors.vault", "kb_connectors.vault.decoder", "kb_connectors.git",
               "kb_connectors.git.history", "kb_connectors.git.tracker",
               "kb_connectors.git.identity"]
    assert {m for m in modules if m != "kb_connectors"} == {
        "kb_connectors." + ".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
        for p in SRC.rglob("*.py") if p != SRC / "__init__.py"}
    code = ("import sys; sys.modules['psycopg'] = None; sys.modules['psycopg_pool'] = None\n"
            f"import {', '.join(modules)}\nprint('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_namespaces_and_minted_ids_did_not_move_with_the_code():
    """Both namespaces are part of every stored id. A different value here would re-key
    every stamped note and every git-tracked file."""
    from kb_connectors.git.tracker import GIT_FILE_NAMESPACE
    from kb_connectors.obsidian.stamp import STAMP_NAMESPACE, mint_id
    assert STAMP_NAMESPACE == UUID("a7c0ffee-57a3-4b0b-9a5f-0b57a3b0babe")
    assert GIT_FILE_NAMESPACE == UUID("f1e2d3c4-b5a6-4978-8765-4321fedcba98")
    assert mint_id("notes/a.md") == "554ce651-f8e9-52a7-afe3-9deb987e84bf"
    from kb_connectors.obsidian import ObsidianAdapter
    from kb_connectors.vault import VaultDecoder
    assert (ObsidianAdapter.source, VaultDecoder.source) == ("obsidian", "vault")


def test_the_source_tree_holds_only_this_package():
    """Every environment that installs this package puts this directory on its import
    path, ahead of the engine's own. A second top-level package or module here could
    stand in for one of the engine's, so there is exactly one entry."""
    # A name that starts with a dot cannot be imported, and build metadata is not a module.
    entries = sorted(p.name for p in SRC.parent.iterdir()
                     if not p.name.startswith(".") and p.name != "__pycache__"
                     and not p.name.endswith(".egg-info"))
    assert entries == ["kb_connectors"]
