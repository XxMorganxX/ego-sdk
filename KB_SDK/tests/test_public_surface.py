"""What the `ego-os` distribution is: the names it exports, the one command it adds, the
packages it depends on, and that it changes none of the commands that already existed.

The names are loaded on first use. `import ego_os` runs before any of its modules can,
and one of the commands this package owns must never load a database driver, so an eager
re-export would make that impossible to keep."""
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import ego_os

ROOT = Path(__file__).resolve().parents[2]

NAMES = ["CategoryPreference", "ConceptPreferences", "ConfigError", "Database",
         "DescriptionPreferences", "DocumentPreferences", "Embedding", "Engine", "EngineConfig",
         "Enrichment", "EntityPreferences", "ExampleNames", "Files", "Ingest", "LoadedConfig", "Mcp",
         "Preferences", "Receiver", "Secret", "Source", "load_config"]

# Every console script of the three packages that had one before this package existed,
# with its target, copied from their pyproject files. This package adds `kb` and must
# leave each of these exactly as it was.
EXISTING_SCRIPTS = {
    "KB_Core": {
        "kb-mcp-sync": "kb_core.cli:main",
        "kb-mcp-ingestd": "kb_core.ingest.daemon:main",
        "kb-mcp-reanalyzed": "kb_core.analysis.daemon:main",
        "kb-mcp-entity-resolved": "kb_core.entity_resolve_daemon:main",
        "kb-dashboard-api": "dashboard.api.app:main",
        "kb-reset-entities": "kb_core.reset_entities:main",
        "kb-prune-instances": "kb_core.prune_instances:main",
        "kb-denoise-instances": "kb_core.denoise_instances:main",
        "kb-embed-backfill": "kb_core.embed_backfill:main",
        "kb-consolidate": "kb_core.consolidate_cli:main",
        "kb-mcp-consolidated": "kb_core.consolidate_daemon:main",
        "kb-healthcheck": "kb_core.healthcheck:main",
        "kb-tenant": "kb_core.tenant_cli:main",
        "kb-agent-gateway": "kb_core.gateway.app:main",
        "kb-backup": "kb_core.backup:main",
        "kb-entity-hygiene": "kb_core.entity_hygiene:main",
        "kb-check-publishable": "kb_core.publish.check:main",
        "kb-publish": "kb_core.publish.cli:main",
        "kb-import-pr": "kb_core.publish.import_pr:main",
        "kb-run": "kb_core.run_stack:main",
        "kb-policy": "kb_core.policy:main",
        "kb-turns-rebuild": "kb_core.turns_rebuild:main",
        "kb-library": "kb_core.library_client:main",
    },
    "KB_MCP": {"kb-mcp": "kb_mcp.server:main"},
    "KB_Agent": {"kb-agent": "kb_agent.cli:main"},
}

SIBLINGS = {
    "ego-os-core": "KB_Core",
    "ego-os-retrieval": "KB_Retrieval",
    "ego-os-mcp": "KB_MCP",
    "ego-os-connectors": "KB_Connectors",
}


def _pyproject(package: str) -> dict:
    return tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))


def _requirement_name(requirement: str) -> str:
    """The distribution a requirement names: what precedes its first version operator,
    marker or extra."""
    for index, character in enumerate(requirement):
        if character in "<>=!~ ;[":
            return requirement[:index]
    return requirement


def test_importing_the_package_loads_no_engine_code():
    code = ("import sys, ego_os\n"
            "bad = [m for m in sys.modules if m.split('.')[0] in "
            "('kb_core', 'kb_mcp', 'psycopg', 'psycopg_pool', 'pydantic', 'mcp')]\n"
            "print(bad)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_the_public_names_are_the_engine_objects():
    import kb_core.config
    import kb_core.engine
    assert sorted(ego_os.__all__) == NAMES
    assert sorted(ego_os._NAMES) == NAMES       # the list and the table it is loaded from
    assert set(NAMES) <= set(dir(ego_os))
    assert ego_os.Engine is kb_core.engine.Engine
    for name in NAMES:
        if name != "Engine":
            assert getattr(ego_os, name) is getattr(kb_core.config, name), name
    assert ego_os.__version__ == "0.1.0"
    with pytest.raises(AttributeError):
        ego_os.KnowledgeBase


def test_the_package_declares_the_kb_command_and_its_dependencies():
    project = _pyproject("KB_SDK")
    assert project["project"]["name"] == "ego-os"
    assert project["project"]["scripts"] == {"kb": "ego_os.cli:main"}
    assert {_requirement_name(r) for r in project["project"]["dependencies"]} == {
        *SIBLINGS, "mcp", "anyio", "httpx", "psycopg"}
    sources = project["tool"]["uv"]["sources"]
    assert set(sources) == set(SIBLINGS)
    for name, directory in SIBLINGS.items():
        assert sources[name] == {"path": f"../{directory}", "editable": True}, name


def test_the_package_declares_every_package_it_imports():
    """A package states what it imports. Something that only arrives through a sibling is
    there until the sibling stops needing it, and from then on this package fails at
    import in an install that resolved cleanly."""
    import ast

    declared = {_requirement_name(r).replace("-", "_")
                for r in _pyproject("KB_SDK")["project"]["dependencies"]}
    # The siblings are declared under their distribution names and imported under these.
    siblings = {"kb_core", "kb_retrieval", "kb_mcp", "kb_connectors"}
    imported: set[str] = set()
    for path in (ROOT / "KB_SDK" / "src" / "ego_os").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    third_party = imported - set(sys.stdlib_module_names) - siblings - {"ego_os"}

    assert third_party, "the scan found no import at all"
    assert third_party <= declared, sorted(third_party - declared)


def test_the_package_imports_no_private_name_of_the_engine():
    """What this package takes from the engine's packages is their public names. A name
    with a leading underscore is free to change under its own module's callers, and
    nothing in that module says another distribution relies on it."""
    import ast

    siblings = ("kb_core", "kb_retrieval", "kb_mcp", "kb_connectors")
    private = []
    for path in (ROOT / "KB_SDK" / "src" / "ego_os").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
                    and node.module.split(".")[0] in siblings):
                private += [f"{path.name}: {node.module}.{alias.name}"
                            for alias in node.names if alias.name.startswith("_")]
    assert private == []


def test_the_source_tree_holds_only_this_package():
    held = {p.name for p in (ROOT / "KB_SDK" / "src").iterdir()
            if p.name != "__pycache__" and not p.name.startswith(".")}
    assert held == {"ego_os"}


def test_the_existing_console_scripts_are_unchanged():
    assert sum(len(scripts) for scripts in EXISTING_SCRIPTS.values()) == 25
    for package, scripts in EXISTING_SCRIPTS.items():
        assert _pyproject(package)["project"]["scripts"] == scripts, package
