"""The engine and the connectors package, and which way the dependency points.

The Markdown-folder, pushed-vault and git-identity connectors live in a package of their
own, `kb_connectors` (distribution `ego-os-connectors`), which depends on this engine.
The engine therefore may never import it: it reaches a connector only through the import
path written in config, which is data. These tests pin that direction, what the old
import paths say now that the code is gone from them, what an operator is told when the
connectors are not installed, and the packaging that keeps the engine's published
metadata free of them while a checkout still installs them.
"""
import ast
import importlib
import re
import sys
import tomllib
from pathlib import Path

import pytest

from kb_core.config import ConfigError, Source
from kb_core.ingest.sources import build_source

ROOT = Path(__file__).resolve().parents[2]


def _imported(source: str) -> set[str]:
    """Every module a file imports: import statements, and a literal first argument to
    import_module or __import__. A connector named in config is imported from a string
    that is data, which is the one way the core may reach a connector."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif (isinstance(node, ast.Call) and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
              and getattr(node.func, "attr", getattr(node.func, "id", "")) in
              ("import_module", "__import__")):
            found.add(node.args[0].value)
    return found


def _hits(paths, prefix):
    return sorted(f"{path.relative_to(ROOT)} imports {module}"
                  for path in paths for module in _imported(path.read_text(encoding="utf-8"))
                  if module == prefix or module.startswith(prefix + "."))


def test_the_detector_sees_every_import_form():
    source = ("import kb_connectors.obsidian\nfrom kb_connectors.vault import VaultDecoder\n"
              "import importlib\nimportlib.import_module('kb_connectors.git')\n"
              "__import__('kb_connectors')\nname = 'kb_connectors.obsidian:ObsidianAdapter'\n")
    assert _imported(source) >= {"kb_connectors.obsidian", "kb_connectors.vault",
                                 "kb_connectors.git", "kb_connectors"}
    assert "kb_connectors.obsidian:ObsidianAdapter" not in _imported(source)


def test_nothing_under_kb_core_imports_kb_connectors():
    files = [*(ROOT / "KB_Core" / "src" / "kb_core").rglob("*.py"),
             *(ROOT / "KB_Core" / "dashboard").rglob("*.py")]
    assert len(files) > 100 and _hits(files, "kb_connectors") == []


def test_shipped_code_no_longer_imports_the_old_adapters_path():
    old = ROOT / "KB_Core" / "src" / "kb_core" / "adapters"
    files = [p for tree in ("KB_Core/src", "KB_Core/dashboard", "KB_Core/scripts", "KB_MCP/src",
                            "KB_Agent/src", "KB_Retrieval/src", "KB_Retrieval/scripts",
                            "KB_Connectors/src", "KB_SDK/src", "evals", "scripts")
             for p in (ROOT / tree).rglob("*.py") if old not in p.parents]
    assert len(files) > 100 and _hits(files, "kb_core.adapters") == []


def test_the_legacy_loader_names_connectors_by_import_path_only():
    from kb_core.config.legacy import LEGACY_CONNECTORS
    assert LEGACY_CONNECTORS == {"obsidian": "kb_connectors.obsidian:ObsidianAdapter",
                                 "webhook": "kb_core.connectors:RecordDecoder",
                                 "vault": "kb_connectors.vault:VaultDecoder"}


@pytest.mark.parametrize("old, new", [
    ("kb_core.adapters.obsidian", "kb_connectors.obsidian"),
    ("kb_core.adapters.obsidian.adapter", "kb_connectors.obsidian"),
    ("kb_core.adapters.obsidian.stamp", "kb_connectors.obsidian"),
    ("kb_core.adapters.vault.decoder", "kb_connectors.vault"),
    ("kb_core.adapters.git.identity", "kb_connectors.git")])
def test_an_old_connector_path_says_where_the_code_went(old, new):
    with pytest.raises(ImportError) as err:
        importlib.import_module(old)
    assert new in str(err.value) and "ego-os-connectors" in str(err.value)


def _hide(monkeypatch, top):
    for name in [m for m in sys.modules if m == top or m.startswith(top + ".")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, top, None)       # importing it now fails as if absent


def test_a_missing_connectors_install_is_named(monkeypatch):
    from kb_core.config.legacy import legacy_sources
    from kb_core.ingest.sources import build_sources
    _hide(monkeypatch, "kb_connectors")
    with pytest.raises(ConfigError) as err:
        build_sources(legacy_sources({"KB_OBSIDIAN_VAULT": "/Users/you/Notes"}, settings={}))
    assert err.value.field == "source.obsidian.connector"
    assert "ego-os-connectors is not installed" in err.value.message
    assert "kb_connectors.obsidian" in err.value.message and "uv sync" in err.value.message
    # The environment to sync is the one this process runs from, named, not "this package".
    assert str(Path(sys.prefix).parent) in err.value.message
    assert "this package's directory" not in err.value.message
    # A source that is switched off is never imported, so it needs no install.
    parked = Source(name="parked", connector="kb_connectors.vault:VaultDecoder", enabled=False)
    assert build_sources([parked]) == []


def test_a_missing_dependency_of_the_connectors_is_not_blamed_on_the_install(monkeypatch):
    from kb_core.ingest.sources import resolve_connector
    _hide(monkeypatch, "kb_connectors")
    monkeypatch.delitem(sys.modules, "kb_connectors")           # importable again, afresh
    _hide(monkeypatch, "frontmatter")
    with pytest.raises(ConfigError) as err:
        resolve_connector("kb_connectors.obsidian:ObsidianAdapter", field="source.notes")
    assert "is not installed" not in err.value.message and "frontmatter" in err.value.message


def test_a_package_that_is_truly_absent_is_named_as_a_missing_install(monkeypatch):
    """The failure a real environment without the distribution produces. The import stops
    at the top-level package (`No module named 'kb_absent_connectors'`), where the hidden
    package above stops one level down (`No module named 'kb_connectors.obsidian';
    'kb_connectors' is not a package`). Both have to be read as a missing install, so this
    one is pinned with a package no environment has, registered for the length of the
    test."""
    from kb_core.ingest import sources
    monkeypatch.setitem(sources._DISTRIBUTIONS, "kb_absent_connectors", "ego-os-absent")
    with pytest.raises(ConfigError) as err:
        sources.resolve_connector("kb_absent_connectors.obsidian:ObsidianAdapter",
                                  field="source.notes")
    cause = err.value.__cause__
    assert isinstance(cause, ModuleNotFoundError) and cause.name == "kb_absent_connectors"
    assert err.value.field == "source.notes.connector"
    assert "ego-os-absent is not installed" in err.value.message
    assert "kb_absent_connectors.obsidian" in err.value.message and "uv sync" in err.value.message
    assert str(Path(sys.prefix).parent) in err.value.message
    assert "this package's directory" not in err.value.message
    # A package nobody registered gets no install advice, only the import error.
    with pytest.raises(ConfigError) as err:
        sources.resolve_connector("kb_unregistered_connectors.thing:Thing", field="source.notes")
    assert "is not installed" not in err.value.message
    assert "kb_unregistered_connectors" in err.value.message


@pytest.mark.parametrize("module", ["kb_connectors.no_such_module",
                                    "kb_connectors.obsidian.no_such_module"])
def test_a_misspelt_module_of_the_installed_connectors_is_not_called_a_missing_install(module):
    """A typo in a connector path names a module that does not exist inside a package
    that does. Telling the operator to install what is already installed would hide the
    typo, so the message is the import error, which names the module as written."""
    from kb_core.ingest.sources import resolve_connector
    importlib.import_module("kb_connectors")              # installed here, as in a checkout
    with pytest.raises(ConfigError) as err:
        resolve_connector(f"{module}:Thing", field="source.notes")
    assert err.value.field == "source.notes.connector"
    assert "is not installed" not in err.value.message and module in err.value.message
    assert err.value.message.startswith(f"cannot import {module}: No module named")


def test_a_connector_module_importing_a_missing_sibling_is_not_called_a_missing_install(
        tmp_path, monkeypatch):
    """The same fault from inside the package: a module that is there imports one of its
    own package's modules that is not. The missing name still begins with the package's
    name, and the package is still installed."""
    from kb_core.ingest import sources
    package = tmp_path / "kb_fixture_connectors"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "notes.py").write_text("import kb_fixture_connectors.gone\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sources._DISTRIBUTIONS, "kb_fixture_connectors", "ego-os-fixture")
    try:
        with pytest.raises(ConfigError) as err:
            sources.resolve_connector("kb_fixture_connectors.notes:Notes", field="source.notes")
    finally:
        for name in [m for m in sys.modules if m.partition(".")[0] == "kb_fixture_connectors"]:
            del sys.modules[name]
    assert "is not installed" not in err.value.message
    assert "kb_fixture_connectors.gone" in err.value.message


def _project(package):
    return tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))


PATH_SOURCE = {"path": "../KB_Connectors", "editable": True}


def test_core_metadata_never_requires_connectors_but_a_default_sync_installs_them():
    core = _project("KB_Core")
    assert not any(dep.startswith("ego-os-connectors") for dep in core["project"]["dependencies"])
    assert core["dependency-groups"]["connectors"] == ["ego-os-connectors"]
    assert set(core["tool"]["uv"]["default-groups"]) == {"dev", "connectors"}
    assert core["tool"]["uv"]["sources"]["ego-os-connectors"] == PATH_SOURCE


@pytest.mark.parametrize("package", ["KB_MCP", "KB_Agent"])
def test_mcp_and_agent_depend_on_connectors(package):
    project = _project(package)
    # By name: one of the two pins the version it is released with, the other does not.
    names = {re.split(r"[<>=!~ ;\[]", dependency, maxsplit=1)[0]
             for dependency in project["project"]["dependencies"]}
    assert "ego-os-connectors" in names
    assert project["tool"]["uv"]["sources"]["ego-os-connectors"] == PATH_SOURCE


def test_a_connector_from_the_package_takes_the_configured_name():
    """The engine names a decoder it imported from the connectors package, and the
    records it decodes carry that name, so drains, deletes and manifests address the
    same source the nodes are stored under."""
    cfg = build_source(Source(name="team_notes", connector="kb_connectors.vault:VaultDecoder",
                              options={"layer": ""}))
    record = cfg.decoder.decode({"external_id": "n1", "rel_path": "a.md", "text": "hello"})
    assert (cfg.mode, cfg.decoder.source, record.source) == ("push", "team_notes", "team_notes")
    from kb_connectors.vault import VaultDecoder
    assert VaultDecoder.source == "vault"
