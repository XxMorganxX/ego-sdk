"""What the `ego-os` distribution is: the names it exports, the one command it adds, the
packages it depends on, that the five packages are one version pinned to each other, that
every package tells a type checker it is typed, and that it changes none of the commands
that already existed.

The second half is the contract on the public surface. `PUBLIC_SURFACE`, `KB_COMMAND` and
`MCP_TOOLS` pin what the exported names and the `kb` command look like to a caller and
which MCP tools the server registers, and the tests hold three things to each other: the
code, the stability statement in `KB_SDK/README.md` ("Public API and stability") and
`CHANGELOG.md`. Print the live surface, laid out as the pins are, with
`uv run --locked python -m tests.test_public_surface` in `KB_SDK`. `LOG_VARIABLES` pins
the two environment variables every shipped command reads for its logging, and is held to
the same three; the module does not print it. The exit statuses of `kb` are not pinned
here: the tests of each command assert them.

The names are loaded on first use. `import ego_os` runs before any of its modules can,
and one of the commands this package owns must never load a database driver, so an eager
re-export would make that impossible to keep."""
import argparse
import ast
import copy
import dataclasses
import inspect
import json
import logging
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import ego_os

ROOT = Path(__file__).resolve().parents[2]

NAMES = ["CategoryPreference", "ConceptPreferences", "ConfigError", "Database",
         "DescriptionPreferences", "DocumentPreferences", "Embedding", "Engine", "EngineConfig",
         "Enrichment", "EntityPreferences", "ExampleNames", "Files", "Ingest", "JsonFormatter",
         "LoadedConfig", "Mcp", "Preferences", "Receiver", "Secret", "Source", "Telemetry",
         "load_config"]

# The module each exported name is the object of, where that is not `kb_core.config`.
DEFINED_IN = {"Engine": "kb_core.engine", "JsonFormatter": "kb_core.logs"}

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
# The siblings an install without extras holds. `ego-os-mcp` comes with the server extra.
HEADLESS = [name for name in SIBLINGS if name != "ego-os-mcp"]
# The five packages that are released together, and the script that builds their wheels
# and checks that they are one release.
FIVE = {"ego-os": "KB_SDK", **SIBLINGS}
BUILD_WHEELS = ROOT / "KB_SDK" / "scripts" / "build_wheels.py"
# The modules that carry a `__version__` literal, by package directory.
VERSION_MODULES = {
    "KB_Core": "src/kb_core/__init__.py",
    "KB_MCP": "src/kb_mcp/__init__.py",
    "KB_Retrieval": "src/kb_retrieval/__init__.py",
}


# The example host a type checker reads against the built wheels (scripts/ci/typecheck.sh).
# The files the type check reads: the example host, and the guides' first example.
EXAMPLES = sorted((ROOT / "KB_SDK" / "examples" / "typed_host").glob("*.py"))
# What the example host may call on an engine: the members a host is meant to use.
ENGINE_MEMBERS = {"open", "migrate", "sync", "push", "close"}
# Wheel package directories that carry no `py.typed`, each with the reason.
NOT_HOST_API = {
    "KB_Core/dashboard": "the dashboard application, which a host runs and does not import; "
                         "kb_core/py.typed marks the library package of that wheel",
}


def _pyproject(package: str) -> dict:
    return tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))


def _version() -> str:
    """The one version of the five packages, read from where it is written."""
    return _pyproject("KB_SDK")["project"]["version"]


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
    import importlib
    assert sorted(ego_os.__all__) == NAMES
    assert sorted(ego_os._NAMES) == NAMES       # the list and the table it is loaded from
    assert set(NAMES) <= set(dir(ego_os))
    assert set(DEFINED_IN) < set(NAMES)
    for name in NAMES:
        module = DEFINED_IN.get(name, "kb_core.config")
        assert ego_os._NAMES[name] == module, name
        assert getattr(ego_os, name) is getattr(importlib.import_module(module), name), name
    assert ego_os.__version__ == _version()
    with pytest.raises(AttributeError):
        ego_os.KnowledgeBase


def test_the_package_declares_the_kb_command_and_its_dependencies():
    project = _pyproject("KB_SDK")
    assert project["project"]["name"] == "ego-os"
    assert project["project"]["scripts"] == {"kb": "ego_os.cli:main"}
    # Without an extra the package is headless: the engine, the search strategies and
    # the connectors. The MCP server and the mcp library are in the server extra, because
    # the mcp library requires uvicorn and starlette.
    assert {_requirement_name(r) for r in project["project"]["dependencies"]} == {
        *HEADLESS, "anyio", "httpx", "psycopg"}
    version = project["project"]["version"]
    extras = project["project"]["optional-dependencies"]
    assert {name: sorted(entries) for name, entries in extras.items()} == {
        "graph": [f"ego-os-core[graph]=={version}"],
        "server": sorted([f"ego-os-core[server]=={version}", f"ego-os-mcp=={version}",
                          next(r for r in _pyproject("KB_MCP")["project"]["dependencies"]
                               if _requirement_name(r) == "mcp")]),
        "telemetry": [f"ego-os-core[telemetry]=={version}"],
    }
    # An extra reaches a sibling as the same extra name, and the sibling declares it.
    core = _pyproject("KB_Core")["project"]["optional-dependencies"]
    assert set(extras) == set(core) == {"graph", "server", "telemetry"}
    sources = project["tool"]["uv"]["sources"]
    assert set(sources) == set(SIBLINGS)
    for name, directory in SIBLINGS.items():
        assert sources[name] == {"path": f"../{directory}", "editable": True}, name


def _check_versions(root: Path) -> subprocess.CompletedProcess:
    """`build_wheels.py --check` on the tree at `root`: it validates and builds nothing."""
    return subprocess.run([sys.executable, str(BUILD_WHEELS), "--check", "--root", str(root)],
                          capture_output=True, text=True, timeout=60)


def _copy_of_the_five(target: Path) -> Path:
    """A tree at `target` holding what the check reads and nothing else: the pyproject
    file of each of the five packages and the modules that carry a `__version__`."""
    names = [f"{directory}/pyproject.toml" for directory in FIVE.values()]
    names += [f"{directory}/{module}" for directory, module in VERSION_MODULES.items()]
    for name in names:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target / name)
    return target


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_the_five_packages_share_one_version_and_pin_each_other(tmp_path):
    """The five are released together. Each says the same version, names every sibling
    it needs as `<name>==<version>` (or `<name>[<extras>]==<version>`, from an extra of
    its own), and carries the same `__version__` where it has one.
    pip and Poetry enforce those pins, so wheels of two releases cannot be installed as
    one set. The check is the wheel build's own, so the build refuses what this refuses."""
    version = _version()
    real = _check_versions(ROOT)
    assert (real.returncode, real.stdout, real.stderr) == (0, f"{version}\n", "")

    # Read here as well, so the rule does not rest on the script alone.
    def declared(directory: str) -> list[str]:
        """Every requirement of the package, the ones its extras hold among them."""
        project = _pyproject(directory)["project"]
        return [*project["dependencies"],
                *(r for extra in project.get("optional-dependencies", {}).values()
                  for r in extra)]

    pins = {name: sorted(r for r in declared(directory) if _requirement_name(r) in FIVE)
            for name, directory in FIVE.items()}
    assert pins == {
        "ego-os": sorted([*(f"{name}=={version}" for name in HEADLESS),
                          f"ego-os-core[graph]=={version}", f"ego-os-core[server]=={version}",
                          f"ego-os-core[telemetry]=={version}", f"ego-os-mcp=={version}"]),
        "ego-os-mcp": sorted(f"{name}=={version}" for name in (
            "ego-os-core", "ego-os-retrieval", "ego-os-connectors")),
        "ego-os-retrieval": [f"ego-os-core=={version}"],
        "ego-os-connectors": [f"ego-os-core=={version}"],
        "ego-os-core": [],
    }
    for name, directory in FIVE.items():
        assert _pyproject(directory)["project"]["version"] == version, name
        # In a checkout every sibling is still taken from the directory beside it: uv
        # reads these sources and ignores the pin's version for a path source.
        sources = _pyproject(directory).get("tool", {}).get("uv", {}).get("sources", {})
        needed = {_requirement_name(r) for r in pins[name]}
        assert needed <= set(sources), (name, sorted(needed - set(sources)))
        for sibling in needed:
            assert sources[sibling] == {"path": f"../{FIVE[sibling]}", "editable": True}, (
                name, sibling)

    # An untouched copy passes, so each refusal below is the edit's doing.
    untouched = _check_versions(_copy_of_the_five(tmp_path / "untouched"))
    assert (untouched.returncode, untouched.stdout) == (0, f"{version}\n"), untouched.stderr

    other = f"{version}.post1"

    def refused(tree: Path) -> str:
        done = _check_versions(tree)
        assert done.returncode == 1 and done.stdout == "", (done.stdout, done.stderr)
        assert done.stderr.startswith("build_wheels: REFUSED "), done.stderr
        assert done.stderr.count("\n") == 1, done.stderr
        return done.stderr

    # (i) One package at another version.
    tree = _copy_of_the_five(tmp_path / "version")
    _edit(tree / "KB_Connectors" / "pyproject.toml",
          f'version = "{version}"', f'version = "{other}"')
    message = refused(tree)
    assert "KB_Connectors/pyproject.toml" in message and repr(other) in message, message

    # (ii) One sibling named without its version.
    tree = _copy_of_the_five(tmp_path / "bare")
    _edit(tree / "KB_MCP" / "pyproject.toml",
          f'"ego-os-retrieval=={version}"', '"ego-os-retrieval"')
    message = refused(tree)
    assert "KB_MCP/pyproject.toml" in message and "'ego-os-retrieval'" in message, message
    assert f"ego-os-retrieval=={version}" in message, message

    # (ii-b) The same inside an extra: a sibling's extra asked for at no version, and at
    # a range. An extra is installed like any requirement, so it carries the pin too.
    for label, loose in (("extra-bare", '"ego-os-core[graph]"'),
                         ("extra-range", f'"ego-os-core[graph]>={version}"')):
        tree = _copy_of_the_five(tmp_path / label)
        _edit(tree / "KB_SDK" / "pyproject.toml", f'"ego-os-core[graph]=={version}"', loose)
        message = refused(tree)
        assert "KB_SDK/pyproject.toml" in message and loose.strip('"') in message, message
        assert f"ego-os-core[<extras>]=={version}" in message, message

    # (iii) One `__version__` left behind.
    tree = _copy_of_the_five(tmp_path / "literal")
    _edit(tree / "KB_Retrieval" / "src" / "kb_retrieval" / "__init__.py",
          f'__version__ = "{version}"', f'__version__ = "{other}"')
    message = refused(tree)
    assert "KB_Retrieval/src/kb_retrieval/__init__.py" in message and repr(other) in message, (
        message)


def test_the_wheel_build_refuses_a_directory_in_the_tree_or_one_that_holds_wheels(tmp_path):
    """Build output never lands in the repository, and one directory of wheels is one
    build. Both refusals come before anything is built, so nothing is left behind."""
    def refused(out: Path) -> str:
        done = subprocess.run([sys.executable, str(BUILD_WHEELS), "--out-dir", str(out)],
                              cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert done.returncode == 1 and done.stdout == "", (done.stdout, done.stderr)
        assert done.stderr.startswith("build_wheels: REFUSED "), done.stderr
        assert done.stderr.count("\n") == 1, done.stderr
        return done.stderr

    inside = ROOT / "KB_SDK" / "wheels-of-a-test"
    assert not inside.exists()
    assert "is inside the repository" in refused(inside)
    assert not inside.exists()

    held = tmp_path / "held"
    held.mkdir()
    (held / "orchard_desk-1.0-py3-none-any.whl").write_bytes(b"")
    assert "already holds orchard_desk-1.0-py3-none-any.whl" in refused(held)
    assert sorted(path.name for path in held.iterdir()) == ["orchard_desk-1.0-py3-none-any.whl"]


def test_every_wheel_package_is_marked_typed():
    """A type checker reads an installed package's annotations only when the package
    holds a `py.typed` file. Each package directory a wheel is built from holds one, so
    the wheel does: the build ships every file of those directories."""
    marked, unmarked, excused = [], [], []
    for pyproject in sorted(ROOT.glob("*/pyproject.toml")):
        directory = pyproject.parent.name
        wheel = (_pyproject(directory).get("tool", {}).get("hatch", {}).get("build", {})
                 .get("targets", {}).get("wheel", {}))
        for package in wheel.get("packages", []):
            name = f"{directory}/{package}"
            assert (ROOT / name).is_dir(), name
            if name in NOT_HOST_API:
                assert not (ROOT / name / "py.typed").exists(), (name, NOT_HOST_API[name])
                excused.append(name)
            elif (ROOT / name / "py.typed").is_file():
                marked.append(name)
            else:
                unmarked.append(name)
    assert unmarked == []
    # The five are always here; a tree may hold further packages, and they are held to
    # the same rule above.
    assert {"KB_Core/src/kb_core", "KB_Connectors/src/kb_connectors",
            "KB_Retrieval/src/kb_retrieval", "KB_MCP/src/kb_mcp",
            "KB_SDK/src/ego_os"} <= set(marked), marked
    # Each exception names a package directory a wheel is really built from: an entry
    # left behind after a rename would excuse nothing.
    assert excused == sorted(NOT_HOST_API)


def test_the_module_getattr_is_hidden_from_a_type_checker():
    """The names are loaded by a module-level `__getattr__`. A type checker that sees one
    types every name the module does not declare as that function's result, so a misspelt
    import would pass. It is therefore defined only where `TYPE_CHECKING` is false, and
    the type check's first canary fails when that stops being so."""
    import ast

    tree = ast.parse((ROOT / "KB_SDK" / "src" / "ego_os" / "__init__.py").read_text(
        encoding="utf-8"))
    at_top = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert "__getattr__" not in at_top
    guarded = [inner.name for node in tree.body
               if isinstance(node, ast.If) and ast.unparse(node.test) == "not TYPE_CHECKING"
               for inner in node.body if isinstance(inner, ast.FunctionDef)]
    assert guarded == ["__getattr__"]
    # And it still answers when the module runs.
    assert callable(vars(ego_os)["__getattr__"])


def test_the_type_check_reads_the_host_and_the_first_example():
    assert [path.name for path in EXAMPLES] == ["first_sync.py", "host.py"]


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.name)
def test_the_example_host_imports_only_public_names(example):
    """An example is the caller the type check stands for, so it may lean on nothing a
    host is not meant to use: it imports the standard library and public names of
    `ego_os`, calls only the engine members in `ENGINE_MEMBERS`, and never reaches
    through `engine.kb` or reads a field of a result whose type `ego_os` does not export.
    Nor is it written in a spelling a checker refuses."""
    import ast

    tree = ast.parse(example.read_text(encoding="utf-8"))
    taken: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module, ast.unparse(node)
            if node.module == "ego_os":
                taken |= {alias.name for alias in node.names}
            else:
                assert node.module.split(".")[0] in sys.stdlib_module_names, node.module
    assert {"Engine", "EngineConfig"} <= taken, sorted(taken)
    assert taken <= {*ego_os.__all__, "__version__"}, sorted(taken - set(ego_os.__all__))

    attributes = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
    assert not {node.attr for node in attributes} & {"kb", "upserted"}
    on_engine = {node.attr for node in attributes
                 if isinstance(node.value, ast.Name) and node.value.id in ("engine", "Engine")}
    assert {"open", "migrate"} <= on_engine <= ENGINE_MEMBERS, sorted(on_engine)
    keywords = {keyword.arg for node in ast.walk(tree) if isinstance(node, ast.Call)
                for keyword in node.keywords}
    assert "source" in keywords and "sources" not in keywords, sorted(map(str, keywords))


def test_the_package_declares_every_package_it_imports():
    """A package states what it imports. Something that only arrives through a sibling is
    there until the sibling stops needing it, and from then on this package fails at
    import in an install that resolved cleanly."""
    import ast

    # Declared as a dependency or in an extra: what an extra brings (the mcp library) is
    # imported only by the commands that refuse to run without that extra.
    project = _pyproject("KB_SDK")["project"]
    declared = {_requirement_name(r).replace("-", "_")
                for r in [*project["dependencies"],
                          *(r for extra in project["optional-dependencies"].values()
                            for r in extra)]}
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


def _import_names(requirements: list[str]) -> set[str]:
    """The import name of what each requirement installs. It is the distribution's own
    name, except for the MCP server and the OpenTelemetry API, whose top-level name is the
    namespace `opentelemetry`; the engine itself is not something an extra adds."""
    names = {_requirement_name(r) for r in requirements} - {"ego-os-core"}
    renamed = {"ego-os-mcp": "kb_mcp", "opentelemetry-api": "opentelemetry"}
    return {renamed.get(name, name.replace("-", "_")) for name in names}


def test_the_extras_table_is_what_the_packages_declare():
    """`kb_core.extras.EXTRAS` is the one list of what each extra brings, and every
    missing-extra check reads it. It holds, for each extra of `ego-os`, exactly what that
    extra and the engine's extra of the same name declare, so a package moved into or out
    of an extra cannot leave a check looking for the wrong module."""
    from kb_core import extras

    sdk = _pyproject("KB_SDK")["project"]["optional-dependencies"]
    core = _pyproject("KB_Core")["project"]["optional-dependencies"]
    assert set(extras.EXTRAS) == set(sdk)
    for extra, modules in extras.EXTRAS.items():
        assert len(modules) == len(set(modules)), extra
        assert set(modules) == _import_names(sdk[extra]) | _import_names(core[extra]), extra
    # The engine's own extra is the part of the table a caller in kb_core may ask for.
    assert _import_names(core["server"]) == {"fastapi", "starlette", "uvicorn"}
    assert _import_names(core["graph"]) == {"igraph", "leidenalg"}
    assert _import_names(core["telemetry"]) == {"opentelemetry"}


def test_the_readme_names_the_extras_the_package_declares():
    """An extra is a name a host writes in its requirement, so it is public: the
    stability section lists exactly the ones the package declares, and the install
    section says what each adds."""
    readme = README.read_text(encoding="utf-8")
    declared = sorted(_pyproject("KB_SDK")["project"]["optional-dependencies"])
    named = _marked_names(readme, "extras")
    assert sorted(named) == declared and len(named) == len(set(named)), (named, declared)
    stability = readme.split(f"\n## {ANNOUNCED_UNDER}\n", 1)[1].split("\n## ", 1)[0]
    assert "<!-- extras:start -->" in stability
    installing = readme.split("\n## Installing\n", 1)[1].split("\n### ", 1)[0]
    for extra in declared:
        assert f"| `{extra}` |" in installing, extra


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


# --- The public surface: its pin, the stability statement and the changelog ----------------

README = ROOT / "KB_SDK" / "README.md"
CHANGELOG = ROOT / "CHANGELOG.md"
# Where a change to the surface is announced: this subsection of the changelog's
# `## Unreleased` section.
ANNOUNCED_UNDER = "Public API and stability"

_MISSING = object()


def _schema_types(schema: dict) -> list[str]:
    """The JSON types a schema accepts, sorted. A reference to another model is that
    model's name, and a list is `array[...]` of what it holds."""
    if "$ref" in schema:
        return [schema["$ref"].rsplit("/", 1)[-1]]
    for many in ("anyOf", "oneOf", "allOf"):
        if many in schema:
            return sorted({name for part in schema[many] for name in _schema_types(part)})
    kind = schema.get("type")
    if kind == "array":
        return ["array[" + " | ".join(_schema_types(schema.get("items", {}))) + "]"]
    if isinstance(kind, list):
        return sorted(kind)
    return ["any" if kind is None else kind]


def _describe_model(model: type) -> dict:
    """A config model as a caller and a `kb.toml` see it. Per field, under the keyword that
    is written (the alias where there is one): whether it is required, the JSON types it
    takes, the values it is limited to, and its default as JSON. A field that is not
    required and shows no default is a table that starts from its own defaults: the model
    its type names, or an empty table. Read from the model's fields and its JSON schema,
    never from its signature, whose text holds the addresses of default factories and
    differs on every run."""
    properties = model.model_json_schema().get("properties", {})
    fields = {}
    for name, field in model.model_fields.items():
        keyword = field.alias or name
        schema = properties[keyword]
        entry: dict = {"required": field.is_required(), "types": _schema_types(schema)}
        if "enum" in schema:
            entry["choices"] = sorted(schema["enum"])
        if "default" in schema:
            entry["default"] = schema["default"]
        fields[keyword] = entry
    return {"kind": "model", "fields": fields}


def _describe_member(owner: type, name: str) -> dict:
    """One member of a class: what kind of thing it is, the signature of a callable, and
    the type a property returns."""
    raw = inspect.getattr_static(owner, name)
    if isinstance(raw, property):
        returns = inspect.signature(raw.fget).return_annotation
        return {"kind": "property",
                "returns": returns if isinstance(returns, str) else inspect.formatannotation(returns)}
    if isinstance(raw, (classmethod, staticmethod)):
        kind = "classmethod" if isinstance(raw, classmethod) else "staticmethod"
        return {"kind": kind, "signature": str(inspect.signature(getattr(owner, name)))}
    if inspect.isfunction(raw):
        return {"kind": "method", "signature": str(inspect.signature(raw))}
    return {"kind": "attribute"}


def _member_names(cls: type) -> list[str]:
    """The public members a class defines or inherits from a class of ours, with a
    dataclass's fields. What a builtin base brings is left out: it follows the Python
    version, not this package."""
    names = {name for base in cls.__mro__ if base.__module__ != "builtins"
             for name in vars(base) if not name.startswith("_")}
    if dataclasses.is_dataclass(cls):
        names |= {field.name for field in dataclasses.fields(cls)}
    return sorted(names)


def _describe_surface() -> dict:
    """Every exported name as its caller sees it. Every member of `Engine` is here, so any
    change to one is noticed; which of them are promised is the README's to say."""
    surface = {}
    for name in sorted(ego_os.__all__):
        thing = getattr(ego_os, name)
        if name == "Engine":
            members = sorted({*_member_names(thing), "__enter__", "__exit__"})
            surface[name] = {"kind": "class",
                             "members": {member: _describe_member(thing, member)
                                         for member in members}}
        elif isinstance(thing, type) and hasattr(thing, "model_json_schema"):
            surface[name] = _describe_model(thing)
        elif isinstance(thing, type):
            kind = ("exception" if issubclass(thing, BaseException)
                    else "dataclass" if dataclasses.is_dataclass(thing) else "class")
            surface[name] = {"kind": kind, "signature": str(inspect.signature(thing)),
                             "members": _member_names(thing)}
        else:
            surface[name] = {"kind": "function", "signature": str(inspect.signature(thing))}
    return surface


def _describe_command() -> dict:
    """The `kb` command line as its parser builds it: under `kb` and under each
    subcommand path, the options as they are spelt (with the value an option takes) and
    the positional arguments in order."""
    import ego_os.cli

    def positional(action: argparse.Action) -> str:
        name = action.metavar or action.dest
        shapes = {None: name, "?": f"[{name}]", "*": f"[{name} ...]",
                  "+": f"{name} [{name} ...]"}
        return shapes.get(action.nargs, f"{name}{{{action.nargs}}}")

    def walk(parser: argparse.ArgumentParser, path: str, found: dict) -> dict:
        options, positionals = [], []
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for word, child in action.choices.items():
                    walk(child, f"{path} {word}", found)
            elif action.option_strings:
                spelt = ", ".join(action.option_strings)
                value = "" if action.nargs == 0 else f" {action.metavar or action.dest.upper()}"
                options.append(spelt + value)
            else:
                positionals.append(positional(action))
        found[path] = {"options": sorted(options), "positionals": positionals}
        return found

    return dict(sorted(walk(ego_os.cli._parser(), "kb", {}).items()))


def _describe_tools() -> list[str]:
    """The names of the MCP tools the server registers, sorted. They are read from the
    server's own registry, which holds every tool whatever a listener hides or a database
    switches off. The server is built over no database: it then cannot publish its tool
    list to one and says so in a log line, which is kept quiet here."""
    from kb_mcp.server import build_server

    log = logging.getLogger("kb_mcp.server")
    level = log.level
    log.setLevel(logging.CRITICAL)
    try:
        server = build_server(None)
    finally:
        log.setLevel(level)
    return sorted(tool.name for tool in server._tool_manager.list_tools())


_WIDTH = 100


def _as_source(value: object, indent: int = 0, lead: int = 0) -> str:
    """`value` as Python source, laid out as the pins below are: on one line where it
    fits, else one item to a line, and a long string as adjacent pieces."""
    room = _WIDTH - indent - lead
    if isinstance(value, str):
        whole = json.dumps(value, ensure_ascii=False)
        # A signature is broken between its parameters, never inside one.
        pieces = re.split(r"(?<=, )(?=\*|\w+: )", value)
        if len(whole) <= room or len(pieces) == 1:
            return whole
        pad = " " * (indent + 4)
        lines, line = [], ""
        for piece in pieces:
            if line and len(json.dumps(line + piece, ensure_ascii=False)) > _WIDTH - indent - 6:
                lines.append(line)
                line = ""
            line += piece
        lines.append(line)
        return ("(\n" + "\n".join(pad + json.dumps(part, ensure_ascii=False) for part in lines)
                + ")")
    if isinstance(value, dict):
        opening, closing = "{", "}"
        flat = [f"{json.dumps(key)}: {_as_source(item, 0, -10**6)}" for key, item in value.items()]
        deep = [f"{json.dumps(key)}: {_as_source(item, indent + 4, len(json.dumps(key)) + 3)}"
                for key, item in value.items()]
    elif isinstance(value, list):
        opening, closing = "[", "]"
        flat = [_as_source(item, 0, -10**6) for item in value]
        deep = [_as_source(item, indent + 4, 1) for item in value]
    else:
        return repr(value)
    one_line = opening + ", ".join(flat) + closing
    if len(one_line) <= room:
        return one_line
    pad = " " * (indent + 4)
    return opening + "\n" + "".join(f"{pad}{item},\n" for item in deep) + " " * indent + closing


def _changed_keys(surface: dict, command: dict, tools: list[str], baseline_surface: dict,
                  baseline_command: dict, baseline_tools: list[str]) -> list[str]:
    """The keys at which a surface differs from a baseline, sorted: an entry that changed,
    or one that only one side has. A key is an exported name, `Engine.<member>` for a
    member of `Engine` (and `Engine` for the class itself), `kb` for the command's own
    options, `kb <subcommand path>` for a subcommand's, and the name of an MCP tool that
    only one side registers."""
    keys: set[str] = set(tools) ^ set(baseline_tools)
    for name in {*surface, *baseline_surface}:
        now, then = surface.get(name, _MISSING), baseline_surface.get(name, _MISSING)
        if name != "Engine":
            if now != then:
                keys.add(name)
            continue
        members_now = {} if now is _MISSING else now.get("members", {})
        members_then = {} if then is _MISSING else then.get("members", {})
        keys |= {f"Engine.{member}" for member in {*members_now, *members_then}
                 if members_now.get(member, _MISSING) != members_then.get(member, _MISSING)}
        rest_now, rest_then = (
            entry if entry is _MISSING else {k: v for k, v in entry.items() if k != "members"}
            for entry in (now, then))
        if rest_now != rest_then:
            keys.add("Engine")
    keys |= {path for path in {*command, *baseline_command}
             if command.get(path, _MISSING) != baseline_command.get(path, _MISSING)}
    return sorted(keys)


def _announcements(changelog_text: str) -> str:
    """The text under `### Public API and stability` in the changelog's `## Unreleased`
    section, without its fenced blocks and with its line breaks folded. Nothing else in
    the changelog announces a change to the surface: the rest of `Unreleased` already
    names several keys in passing (`kb serve`, `Engine.open`), and a release's own
    section describes what has shipped."""
    kept: list[str] = []
    unreleased = announcing = fenced = False
    for line in changelog_text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif fenced:
            continue
        elif line.startswith("## "):
            unreleased, announcing = line.strip() == "## Unreleased", False
        elif line.startswith("### "):
            announcing = unreleased and line.strip() == f"### {ANNOUNCED_UNDER}"
        elif announcing:
            kept.append(line)
    return " ".join(" ".join(kept).split())


def _unannounced(keys: list[str], changelog_text: str) -> list[str]:
    """The keys the changelog does not announce: those not written in backticks, alone,
    under `### Public API and stability` in `## Unreleased`."""
    named = set(re.findall(r"`([^`]+)`", _announcements(changelog_text)))
    return [key for key in keys if key not in named]


def _marked_names(text: str, marker: str) -> list[str]:
    """The backticked names between the README's two comment lines for `marker`."""
    found = re.findall(rf"^<!-- {marker}:start -->\n(.*?)^<!-- {marker}:end -->$", text,
                       flags=re.DOTALL | re.MULTILINE)
    assert len(found) == 1, f"expected one {marker} list, found {len(found)}"
    return re.findall(r"`([^`]+)`", found[0])


def _synopsis_lines(text: str) -> list[str]:
    """The lines of a synopsis of the command: those that begin with `kb `, with runs of
    spaces folded."""
    return [" ".join(line.split()) for line in text.splitlines() if line.strip().startswith("kb ")]


_HOW_TO_CHANGE = (
    "The public surface is not what this file pins. If the change is meant, make all of "
    "these in the same change: (1) update PUBLIC_SURFACE, KB_COMMAND, MCP_TOOLS or "
    "LOG_VARIABLES here; (2) "
    "update the "
    "section 'Public API and stability' of KB_SDK/README.md where it lists what changed; "
    f"(3) name every key that changed, in backticks, under '### {ANNOUNCED_UNDER}' in the "
    "'## Unreleased' section of CHANGELOG.md. Leave BASELINE_SURFACE, BASELINE_COMMAND, "
    "BASELINE_MCP_TOOLS and BASELINE_LOG_VARIABLES alone: they are replaced only when a "
    "release is cut. To print the "
    "live surface laid "
    "out as the pins are: cd KB_SDK && uv run --locked python -m tests.test_public_surface")


# What a caller of the exported names sees. `_describe_surface` builds it from the code.
PUBLIC_SURFACE = {
    "CategoryPreference": {
        "kind": "model",
        "fields": {
            "name": {"required": True, "types": ["string"]},
            "kind": {"required": True, "types": ["string"]},
            "description": {"required": True, "types": ["string"]},
        },
    },
    "ConceptPreferences": {
        "kind": "model",
        "fields": {
            "name_max_words": {"required": False, "types": ["integer"], "default": 6},
            "description_sentences": {"required": False, "types": ["integer"], "default": 2},
            "emphasize": {"required": False, "types": ["null", "string"], "default": None},
        },
    },
    "ConfigError": {
        "kind": "exception",
        "signature": "(field: 'str', message: 'str') -> 'None'",
        "members": [],
    },
    "Database": {
        "kind": "model",
        "fields": {
            "url": {
                "required": False,
                "types": ["object"],
                "default": "<secret:env KB_DATABASE_URL>",
            },
            "schema": {"required": False, "types": ["string"], "default": "kb"},
            "mode": {
                "required": False,
                "types": ["string"],
                "choices": ["integrated", "managed"],
                "default": "managed",
            },
            "migrate": {
                "required": False,
                "types": ["string"],
                "choices": ["auto", "manual"],
                "default": "auto",
            },
        },
    },
    "DescriptionPreferences": {
        "kind": "model",
        "fields": {
            "max_chars": {"required": False, "types": ["integer"], "default": 120},
            "lead_with": {"required": False, "types": ["null", "string"], "default": None},
        },
    },
    "DocumentPreferences": {
        "kind": "model",
        "fields": {"kinds": {"required": False, "types": ["array[string]"], "default": []}},
    },
    "Embedding": {
        "kind": "model",
        "fields": {"enabled": {"required": False, "types": ["boolean"], "default": False}},
    },
    "Engine": {
        "kind": "class",
        "members": {
            "__enter__": {"kind": "method", "signature": "(self) -> 'Engine'"},
            "__exit__": {"kind": "method", "signature": "(self, *exc: 'object') -> 'None'"},
            "close": {"kind": "method", "signature": "(self) -> 'None'"},
            "config": {"kind": "property", "returns": "EngineConfig"},
            "config_file": {"kind": "property", "returns": "Path | None"},
            "database_mode": {"kind": "property", "returns": "str"},
            "dsn": {"kind": "property", "returns": "str"},
            "embedder": {
                "kind": "method",
                "signature": (
                    "(self, *, timeout: 'float | None' = None, "
                    "writes: 'bool' = True) -> 'Embedder'"),
            },
            "env": {"kind": "property", "returns": "Mapping[str, str]"},
            "kb": {"kind": "property", "returns": "KnowledgeBase"},
            "llm_passes": {"kind": "property", "returns": "bool"},
            "migrate": {"kind": "method", "signature": "(self) -> 'list[str]'"},
            "open": {
                "kind": "classmethod",
                "signature": (
                    "(config: 'EngineConfig | LoadedConfig | None' = None, *, "
                    "dsn: 'str | None' = None, pool: 'ConnectionPool | None' = None, "
                    "max_size: 'int | None' = None, min_size: 'int | None' = None, "
                    "policy: 'Policy | None' = None, "
                    "env: 'Mapping[str, str] | None' = None) -> 'Engine'"),
            },
            "policy": {"kind": "property", "returns": "Policy"},
            "pool": {"kind": "property", "returns": "ConnectionPool"},
            "push": {
                "kind": "method",
                "signature": (
                    "(self, source: 'str', *, external_id: 'str | None', payload: 'dict', "
                    "event_type: 'str' = 'upsert') -> 'int'"),
            },
            "schema": {"kind": "property", "returns": "str"},
            "sources": {"kind": "method", "signature": "(self) -> 'list[SourceConfig]'"},
            "sync": {
                "kind": "method",
                "signature": (
                    "(self, name: 'str', *, prune: 'bool | None' = None, "
                    "dry_run: 'bool' = False) -> 'SyncResult'"),
            },
        },
    },
    "EngineConfig": {
        "kind": "model",
        "fields": {
            "database": {"required": False, "types": ["Database"]},
            "source": {"required": False, "types": ["array[Source]"], "default": []},
            "ingest": {"required": False, "types": ["Ingest"]},
            "mcp": {"required": False, "types": ["Mcp"]},
            "embedding": {"required": False, "types": ["Embedding"]},
            "enrichment": {"required": False, "types": ["Enrichment"]},
            "telemetry": {"required": False, "types": ["Telemetry"]},
            "files": {"required": False, "types": ["Files"]},
            "preferences": {"required": False, "types": ["Preferences"]},
        },
    },
    "Enrichment": {
        "kind": "model",
        "fields": {"llm_passes": {"required": False, "types": ["boolean"], "default": False}},
    },
    "EntityPreferences": {
        "kind": "model",
        "fields": {
            "categories": {
                "required": False,
                "types": ["array[CategoryPreference]"],
                "default": [],
            },
            "prioritize": {"required": False, "types": ["array[string]"], "default": []},
            "deprioritize": {"required": False, "types": ["array[string]"], "default": []},
            "examples": {"required": False, "types": ["ExampleNames"]},
        },
    },
    "ExampleNames": {
        "kind": "model",
        "fields": {
            "durable": {"required": False, "types": ["array[string]"], "default": []},
            "local": {"required": False, "types": ["array[string]"], "default": []},
            "not_durable": {"required": False, "types": ["array[string]"], "default": []},
        },
    },
    "Files": {
        "kind": "model",
        "fields": {
            "policy": {"required": False, "types": ["null", "string"], "default": None},
            "inference": {"required": False, "types": ["null", "string"], "default": None},
            "enrichment": {"required": False, "types": ["null", "string"], "default": None},
        },
    },
    "Ingest": {
        "kind": "model",
        "fields": {
            "tick": {"required": False, "types": ["number", "string"], "default": 20.0},
            "receiver": {"required": False, "types": ["Receiver"]},
        },
    },
    "JsonFormatter": {
        "kind": "class",
        "signature": "() -> 'None'",
        "members": [
            "converter",
            "default_msec_format",
            "default_time_format",
            "format",
            "formatException",
            "formatMessage",
            "formatStack",
            "formatTime",
            "usesTime",
        ],
    },
    "LoadedConfig": {
        "kind": "dataclass",
        "signature": (
            "(config: 'EngineConfig', provenance: 'Mapping[str, str]', "
            "notices: 'tuple[str, ...]', path: 'Path | None', "
            "source_origin: 'str' = 'legacy') -> None"),
        "members": ["config", "legacy", "notices", "path", "provenance", "source_origin"],
    },
    "Mcp": {
        "kind": "model",
        "fields": {
            "transport": {
                "required": False,
                "types": ["string"],
                "choices": ["http", "sse", "stdio", "streamable-http"],
                "default": "stdio",
            },
            "host": {"required": False, "types": ["string"], "default": "127.0.0.1"},
            "port": {"required": False, "types": ["integer"], "default": 3000},
        },
    },
    "Preferences": {
        "kind": "model",
        "fields": {
            "domain": {"required": False, "types": ["null", "string"], "default": None},
            "entities": {"required": False, "types": ["EntityPreferences"]},
            "descriptions": {"required": False, "types": ["DescriptionPreferences"]},
            "concepts": {"required": False, "types": ["ConceptPreferences"]},
            "documents": {"required": False, "types": ["DocumentPreferences"]},
        },
    },
    "Receiver": {
        "kind": "model",
        "fields": {
            "enabled": {"required": False, "types": ["boolean"], "default": False},
            "host": {"required": False, "types": ["string"], "default": "127.0.0.1"},
            "port": {"required": False, "types": ["integer"], "default": 8030},
            "secret": {
                "required": False,
                "types": ["object"],
                "default": "<secret:env KB_INGEST_SECRET>",
            },
        },
    },
    "Secret": {
        "kind": "class",
        "signature": "(*, env_name: 'str | None' = None, literal: 'str | None' = None) -> 'None'",
        "members": ["env", "env_name", "require", "resolve", "value"],
    },
    "Source": {
        "kind": "model",
        "fields": {
            "name": {"required": True, "types": ["string"]},
            "connector": {"required": True, "types": ["string"]},
            "every": {"required": False, "types": ["number", "string"], "default": "5m"},
            "enrich": {"required": False, "types": ["boolean"], "default": True},
            "enabled": {"required": False, "types": ["boolean"], "default": True},
            "prune": {"required": False, "types": ["boolean", "null"], "default": None},
            "options": {"required": False, "types": ["object"]},
        },
    },
    "Telemetry": {
        "kind": "model",
        "fields": {"enabled": {"required": False, "types": ["boolean"], "default": False}},
    },
    "load_config": {
        "kind": "function",
        "signature": (
            "(path: 'str | os.PathLike | None' = None, *, "
            "env: 'Mapping[str, str] | None' = None, "
            "overrides: 'Mapping[str, Any] | None' = None) -> 'LoadedConfig'"),
    },
}

# What the `kb` command line takes. `_describe_command` builds it from the parser.
KB_COMMAND = {
    "kb": {"options": ["--version", "-h, --help"], "positionals": []},
    "kb config": {"options": ["-h, --help"], "positionals": []},
    "kb config check": {"options": ["--config PATH", "-h, --help"], "positionals": ["[PATH]"]},
    "kb config show": {
        "options": ["--config PATH", "--json", "--prompt NAME", "--prompts", "-h, --help"],
        "positionals": ["[PATH]"],
    },
    "kb init": {
        "options": [
            "--config PATH", "--database-url-env NAME", "--embed {openai-compatible,none}",
            "--embed-dimensions N", "--embed-model MODEL", "--force", "--key-env NAME",
            "--llm {openai-compatible,anthropic,claude-code,none}", "--llm-model MODEL",
            "--url URL",
            "-h, --help",
        ],
        "positionals": [],
    },
    "kb mcp": {
        "options": ["--attach", "--config PATH", "--url URL", "--wait SECONDS", "-h, --help"],
        "positionals": [],
    },
    "kb migrate": {"options": ["--config PATH", "--list", "-h, --help"], "positionals": []},
    "kb serve": {
        "options": ["--config PATH", "--except A,B", "--only A,B", "-h, --help"],
        "positionals": [],
    },
    "kb sync": {
        "options": ["--config PATH", "--dry-run", "--no-prune", "-h, --help"],
        "positionals": ["SOURCE"],
    },
    "kb usage": {
        "options": ["--config PATH", "--days N", "--json", "-h, --help"],
        "positionals": [],
    },
}

# The MCP tools the server registers, by name. `_describe_tools` reads them from the
# server. Only the names are pinned: a tool's parameters and results are not public.
MCP_TOOLS = [
    "add_memory",
    "approve_merge",
    "concept",
    "delete_agent",
    "delete_memory",
    "delete_skill",
    "entity_activity",
    "expand",
    "find_entity",
    "get_agent",
    "get_entity",
    "get_memory",
    "get_skill",
    "get_skill_file",
    "list_concepts",
    "list_doc_kinds",
    "list_memories",
    "list_merge_suggestions",
    "list_pending_reviews",
    "move_memory",
    "reject_merge",
    "review_agent",
    "review_skill",
    "search_agents",
    "search_graph",
    "search_memories",
    "search_skills",
    "set_importance",
    "sync_source",
    "update_memory",
    "upsert_agent",
    "upsert_skill",
]

# The environment variables every shipped command reads to set up its logging, with the
# values each takes and what an unset one means. They are not part of what the module
# prints: the code's own table is `kb_core.logs.ENVIRONMENT`, and
# `test_the_log_variables_are_the_pinned_ones` holds this pin, that table, the README's
# list and the changelog to each other.
LOG_VARIABLES = {
    "KB_LOG_FORMAT": {"values": ["text", "json"], "default": "text"},
    "KB_LOG_LEVEL": {"values": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                     "default": None},
}

# The surface the stability statement was written over, or the last release that shipped
# ego_os. Replace these only in the change that cuts a release. A change to the surface
# edits PUBLIC_SURFACE, KB_COMMAND, MCP_TOOLS or LOG_VARIABLES, never these.
BASELINE_SURFACE = {
    "CategoryPreference": {
        "kind": "model",
        "fields": {
            "name": {"required": True, "types": ["string"]},
            "kind": {"required": True, "types": ["string"]},
            "description": {"required": True, "types": ["string"]},
        },
    },
    "ConceptPreferences": {
        "kind": "model",
        "fields": {
            "name_max_words": {"required": False, "types": ["integer"], "default": 6},
            "description_sentences": {"required": False, "types": ["integer"], "default": 2},
            "emphasize": {"required": False, "types": ["null", "string"], "default": None},
        },
    },
    "ConfigError": {
        "kind": "exception",
        "signature": "(field: 'str', message: 'str') -> 'None'",
        "members": [],
    },
    "Database": {
        "kind": "model",
        "fields": {
            "url": {
                "required": False,
                "types": ["object"],
                "default": "<secret:env KB_DATABASE_URL>",
            },
            "schema": {"required": False, "types": ["string"], "default": "kb"},
            "mode": {
                "required": False,
                "types": ["string"],
                "choices": ["integrated", "managed"],
                "default": "managed",
            },
        },
    },
    "DescriptionPreferences": {
        "kind": "model",
        "fields": {
            "max_chars": {"required": False, "types": ["integer"], "default": 120},
            "lead_with": {"required": False, "types": ["null", "string"], "default": None},
        },
    },
    "DocumentPreferences": {
        "kind": "model",
        "fields": {"kinds": {"required": False, "types": ["array[string]"], "default": []}},
    },
    "Embedding": {
        "kind": "model",
        "fields": {"enabled": {"required": False, "types": ["boolean"], "default": True}},
    },
    "Engine": {
        "kind": "class",
        "members": {
            "__enter__": {"kind": "method", "signature": "(self) -> 'Engine'"},
            "__exit__": {"kind": "method", "signature": "(self, *exc: 'object') -> 'None'"},
            "close": {"kind": "method", "signature": "(self) -> 'None'"},
            "config": {"kind": "property", "returns": "EngineConfig"},
            "config_file": {"kind": "property", "returns": "Path | None"},
            "database_mode": {"kind": "property", "returns": "str"},
            "dsn": {"kind": "property", "returns": "str"},
            "embedder": {
                "kind": "method",
                "signature": (
                    "(self, *, timeout: 'float | None' = None, "
                    "writes: 'bool' = True) -> 'Embedder'"),
            },
            "env": {"kind": "property", "returns": "Mapping[str, str]"},
            "kb": {"kind": "property", "returns": "KnowledgeBase"},
            "llm_passes": {"kind": "property", "returns": "bool"},
            "migrate": {"kind": "method", "signature": "(self) -> 'list[str]'"},
            "open": {
                "kind": "classmethod",
                "signature": (
                    "(config: 'EngineConfig | LoadedConfig | None' = None, *, "
                    "dsn: 'str | None' = None, pool: 'ConnectionPool | None' = None, "
                    "max_size: 'int | None' = None, min_size: 'int | None' = None, "
                    "policy: 'Policy | None' = None, "
                    "env: 'Mapping[str, str] | None' = None) -> 'Engine'"),
            },
            "policy": {"kind": "property", "returns": "Policy"},
            "pool": {"kind": "property", "returns": "ConnectionPool"},
            "push": {
                "kind": "method",
                "signature": (
                    "(self, source: 'str', *, external_id: 'str | None', payload: 'dict', "
                    "event_type: 'str' = 'upsert') -> 'int'"),
            },
            "schema": {"kind": "property", "returns": "str"},
            "sources": {"kind": "method", "signature": "(self) -> 'list[SourceConfig]'"},
            "sync": {
                "kind": "method",
                "signature": (
                    "(self, name: 'str', *, prune: 'bool | None' = None, "
                    "dry_run: 'bool' = False) -> 'SyncResult'"),
            },
        },
    },
    "EngineConfig": {
        "kind": "model",
        "fields": {
            "database": {"required": False, "types": ["Database"]},
            "source": {"required": False, "types": ["array[Source]"], "default": []},
            "ingest": {"required": False, "types": ["Ingest"]},
            "mcp": {"required": False, "types": ["Mcp"]},
            "embedding": {"required": False, "types": ["Embedding"]},
            "enrichment": {"required": False, "types": ["Enrichment"]},
            "files": {"required": False, "types": ["Files"]},
            "preferences": {"required": False, "types": ["Preferences"]},
        },
    },
    "Enrichment": {
        "kind": "model",
        "fields": {"llm_passes": {"required": False, "types": ["boolean"], "default": True}},
    },
    "EntityPreferences": {
        "kind": "model",
        "fields": {
            "categories": {
                "required": False,
                "types": ["array[CategoryPreference]"],
                "default": [],
            },
            "prioritize": {"required": False, "types": ["array[string]"], "default": []},
            "deprioritize": {"required": False, "types": ["array[string]"], "default": []},
            "examples": {"required": False, "types": ["ExampleNames"]},
        },
    },
    "ExampleNames": {
        "kind": "model",
        "fields": {
            "durable": {"required": False, "types": ["array[string]"], "default": []},
            "local": {"required": False, "types": ["array[string]"], "default": []},
            "not_durable": {"required": False, "types": ["array[string]"], "default": []},
        },
    },
    "Files": {
        "kind": "model",
        "fields": {
            "policy": {"required": False, "types": ["null", "string"], "default": None},
            "inference": {"required": False, "types": ["null", "string"], "default": None},
            "enrichment": {"required": False, "types": ["null", "string"], "default": None},
        },
    },
    "Ingest": {
        "kind": "model",
        "fields": {
            "tick": {"required": False, "types": ["number", "string"], "default": 20.0},
            "receiver": {"required": False, "types": ["Receiver"]},
        },
    },
    "LoadedConfig": {
        "kind": "dataclass",
        "signature": (
            "(config: 'EngineConfig', provenance: 'Mapping[str, str]', "
            "notices: 'tuple[str, ...]', path: 'Path | None', "
            "source_origin: 'str' = 'legacy') -> None"),
        "members": ["config", "legacy", "notices", "path", "provenance", "source_origin"],
    },
    "Mcp": {
        "kind": "model",
        "fields": {
            "transport": {
                "required": False,
                "types": ["string"],
                "choices": ["http", "sse", "stdio", "streamable-http"],
                "default": "stdio",
            },
            "host": {"required": False, "types": ["string"], "default": "127.0.0.1"},
            "port": {"required": False, "types": ["integer"], "default": 3000},
        },
    },
    "Preferences": {
        "kind": "model",
        "fields": {
            "domain": {"required": False, "types": ["null", "string"], "default": None},
            "entities": {"required": False, "types": ["EntityPreferences"]},
            "descriptions": {"required": False, "types": ["DescriptionPreferences"]},
            "concepts": {"required": False, "types": ["ConceptPreferences"]},
            "documents": {"required": False, "types": ["DocumentPreferences"]},
        },
    },
    "Receiver": {
        "kind": "model",
        "fields": {
            "enabled": {"required": False, "types": ["boolean"], "default": False},
            "host": {"required": False, "types": ["string"], "default": "127.0.0.1"},
            "port": {"required": False, "types": ["integer"], "default": 8030},
            "secret": {
                "required": False,
                "types": ["object"],
                "default": "<secret:env KB_INGEST_SECRET>",
            },
        },
    },
    "Secret": {
        "kind": "class",
        "signature": "(*, env_name: 'str | None' = None, literal: 'str | None' = None) -> 'None'",
        "members": ["env", "env_name", "require", "resolve", "value"],
    },
    "Source": {
        "kind": "model",
        "fields": {
            "name": {"required": True, "types": ["string"]},
            "connector": {"required": True, "types": ["string"]},
            "every": {"required": False, "types": ["number", "string"], "default": "5m"},
            "enrich": {"required": False, "types": ["boolean"], "default": True},
            "enabled": {"required": False, "types": ["boolean"], "default": True},
            "prune": {"required": False, "types": ["boolean", "null"], "default": None},
            "options": {"required": False, "types": ["object"]},
        },
    },
    "load_config": {
        "kind": "function",
        "signature": (
            "(path: 'str | os.PathLike | None' = None, *, "
            "env: 'Mapping[str, str] | None' = None, "
            "overrides: 'Mapping[str, Any] | None' = None) -> 'LoadedConfig'"),
    },
}

BASELINE_COMMAND = {
    "kb": {"options": ["--version", "-h, --help"], "positionals": []},
    "kb config": {"options": ["-h, --help"], "positionals": []},
    "kb config check": {"options": ["--config PATH", "-h, --help"], "positionals": ["[PATH]"]},
    "kb config show": {
        "options": ["--config PATH", "--json", "--prompt NAME", "--prompts", "-h, --help"],
        "positionals": ["[PATH]"],
    },
    "kb mcp": {
        "options": ["--attach", "--config PATH", "--url URL", "--wait SECONDS", "-h, --help"],
        "positionals": [],
    },
    "kb serve": {
        "options": ["--config PATH", "--except A,B", "--only A,B", "-h, --help"],
        "positionals": [],
    },
    "kb sync": {
        "options": ["--config PATH", "--dry-run", "--no-prune", "-h, --help"],
        "positionals": ["SOURCE"],
    },
}

BASELINE_MCP_TOOLS = [
    "add_memory",
    "approve_merge",
    "concept",
    "delete_agent",
    "delete_memory",
    "delete_skill",
    "entity_activity",
    "expand",
    "find_entity",
    "get_agent",
    "get_entity",
    "get_memory",
    "get_skill",
    "get_skill_file",
    "list_concepts",
    "list_doc_kinds",
    "list_memories",
    "list_merge_suggestions",
    "list_pending_reviews",
    "move_memory",
    "reject_merge",
    "review_agent",
    "review_skill",
    "search_agents",
    "search_graph",
    "search_memories",
    "search_skills",
    "set_importance",
    "sync_source",
    "update_memory",
    "upsert_agent",
    "upsert_skill",
]


# The logging variables of the last release that shipped ego_os: it read none. Replaced
# with LOG_VARIABLES in the change that cuts a release, as the three baselines above are.
BASELINE_LOG_VARIABLES: dict = {
}


def test_the_public_surface_is_the_pinned_one():
    """Any change to what a caller sees trips this: a name, a field of a config model (so a
    key of `kb.toml`), its type, default or whether it is required, a signature, a member
    of `Engine`, an option or argument of `kb`, an MCP tool that is added, removed or
    renamed."""
    surface, command, tools = _describe_surface(), _describe_command(), _describe_tools()
    differs = _changed_keys(surface, command, tools, PUBLIC_SURFACE, KB_COMMAND, MCP_TOOLS)
    assert surface == PUBLIC_SURFACE and command == KB_COMMAND and tools == MCP_TOOLS, (
        f"{_HOW_TO_CHANGE}\nThe code differs from the pin at: {differs}")
    assert sorted(PUBLIC_SURFACE) == NAMES
    # A key names one thing: no tool is called what an exported name or a subcommand is.
    assert MCP_TOOLS == sorted(set(MCP_TOOLS))
    assert not set(MCP_TOOLS) & ({*PUBLIC_SURFACE, *KB_COMMAND}
                                 | {f"Engine.{m}" for m in PUBLIC_SURFACE["Engine"]["members"]})


def test_two_interpreters_print_the_same_surface():
    """The description holds nothing that differs between runs (an address, the order of
    a set), and what the module prints is the two pins as they are written here."""
    def printed(seed: str) -> str:
        done = subprocess.run([sys.executable, "-m", "tests.test_public_surface"],
                              cwd=ROOT / "KB_SDK", env={"PYTHONHASHSEED": seed},
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        return done.stdout

    first, second = printed("1"), printed("2")
    assert first == second
    values = {node.targets[0].id: ast.literal_eval(node.value)
              for node in ast.parse(first).body}
    assert values == {"PUBLIC_SURFACE": PUBLIC_SURFACE, "KB_COMMAND": KB_COMMAND,
                      "MCP_TOOLS": MCP_TOOLS}, _HOW_TO_CHANGE
    assert first == (f"PUBLIC_SURFACE = {_as_source(PUBLIC_SURFACE)}\n\n"
                     f"KB_COMMAND = {_as_source(KB_COMMAND)}\n\n"
                     f"MCP_TOOLS = {_as_source(MCP_TOOLS)}\n")


def _telemetry_table(text: str, marker: str) -> list[list[list[str]]]:
    """The rows of the README's table between the comment lines for `marker`, each row
    its cells, each cell the backticked words in it (or the cell's text when it has
    none). The header and the rule are left out."""
    found = re.findall(rf"^<!-- {marker}:start -->\n(.*?)^<!-- {marker}:end -->$", text,
                       flags=re.DOTALL | re.MULTILINE)
    assert len(found) == 1, f"expected one {marker} table, found {len(found)}"
    rows = [line.strip().strip("|").split("|") for line in found[0].splitlines()
            if line.startswith("|")][2:]
    return [[re.findall(r"`([^`]+)`", cell) or ([cell.strip()] if cell.strip() else [])
             for cell in row] for row in rows]


def test_the_readme_lists_the_telemetry_contract_the_code_has():
    """Every span with its attributes, every metric with its instrument, unit and
    attributes, and every attribute with the values it may take, as the README lists them
    under "Telemetry", are the constants of `kb_core.telemetry`, in both directions."""
    from kb_core import telemetry

    readme = README.read_text(encoding="utf-8")
    spans = {name: tuple(attributes) for (name,), attributes
             in _telemetry_table(readme, "telemetry-spans")}
    assert spans == telemetry.SPANS
    metrics = {name: (kind, unit, tuple(attributes)) for (name,), (kind,), (unit,), attributes
               in _telemetry_table(readme, "telemetry-metrics")}
    assert metrics == telemetry.METRICS
    attributes = {}
    for (key,), values in _telemetry_table(readme, "telemetry-attributes"):
        allowed = telemetry.ATTRIBUTES[key]
        attributes[key] = values[0] if isinstance(allowed, str) else tuple(values)
    assert attributes == telemetry.ATTRIBUTES
    # The extra's name, and that no variable switches it on.
    assert "`[telemetry] enabled = true`" in readme and "`ego-os[telemetry]`" in readme


def test_the_log_variables_are_the_pinned_ones():
    """A variable that every shipped command reads is a setting a host or an operator
    writes down, so it is public the way an option of `kb` is: its name, the values it
    takes and what leaving it unset means. The pin is the code's table, the README lists
    exactly these under "Public API and stability", and the changelog names each one
    that is new or changed since the baseline."""
    from kb_core import logs

    live = {name: {"values": list(entry["values"]), "default": entry["default"]}
            for name, entry in logs.ENVIRONMENT.items()}
    assert live == LOG_VARIABLES, _HOW_TO_CHANGE
    assert sorted(LOG_VARIABLES) == sorted({logs.ENV_FORMAT, logs.ENV_LEVEL})
    assert LOG_VARIABLES["KB_LOG_FORMAT"]["values"] == list(logs.FORMATS)
    assert LOG_VARIABLES["KB_LOG_LEVEL"]["values"] == list(logs.LEVELS)

    # The README: one line a variable, which names it, then each value it takes, then
    # the value an unset variable stands for where there is one.
    readme = README.read_text(encoding="utf-8")
    stability = readme.split(f"\n## {ANNOUNCED_UNDER}\n", 1)[1].split("\n## ", 1)[0]
    block = re.findall(r"^<!-- environment:start -->\n(.*?)^<!-- environment:end -->$",
                       stability, flags=re.DOTALL | re.MULTILINE)
    assert len(block) == 1, "expected one environment list under the stability section"
    listed = {}
    for line in " ".join(block[0].split()).split("- `")[1:]:
        name, *rest = re.findall(r"`([^`]+)`", "`" + line)
        assert name not in listed, name
        listed[name] = rest
    assert listed == {
        name: [*entry["values"], *([entry["default"]] if entry["default"] else [])]
        for name, entry in LOG_VARIABLES.items()}, _HOW_TO_CHANGE

    if not CHANGELOG.is_file():
        pytest.skip("the changelog is not part of this tree")
    changed = sorted(name for name in {*LOG_VARIABLES, *BASELINE_LOG_VARIABLES}
                     if LOG_VARIABLES.get(name, _MISSING)
                     != BASELINE_LOG_VARIABLES.get(name, _MISSING))
    assert changed == sorted(LOG_VARIABLES)        # until a release replaces the baseline
    missing = _unannounced(changed, CHANGELOG.read_text(encoding="utf-8"))
    assert missing == [], (
        f"CHANGELOG.md does not announce these variables: {missing}. Name each in "
        f"backticks under '### {ANNOUNCED_UNDER}' in '## Unreleased'.")
    # The check is not satisfied by a name written anywhere else in the file.
    elsewhere = _changelog("Nothing changed.", "`KB_LOG_FORMAT` and `KB_LOG_LEVEL` are new.")
    assert _unannounced(changed, elsewhere) == changed
    assert _unannounced(changed, _changelog("`KB_LOG_FORMAT` is new.")) == ["KB_LOG_LEVEL"]


def test_the_baseline_is_written_out_and_is_not_the_pin():
    """The baseline is what the surface is compared with to find what must be announced.
    Were it the pin under another name, or computed from it, nothing would ever differ."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    written = {node.targets[0].id: node.value for node in tree.body
               if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    for name in ("PUBLIC_SURFACE", "KB_COMMAND", "BASELINE_SURFACE", "BASELINE_COMMAND",
                 "LOG_VARIABLES"):
        assert isinstance(written[name], ast.Dict) and written[name].keys, name
    for name in ("MCP_TOOLS", "BASELINE_MCP_TOOLS"):
        assert isinstance(written[name], ast.List) and written[name].elts, name
    assert BASELINE_SURFACE is not PUBLIC_SURFACE and BASELINE_COMMAND is not KB_COMMAND
    assert BASELINE_MCP_TOOLS is not MCP_TOOLS
    assert BASELINE_LOG_VARIABLES is not LOG_VARIABLES
    for name in set(BASELINE_SURFACE) & set(PUBLIC_SURFACE):
        assert BASELINE_SURFACE[name] is not PUBLIC_SURFACE[name], name
    for path in set(BASELINE_COMMAND) & set(KB_COMMAND):
        assert BASELINE_COMMAND[path] is not KB_COMMAND[path], path


def test_the_stability_statement_lists_what_the_code_has():
    """The README's lists are the code's. A name that is added or removed has to be added
    to or removed from the statement; the members of `Engine` it promises exist and are
    the ones the example host is held to; the MCP tools it names are the pinned ones,
    which are the server's; and the synopsis it points at is the command's own, option
    for option."""
    import ego_os.cli

    readme = README.read_text(encoding="utf-8")
    assert readme.count(f"\n## {ANNOUNCED_UNDER}\n") == 1

    names = _marked_names(readme, "public-names")
    assert len(names) == len(set(names)), names
    assert sorted(names) == sorted(ego_os.__all__), _HOW_TO_CHANGE

    members = _marked_names(readme, "engine-members")
    assert len(members) == len(set(members)), members
    assert set(members) <= set(PUBLIC_SURFACE["Engine"]["members"]), members
    assert set(members) == {*ENGINE_MEMBERS, "__enter__", "__exit__"}, members
    assert "kb" not in members

    tools = _marked_names(readme, "mcp-tools")
    assert len(tools) == len(set(tools)), tools
    assert sorted(tools) == MCP_TOOLS, _HOW_TO_CHANGE

    block = re.findall(r"^## The `kb` command\n+```text\n(.*?)```", readme,
                       flags=re.DOTALL | re.MULTILINE)
    assert len(block) == 1
    synopsis = _synopsis_lines(block[0])
    assert synopsis == _synopsis_lines(ego_os.cli.__doc__)
    # Each line belongs to the longest subcommand path it starts with, and together the
    # lines of a path spell every option and argument the parser takes there.
    lines: dict[str, list[str]] = {path: [] for path in KB_COMMAND}
    for line in synopsis:
        path = max((p for p in KB_COMMAND if f"{line} ".startswith(f"{p} ")), key=len)
        lines[path].append(line)
    for path, entry in KB_COMMAND.items():
        options = [option for option in entry["options"] if option != "-h, --help"]
        text = " ".join(lines[path])
        assert set(re.findall(r"--[a-z][a-z-]*", text)) == {o.split()[0] for o in options}, path
        for needed in (*options, *entry["positionals"]):
            assert needed in text, (path, needed)


def test_every_change_to_the_public_surface_is_announced_in_the_changelog():
    """What differs between the pinned surface and the baseline is what has changed since
    the stability statement was written or the last release, and the changelog names each
    key of it. So a change that updates the pin and says nothing fails here."""
    if not CHANGELOG.is_file():
        pytest.skip("the changelog is not part of this tree")
    changed = _changed_keys(PUBLIC_SURFACE, KB_COMMAND, MCP_TOOLS,
                            BASELINE_SURFACE, BASELINE_COMMAND, BASELINE_MCP_TOOLS)
    missing = _unannounced(changed, CHANGELOG.read_text(encoding="utf-8"))
    assert missing == [], (
        f"CHANGELOG.md does not announce these changes to the public surface: {missing}. "
        f"Name each key in backticks under '### {ANNOUNCED_UNDER}' in '## Unreleased', and "
        "say what changed for a caller.")


def _changelog(unreleased: str, released: str = "") -> str:
    """A changelog with these lines under the announcing heading and these under a
    release."""
    return (f"# Changelog\n\n## Unreleased\n\n### {ANNOUNCED_UNDER}\n\n{unreleased}\n\n"
            f"### Other changes\n\nThe orchard desk prints tickets.\n\n"
            f"## v0.1.0\n\n{released}\n")


def _altered_engine_sync(surface: dict, command: dict, tools: list) -> None:
    surface["Engine"]["members"]["sync"]["signature"] = "(self, name: 'str') -> 'SyncResult'"


def _without_secret(surface: dict, command: dict, tools: list) -> None:
    del surface["Secret"]


def _with_orchard(surface: dict, command: dict, tools: list) -> None:
    surface["Orchard"] = {"kind": "function", "signature": "() -> 'None'"}


def _altered_source_field(surface: dict, command: dict, tools: list) -> None:
    surface["Source"]["fields"]["every"]["default"] = "10m"


def _extra_option(surface: dict, command: dict, tools: list) -> None:
    command["kb config show"]["options"].append("--orchard")


def _new_subcommand(surface: dict, command: dict, tools: list) -> None:
    command["kb orchard"] = {"options": ["-h, --help"], "positionals": []}


def _without_engine_member(surface: dict, command: dict, tools: list) -> None:
    del surface["Engine"]["members"]["push"]


def _new_tool(surface: dict, command: dict, tools: list) -> None:
    tools.append("prune_orchard")


def _without_tool(surface: dict, command: dict, tools: list) -> None:
    tools.remove("get_memory")


@pytest.mark.parametrize("alter, key", [
    (_altered_engine_sync, "Engine.sync"),
    (_without_secret, "Secret"),
    (_with_orchard, "Orchard"),
    (_altered_source_field, "Source"),
    (_extra_option, "kb config show"),
    (_new_subcommand, "kb orchard"),
    (_without_engine_member, "Engine.push"),
    (_new_tool, "prune_orchard"),
    (_without_tool, "get_memory"),
])
def test_a_changed_key_is_found_and_must_be_announced(alter, key):
    """The rule, proven on altered copies of the pins so the engine is not touched: one
    change gives exactly its key, whichever side it is on, and the key counts as announced
    only when it stands in backticks under the announcing heading of `Unreleased`."""
    surface, command, tools = (copy.deepcopy(PUBLIC_SURFACE), copy.deepcopy(KB_COMMAND),
                               list(MCP_TOOLS))
    pinned = (PUBLIC_SURFACE, KB_COMMAND, MCP_TOOLS)
    assert _changed_keys(surface, command, tools, *pinned) == []
    alter(surface, command, tools)
    assert _changed_keys(surface, command, tools, *pinned) == [key]
    assert _changed_keys(*pinned, surface, command, tools) == [key]

    silent = [
        _changelog("Nothing changed for a caller."),
        _changelog("Nothing changed.", released=f"`{key}` shipped."),
        _changelog(f"{key} changed, written without backticks."),
        _changelog(f"`{key} --orchard` is a longer span that only starts with the key."),
        _changelog(f"```text\n`{key}`\n```"),
        # Named elsewhere in Unreleased, where keys are mentioned in passing.
        _changelog("Nothing changed.").replace("prints tickets", f"prints `{key}`"),
        f"# Changelog\n\n## Unreleased\n\n`{key}` under no heading.\n\n## v0.1.0\n",
        "",
    ]
    for text in silent:
        assert _unannounced([key], text) == [key], text
    broken = key.replace(" ", "\n", 1)
    announced = [
        _changelog(f"`{key}` changed for a caller."),
        _changelog(f"- The orchard desk moved.\n- Changed: `Orchard.desk`, `{key}`."),
        # A key that a line break falls inside is still the key.
        _changelog(f"What changed for a caller is `{broken}`."),
    ]
    for text in announced:
        assert _unannounced([key], text) == [], text


def test_several_changes_are_each_found():
    surface, command, tools = (copy.deepcopy(PUBLIC_SURFACE), copy.deepcopy(KB_COMMAND),
                               list(MCP_TOOLS))
    for alter in (_altered_engine_sync, _without_secret, _with_orchard, _altered_source_field,
                  _extra_option, _new_tool, _without_tool):
        alter(surface, command, tools)
    # A tool that is renamed is one removed and one added: both names are keys.
    tools[tools.index("expand")] = "widen"
    command["kb"]["options"].append("--orchard")
    del surface["Engine"]
    keys = _changed_keys(surface, command, tools, PUBLIC_SURFACE, KB_COMMAND, MCP_TOOLS)
    assert keys == sorted(["Engine", "Orchard", "Secret", "Source", "kb", "kb config show",
                           "prune_orchard", "get_memory", "expand", "widen",
                           *(f"Engine.{member}" for member in PUBLIC_SURFACE["Engine"]["members"])])
    text = _changelog("Changed: `Secret` and `kb config show`.")
    assert _unannounced(keys, text) == [key for key in keys if key not in ("Secret", "kb config show")]


if __name__ == "__main__":
    print(f"PUBLIC_SURFACE = {_as_source(_describe_surface())}\n")
    print(f"KB_COMMAND = {_as_source(_describe_command())}\n")
    print(f"MCP_TOOLS = {_as_source(_describe_tools())}")
