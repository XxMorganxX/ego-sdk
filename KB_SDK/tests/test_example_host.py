"""The runnable example host, `KB_SDK/examples/orchard_desk`, is held to what it is for.

It is the one place a reader sees a whole application that embeds the engine, so three
things are held here:

- **It runs.** The steps of its README are followed against a database made for the
  test, with the environment the suite runs in: `kb init`, the source table, `kb config
  check`, then the host, which migrates, pulls its four tickets and finds one by search.
  `tests.example_host.run_example` does it and holds every assertion;
  `tests/test_install.py` runs the same steps in an environment built from the wheels.
- **It is written against the public names.** The host imports the standard library,
  names `ego_os` exports and the `mcp` client library, calls only the engine members a
  host is meant to call, and never reaches through `engine.kb` or reads a field of the
  sync's result. The connector takes one thing from the engine, `Record`, which is not a
  public name yet; the list is written out so that it cannot grow unseen.
- **It ships no config.** The directory holds four files and no `kb.toml`: the reader
  makes it with `kb init`.
"""
import ast
import sys
from pathlib import Path

import ego_os
from tests.example_host import DATABASE_VARIABLE, EXAMPLE, FILES, run_example, steps
from tests.test_public_surface import ENGINE_MEMBERS, MCP_TOOLS

HOST = EXAMPLE / "host.py"
CONNECTOR = EXAMPLE / "orchard_desk" / "tickets.py"

# What the connector imports besides the standard library, by module. `Record` is not
# exported by `ego_os` yet: the quickstart's connector imports it the same way.
CONNECTOR_IMPORTS = {
    "pydantic": {"BaseModel", "ConfigDict"},
    "kb_core.connectors": {"Record"},
}


def _imported(path: Path) -> dict[str, set[str]]:
    """What a file imports from outside the standard library: module name to the names
    taken from it. A plain `import x` is listed with no names."""
    taken: dict[str, set[str]] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in sys.stdlib_module_names:
                    taken.setdefault(alias.name, set())
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module, ast.unparse(node)
            if node.module.split(".")[0] not in sys.stdlib_module_names:
                taken.setdefault(node.module, set()).update(a.name for a in node.names)
    return taken


def test_the_example_host_runs_against_a_fresh_database(database, tmp_path):
    """The README, followed with the interpreter the suite runs on, in a directory that
    holds nothing else and a database nothing was ever stored in."""
    run_example(Path(sys.executable), database=database, work=tmp_path)


def test_the_example_host_stops_with_one_line_where_there_is_no_config(tmp_path):
    """Run in a directory with no `kb.toml`, the host says so in the engine's own words,
    on one line, and exits 1: it starts nothing and opens nothing."""
    import shutil
    import subprocess

    from tests.processes import clean_env

    host = tmp_path / "host"
    shutil.copytree(EXAMPLE, host, ignore=shutil.ignore_patterns("__pycache__"))
    done = subprocess.run([sys.executable, "host.py"], cwd=host, text=True,
                          env=clean_env(tmp_path / "home", PYTHONPATH=str(host)),
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    assert (done.returncode, done.stdout) == (1, ""), done.stdout + done.stderr
    (line,) = done.stderr.splitlines()
    assert line.startswith("host.py: ") and "kb.toml" in line and "no such file" in line, line


def test_the_example_host_is_written_against_the_public_names():
    """An example is what a reader copies, so it leans on nothing a host is not meant to
    use: the standard library, names in `ego_os.__all__` and the `mcp` client the server
    extra installs. On an engine it calls only the members in `ENGINE_MEMBERS`; it never
    reaches through `engine.kb` and reads no field of the result of a sync, which is why
    it prints that result whole."""
    imported = _imported(HOST)
    assert {module.split(".")[0] for module in imported} == {"ego_os", "mcp"}, sorted(imported)
    assert set(imported) == {"ego_os", "mcp", "mcp.client.stdio"}, sorted(imported)
    taken = imported["ego_os"]
    assert {"Engine", "load_config", "ConfigError"} <= taken <= set(ego_os.__all__), sorted(taken)

    tree = ast.parse(HOST.read_text(encoding="utf-8"))
    attributes = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)]
    assert not {node.attr for node in attributes} & {"kb", "upserted", "changed", "deleted"}
    on_engine = {node.attr for node in attributes
                 if isinstance(node.value, ast.Name) and node.value.id in ("engine", "Engine")}
    assert {"open", "migrate", "sync"} <= on_engine <= ENGINE_MEMBERS, sorted(on_engine)

    # The search is the public tool, on the MCP server over stdio: no listener, no port.
    source = HOST.read_text(encoding="utf-8")
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "call_tool"]
    assert [ast.literal_eval(call.args[0]) for call in calls] == ["search_memories"]
    assert "search_memories" in MCP_TOOLS
    assert 'args=["-m", "ego_os", "mcp"]' in source and "command=sys.executable" in source
    # The engine's package is named in one place, as the root of the engine's loggers,
    # which a host is meant to name (README, "Public API and stability"). Nothing is
    # imported from it (above) and no other code mentions it.
    loggers = [call.args[0] for call in ast.walk(tree) if isinstance(call, ast.Call)
               and ast.unparse(call.func) == "logging.getLogger"]
    assert [ast.literal_eval(name) for name in loggers] == ["kb_core"]
    mentions = [node for node in ast.walk(tree) if isinstance(node, ast.Constant)
                and isinstance(node.value, str) and "kb_core" in node.value]
    assert mentions == loggers
    assert not [node for node in ast.walk(tree)
                if isinstance(node, ast.Name) and node.id == "kb_core"]


def test_the_example_connector_takes_only_the_record_type_from_the_engine():
    """The one name of the example that is not public: `Record`, from
    `kb_core.connectors`, imported as the quickstart's connector imports it. Anything
    else of the engine imported here would be a second one, and fails."""
    assert _imported(CONNECTOR) == CONNECTOR_IMPORTS
    assert _imported(EXAMPLE / "orchard_desk" / "__init__.py") == {}
    text = CONNECTOR.read_text(encoding="utf-8")
    assert "not one of the public names" in " ".join(text.split('"""')[1].split())


def test_the_example_ships_four_files_and_no_config():
    """The config is the reader's to make, with `kb init`, so none is kept beside the
    host, and no routing file either. The source table the README has the reader add
    names the connector where it is, and the README's `kb init` names the variable."""
    held = sorted(p.relative_to(EXAMPLE).as_posix() for p in EXAMPLE.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts)
    assert held == sorted(FILES), held

    import tomllib

    from tests.example_host import readme_source_table

    (source,) = tomllib.loads(readme_source_table())["source"]
    assert (source["name"], source["enrich"]) == ("tickets", False)
    module, _, name = source["connector"].partition(":")
    assert EXAMPLE.joinpath(*module.split(".")).with_suffix(".py") == CONNECTOR
    assert f"class {name}:" in CONNECTOR.read_text(encoding="utf-8")
    init = steps()["init"]
    assert init[init.index("--database-url-env") + 1] == DATABASE_VARIABLE
