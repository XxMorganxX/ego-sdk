"""The guides a host follows are held to the code, so the two cannot drift apart.

The quickstart gives a host two files to write: a `kb.toml` and a connector module. The
first test lifts both out of the Markdown as written, puts them where the guide says they
go, and runs what `kb config check` runs on them. If the engine comes to refuse the
config the guide prints, or the connector it prints no longer fits the contract, this
fails. The config's first three tables are what the guide's `kb init` command writes, and
the command is run to prove it. The others hold the quickstart and the operator guide to
what a reader needs from them: the steps in the order they are taken and the list of them
at the top, the one command that starts a database the engine has to itself, which role
the engine connects as in a database that holds the host's tables, the first search, the
first `kb serve` being the one that needs no model, the push envelope, what each exit status of an attached relay means, the three
levels, where a connector has to be importable, which processes resolve the whole
config, what `kb serve` starts and does not start, and what it checks before it starts.
The README of the `kb` command is held to the command: its synopsis of `kb config show`
is the module's own, and its test command names no login a reader does not have.
The runnable example host is linked from both guides, and the shell lines of its README
are the ones `tests.example_host` runs.
The migration policy of the operator guide is held to the engine: the refusal it quotes
is the one the code prints, its table names every command a reader can run, and the
config it and the other guides print for `[database] migrate` is one the engine loads.
The personal quickstart, the one page for a person with a folder of notes, is held to the
command the same way: every `kb` command and option on it is one the parser has, and its
`kb init` command, run, writes what the page describes.
The changelog is held to the versioning policy written at its top: the policy is there
and names what it rules on, the second-level headings are "Unreleased" and then one dated
heading per release, newest first, and the changes since v0.1.0 open with their upgrade
notes.

Two tests use a database and start processes. One follows the quickstart from `kb init`
to the first search, with the files and commands lifted from the guide, and finds the
ticket. The other follows the personal quickstart to a `kb doctor` that prints the page's
lines. No other test here opens a database or starts a process. A tree that carries no
documentation (a package installed on its own) skips every test here.
"""
import datetime
import importlib
import re
import shlex
import subprocess
import tomllib
import sys
import textwrap
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from kb_core.config import load_config
from kb_core.config.cli import check_loaded
from tests.fake_embeddings import fake_embeddings
from tests.processes import clean_env, free_port, running, wait_for_port
from tests.test_doc_links import slug

ROOT = Path(__file__).resolve().parents[2]
QUICKSTART = ROOT / "docs" / "setup" / "sdk-quickstart.md"
PERSONAL = ROOT / "docs" / "setup" / "personal-quickstart.md"
OPERATIONS = ROOT / "docs" / "operations.md"
README = ROOT / "KB_SDK" / "README.md"
CHANGELOG = ROOT / "CHANGELOG.md"

# The one release heading written before the versioning policy gave every release heading
# a date. It stays as published; every other release heading is `vX.Y.Z — YYYY-MM-DD`.
UNDATED_RELEASE = "v0.1.0 — first public release"
_RELEASE_HEADING = re.compile(r"v(\d+)\.(\d+)\.(\d+) — (\d{4}-\d{2}-\d{2})")
# The five distributions the policy says are released at one version.
RELEASE_TRAIN = ("ego-os", "ego-os-core", "ego-os-retrieval", "ego-os-mcp",
                 "ego-os-connectors")

# The names the quickstart's table of levels gives them, from least to most.
LEVELS = ("Memories and keyword search", "Semantic search", "Entities and concepts")

# What `kb serve` supervises, under the names `--only` and `--except` take.
SERVICES = ("ingest", "reanalyze", "resolve", "consolidate", "mcp")


def _read(path: Path) -> str:
    """The guide's text. A tree with no `docs/setup` carries no documentation at all and
    skips; where that directory exists the guides belong in the tree, so a missing file
    is an error and never a quiet skip."""
    if not (ROOT / "docs" / "setup").is_dir():
        pytest.skip("the guides are not part of this tree")
    return path.read_text(encoding="utf-8")


def _marked_block(text: str, language: str, first_line: str) -> str:
    """The one fenced block of `language` whose first line is `first_line`, with that
    line kept: it is a comment in both languages the guide marks."""
    found = [body for body in re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)
             if body.splitlines()[:1] == [first_line]]
    assert len(found) == 1, f"expected one {language} block starting {first_line!r}, found {len(found)}"
    return found[0]


def _section(text: str, heading: str) -> str:
    """The text under the second-level heading `heading`, up to the next one."""
    parts = re.split(rf"^## {re.escape(heading)}\n", text, maxsplit=1, flags=re.MULTILINE)
    assert len(parts) == 2, f"no '## {heading}' section"
    return re.split(r"^## ", parts[1], maxsplit=1, flags=re.MULTILINE)[0]


def _folded(text: str) -> str:
    """Runs of whitespace as one space, so a sentence is found wherever its lines break."""
    return " ".join(text.split())


@pytest.fixture
def host_directory(tmp_path, monkeypatch):
    """A directory on the import path, standing for the host application's project, and
    no trace of the package the guide has the host write once the test is over."""
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield tmp_path
    for name in [name for name in sys.modules if name == "my_app" or name.startswith("my_app.")]:
        del sys.modules[name]


def test_the_quickstart_config_passes_check(host_directory):
    text = _read(QUICKSTART)
    package = host_directory / "my_app"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "kb.py").write_text(_marked_block(text, "python", "# my_app/kb.py"),
                                   encoding="utf-8")
    path = host_directory / "kb.toml"
    path.write_text(_marked_block(text, "toml", "# kb.toml"), encoding="utf-8")

    # An empty environment: the file as printed must stand without any variable, the
    # database URL included, because a check connects to nothing.
    loaded = load_config(path, env={})
    check_loaded(loaded)

    config = loaded.config
    assert config.database.schema_name == "kb"
    assert [source.name for source in config.sources] == ["tickets"]
    assert config.sources[0].connector == "my_app.kb:Tickets"
    assert config.mcp.host == "127.0.0.1"

    from my_app.kb import Tickets

    # A pull connector: the engine calls `fetch()` on the source's schedule.
    assert callable(getattr(Tickets, "fetch", None))


def test_the_first_level_of_the_quickstart_calls_no_model_for_an_agents_note(host_directory):
    """A note an agent writes is queued by the write itself, whatever the sources say, so
    the sources' `enrich = false` alone no longer keeps the first level free of models:
    the guide's config also switches the LLM passes and the embedder off, and the first
    level says so."""
    text = _read(QUICKSTART)
    package = host_directory / "my_app"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "kb.py").write_text(_marked_block(text, "python", "# my_app/kb.py"),
                                   encoding="utf-8")
    path = host_directory / "kb.toml"
    path.write_text(_marked_block(text, "toml", "# kb.toml"), encoding="utf-8")
    config = load_config(path, env={}).config
    assert config.enrichment.llm_passes is False
    assert config.embedding.enabled is False

    levels = _folded(_section(text, "Three levels"))
    for needed in ("add_memory", "llm_passes = false", "enabled = false",
                   "With embedding off the install has no embedder at all",
                   "no embedding provider is asked anything",
                   "`kb serve` has nothing to say about an inference server"):
        assert needed in levels, needed
    # What the level said while embedding off still asked the routed provider: a warning
    # on every start, to be ignored. No start prints one now, and the level promises none.
    first = levels[levels.index("**Memories and keyword search** is"):
                   levels.index("**Semantic search** embeds")]
    assert "warning" not in first and "unreachable" not in first


def _init_commands(text: str) -> list[list[str]]:
    """Every `kb init` command a guide prints in a shell block, as its arguments: a
    command continued over several lines is joined first."""
    import shlex

    commands = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line, comments=True)
            if words[:2] == ["kb", "init"]:
                commands.append(words[2:])
    return commands


def _run_init(directory: Path, arguments: list[str], capsys) -> str:
    """Run the guide's `kb init` in `directory`, with no terminal and an empty
    environment, and return what it printed. It must write its files."""
    from ego_os import init
    from ego_os.cli import _parser

    directory.mkdir()
    capsys.readouterr()
    status = init.run(_parser().parse_args(["init", *arguments]), {}, directory, None)
    out, err = capsys.readouterr()
    assert (status, err) == (0, ""), err
    return out


def test_the_quickstart_s_kb_init_writes_the_tables_its_config_shows(tmp_path, capsys):
    """Step 3 has the reader run `kb init` and then add the sources and the listener by
    hand. The command, lifted from the guide and run, writes a file whose tables are
    exactly the `[database]`, `[embedding]` and `[enrichment]` tables of the guide's
    `kb.toml`, and the guide says which tables are whose."""
    text = _read(QUICKSTART)
    step = _section(text, "3. `kb.toml`")
    (arguments,) = _init_commands(step)
    assert arguments == ["--database-url-env", "ORCHARD_KB_DATABASE_URL", "--llm", "none",
                         "--embed", "none"]
    out = _run_init(tmp_path / "host", arguments, capsys)
    assert out.splitlines()[0] == "wrote kb.toml"
    assert [p.name for p in (tmp_path / "host").iterdir()] == ["kb.toml"]
    written = tomllib.loads((tmp_path / "host" / "kb.toml").read_text(encoding="utf-8"))
    shown = tomllib.loads(_marked_block(text, "toml", "# kb.toml"))
    assert set(written) == {"database", "embedding", "enrichment"}
    assert {table: shown[table] for table in written} == written
    assert set(shown) - set(written) == {"source", "mcp"}

    folded = _folded(step)
    assert ("The `[database]`, `[embedding]` and `[enrichment]` tables below are what "
            "`kb init` wrote; the `[[source]]` and `[mcp]` tables you add by hand") in folded
    assert step.index("kb init --database-url-env") < step.index("# kb.toml")
    assert "`--force`" in folded and "connects to nothing" in folded
    assert "`--update` changes it instead, key by key" in folded
    # The same command is what the package's own README gives for that config.
    readme = _folded(_section(_read(README), "A config"))
    assert "`kb init --database-url-env ORCHARD_KB_DATABASE_URL` writes" in readme


def test_the_embedder_level_is_a_kb_init_command_that_writes_a_routing_file(tmp_path, capsys):
    """The second level of the quickstart, and the recipe it points at, each give one
    `kb init` command for an embedding endpoint. Run as printed (the key variable is not
    set, so nothing is asked of the example address), each writes a config with embedding
    on and the passes off and a routing file that embeds at the endpoint; and the level
    states the width rule and who verifies it."""
    from kb_core.inference_routing import load_embedder_config

    text = _read(QUICKSTART)
    section = _section(text, "Three levels")
    level = section[section.index("**Semantic search** embeds"):
                    section.index("**Entities and concepts** runs")]
    recipe = _read(ROOT / "docs" / "setup" / "recipes" / "remote-embedder.md")
    for name, source, key in (("quickstart", level, "ORCHARD_EMBED_KEY"),
                              ("recipe", _section(recipe, "1. Configure it"),
                               "KB_EMBED_API_KEY")):
        (arguments,) = _init_commands(source)
        assert arguments[arguments.index("--embed") + 1] == "openai-compatible", name
        assert arguments[arguments.index("--key-env") + 1] == key, name
        assert arguments[arguments.index("--url") + 1] == "https://example.com/v1", name
        out = _run_init(tmp_path / name, arguments, capsys)
        written = tomllib.loads((tmp_path / name / "kb.toml").read_text(encoding="utf-8"))
        assert written["embedding"] == {"enabled": True}, name
        assert written["enrichment"] == {"llm_passes": False}, name
        assert written["files"] == {"inference": "inference.toml"}, name
        embedder = load_embedder_config({}, path=str(tmp_path / name / "inference.toml"))
        assert (embedder.provider, embedder.model, embedder.dimensions) == (
            "openai-compatible", "example-embed", 1024), name
        assert embedder.api_key.env_name == key, name
        assert f"not set now: {key}" in out and "not verified: " in out, name

    folded = _folded(level)
    for needed in (
            "**Every vector column is 1024 wide**",
            "The width is verified by `kb init` when the key variable is set",
            "and by `kb serve` at start in any case",
            "`[embedding] enabled = true`",
            "An `inference.toml` beside `kb.toml`",
            "is written nowhere",
            "`--embed-dimensions`",
            "add `--update`: the command then changes only the keys that differ and keeps "
            "your `[[source]]` and `[mcp]` tables",
            "A remote embedder is sent the text of every record and every search query"):
        assert needed in folded, needed
    # The level no longer has the reader take a line out of the file to turn embedding on.
    assert "taken out" not in folded
    recipe_folded = _folded(_section(recipe, "1. Configure it"))
    for needed in ("a `kb.toml` that leaves it out has no embedder",
                   "`kb serve` verifies it at start in any case",
                   "writes nothing if the endpoint rejects the request or the vector is "
                   "not 1024 values wide"):
        assert needed in recipe_folded, needed


def test_the_third_level_turns_the_passes_on_and_names_what_powers_them(tmp_path):
    """The LLM level of the quickstart. A `kb.toml` runs no LLM pass until it says so, so
    the level writes the switch; it offers one endpoint with one key, and the block it
    shows is the block the routing loader reads; and it says the two things a reader
    choosing a provider must know: what a routing on the Anthropic API runs at, and whom
    a Claude Code login is for."""
    import tomllib

    from kb_core.inference_routing import (
        COMPLETION, TASKS, load_openai_endpoint, load_routing,
    )

    text = _read(QUICKSTART)
    section = _section(text, "Three levels")
    level = section[section.index("**Entities and concepts** runs"):]
    folded = _folded(level)

    on = "[enrichment]\nllm_passes = true\n"
    assert f"```toml\n{on}```" in level
    config = tmp_path / "kb.toml"
    config.write_text('[database]\nschema = "public"\n' + on, encoding="utf-8")
    assert load_config(config, env={}).config.enrichment.llm_passes is True
    config.write_text('[database]\nschema = "public"\n', encoding="utf-8")
    assert load_config(config, env={}).config.enrichment.llm_passes is False
    assert "Left out, the switch is off" in folded
    assert "llm_passes = false` out again" not in folded       # what the level said before

    # The one-key block, completed with the task blocks the text says the file needs.
    block = textwrap.dedent(_marked_block(level.replace("\n  ", "\n"), "toml",
                                          "# inference.toml"))
    assert tomllib.loads(block) == {"provider": {"openai-compatible": {
        "url": "https://example.com/v1", "api_key": {"env": "KB_LLM_API_KEY"},
        "completion_model": "example-chat"}}}
    routing = tmp_path / "inference.toml"
    routing.write_text(block + "".join(
        f'[task.{name}]\nprovider = '
        f'"{"openai-compatible" if spec.kind == COMPLETION else "local"}"\n'
        for name, spec in TASKS.items()), encoding="utf-8")
    routes = load_routing({}, path=str(routing))
    assert {routes[name].model for name, spec in TASKS.items()
            if spec.kind == COMPLETION} == {"example-chat"}
    assert load_openai_endpoint({}, str(routing)).api_key.env_name == "KB_LLM_API_KEY"
    assert "KB_LLM_API_KEY" in folded and 'inference = "inference.toml"' in level
    assert "recipes/remote-embedder.md#the-same-endpoint-for-the-llm-passes" in level
    recipe = _read(ROOT / "docs" / "setup" / "recipes" / "remote-embedder.md")
    assert "\n## The same endpoint for the LLM passes\n" in recipe

    for needed in (
            "runs every pass at the provider's default effort",
            "runs entity extraction at a higher one",
            "Your Claude Code login is for your own KB",
            "a product or service that serves other people uses an API key",
            "prompt and note text go to the endpoint you name"):
        assert needed in folded, needed
    # The level shows the key only as the name of its variable.
    assert re.findall(r"api_key\s*=\s*(.*)", level) == ['{ env = "KB_LLM_API_KEY" }']


def test_the_third_level_gives_the_kb_init_command_for_each_api_provider(tmp_path, capsys):
    """The level used to have the reader write the routing file by hand for the endpoint
    and the Anthropic API: a block for each of eleven tasks. `kb init` writes that file,
    so the level shows the command for each, and the table row names them. Each command,
    lifted and run, writes the passes on, embedding off and a routing file that sends
    the ten completion tasks to the provider; the endpoint's block is the one the level
    prints."""
    from kb_core.inference_routing import COMPLETION, TASKS, load_openai_endpoint, load_routing

    section = _section(_read(QUICKSTART), "Three levels")
    level = section[section.index("**Entities and concepts** runs"):
                    section.index("- **Your Claude Code login.**")]
    endpoint, anthropic = _init_commands(level)
    assert endpoint[endpoint.index("--llm") + 1] == "openai-compatible"
    assert anthropic[anthropic.index("--llm") + 1:] == ["anthropic"]
    completion = [name for name, spec in TASKS.items() if spec.kind == COMPLETION]
    assert len(completion) == 10 and len(TASKS) == 11

    for name, arguments, provider, variable in (
            ("endpoint", endpoint, "openai-compatible", "KB_LLM_API_KEY"),
            ("anthropic", anthropic, "anthropic", "ANTHROPIC_API_KEY")):
        out = _run_init(tmp_path / name, arguments, capsys)
        assert f"not set now: {variable}" in out, name
        written = tomllib.loads((tmp_path / name / "kb.toml").read_text(encoding="utf-8"))
        assert written["enrichment"] == {"llm_passes": True}, name
        assert written["embedding"] == {"enabled": False}, name
        assert written["files"] == {"inference": "inference.toml"}, name
        routing = str(tmp_path / name / "inference.toml")
        routes = load_routing({}, path=routing)
        assert {routes[task].provider for task in completion} == {provider}, name
    block = tomllib.loads(textwrap.dedent(_marked_block(
        level.replace("\n  ", "\n"), "toml", "# inference.toml")))
    written = tomllib.loads((tmp_path / "endpoint" / "inference.toml").read_text(
        encoding="utf-8"))
    assert written["provider"] == block["provider"]
    assert load_openai_endpoint({}, str(tmp_path / "endpoint" / "inference.toml")
                                ).api_key.env_name == "KB_LLM_API_KEY"

    folded = _folded(level)
    for needed in ("`kb init` writes the config for each",
                   "add `--update`, which keeps your `[[source]]` and `[mcp]` tables",
                   "Add `--embed openai-compatible --embed-model example-embed`",
                   "set `ANTHROPIC_API_KEY` where the services run"):
        assert needed in folded, needed
    (row,) = [line for line in section.splitlines()
              if line.startswith("| Entities and concepts |")]
    for needed in ("`kb init --llm openai-compatible ...`", "`--llm anthropic`",
                   "`--llm claude-code`"):
        assert needed in row, needed


def test_the_levels_say_what_kb_serve_does_with_no_kb_toml(tmp_path):
    """The table's first level is what `kb init` writes. An install with no `kb.toml` is
    not on it: it is configured by the environment, with the passes and embedding on,
    so `kb serve` starts all five services on the shipped routing and warns about a
    `claude` command and an inference server that are not there. The section says so,
    and this is what the config, the plan and the two warnings give for such an
    install."""
    from ego_os.serve import (
        SERVICES, claude_cli_warnings, drop_model_services, inference_warnings,
    )
    from kb_core.inference_routing import COMPLETION, TASKS
    from tests.processes import free_port

    empty = tmp_path / "bin"
    empty.mkdir()
    env = {"KB_DATABASE_URL": "postgresql://example.invalid/none", "PATH": str(empty),
           "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    loaded = load_config(env=env)
    assert loaded.path is None
    assert loaded.config.enrichment.llm_passes is True
    assert loaded.config.embedding.enabled is True
    assert drop_model_services(list(SERVICES), only=None, llm_passes=True) == list(SERVICES)
    assert len(SERVICES) == 5
    (claude,) = claude_cli_warnings(loaded, env)
    assert claude.startswith("the claude-cli inference provider is not ready (")
    assert all(name in claude for name, spec in TASKS.items() if spec.kind == COMPLETION)
    (local,) = inference_warnings(loaded, env, timeout=1.0)
    assert local.startswith("the local inference provider is unreachable at ")
    assert "tasks that need it: embed;" in local

    section = _section(_read(QUICKSTART), "Three levels")
    said = _folded(section[:section.index("**Memories and keyword search** is")])
    for needed in ("**`kb serve` with no `kb.toml`**",
                   "does not start at the first level",
                   "It starts all five services",
                   "routes the ten completion tasks to the `claude` command-line tool",
                   "embeds at the local inference server (`KB_INFERENCE_URL`)",
                   "with a warning that names what is missing",
                   "`[kb-serve] config: the environment (no kb.toml)`",
                   "To start from the first level, run `kb init` first"):
        assert needed in said, needed


def test_the_readme_s_two_claude_warnings_are_the_lines_kb_serve_prints(tmp_path):
    """The package README prints one line for a `claude` that cannot run the passes and
    one for a `claude` that is signed in with the end of its sign-in in sight. Each is
    the line `kb serve` prints for that state, with a date of the README's own and the
    list of tasks cut short. The second never says "not ready" or "fail": those passes
    run."""
    from ego_os.serve import claude_cli_warnings
    from tests.stub_claude import in_days, write_stub_claude

    start = "kb serve: warning: "
    printed = [line[len(start):] for line in _read(README).splitlines()
               if line.startswith(start + "the claude-cli inference provider")]
    assert len(printed) == 2

    stub = write_stub_claude(tmp_path / "stub", replies=False)
    env = {"KB_DATABASE_URL": "postgresql://example.invalid/none",
           "PATH": f"{stub.directory}:/usr/bin:/bin"}
    loaded = load_config(env=env)
    stub.signed_out()
    (not_ready,) = claude_cli_warnings(loaded, env)
    stub.signed_in(expires=in_days(3.04))
    (ending,) = claude_cli_warnings(loaded, env)

    def as_printed(line: str) -> str:
        line = re.sub(r"\d{4}-\d{2}-\d{2}", "<date>", line)
        return re.sub(r"(: classify_memory, concept_label), [^;]*;", r"\1, ...;", line)

    assert printed[0] == as_printed(printed[0]) and "<date>" in as_printed(printed[1])
    assert [as_printed(line) for line in printed] == [as_printed(not_ready),
                                                      as_printed(ending)]
    assert "not ready" not in ending and "fail" not in ending


def test_the_first_search_says_what_the_embedder_field_means():
    """With embedding off by the config, `search_memories` answers `"embedder":
    "unavailable"`, the word it also uses for an embedder that did not answer. The shape
    of the tool's result is not public and is not changed here; step 6, which prints the
    document, says what the field means on this install, and the example host's README
    sends its reader there."""
    step = _folded(_section(_read(QUICKSTART), "6. First search"))
    for needed in ('`"embedder"` is `"unavailable"`', "Nothing failed.",
                   "This install has no embedder, because the config says `[embedding] "
                   "enabled = false`",
                   'The field reads `"ok"` once an embedder is configured'):
        assert needed in step, needed
    example = _folded(_read(ROOT / "KB_SDK" / "examples" / "orchard_desk" / "README.md"))
    assert '`"embedder": "unavailable"`' in example
    assert "embedding is off in this config, and nothing failed" in example


def _plain(text: str) -> str:
    """`text` on one line with its code marks dropped, so a sentence a guide prints with
    `--llm anthropic` in backticks compares with the one the command prints."""
    return _folded(text).replace("`", "")


def test_the_guides_say_whom_a_claude_code_login_is_for_where_they_offer_it():
    """One sentence, the command's own: in the quickstart where the choice is listed and
    again where it is explained, in the package README where `kb init` is described, and
    in the setup guide's provider decision (which names the providers of a routing file
    and not the options of `kb init`)."""
    from ego_os.init import CLAUDE_CODE_BOUNDARY

    without_options = CLAUDE_CODE_BOUNDARY.replace(
        " (--llm anthropic or --llm openai-compatible)", "")
    assert without_options != CLAUDE_CODE_BOUNDARY and without_options.endswith("API key.")

    quickstart = _read(QUICKSTART)
    levels = _section(quickstart, "Three levels")
    offered = levels[levels.index("- **Your Claude Code login.**"):
                     levels.index("To change one task's provider or model")]
    assert CLAUDE_CODE_BOUNDARY in _plain(offered)
    assert "kb init --llm claude-code" in _plain(offered)
    explained = levels[levels.index("### Your Claude Code login"):]
    assert CLAUDE_CODE_BOUNDARY in _plain(explained)
    # What the guide cannot settle is said beside it, and not settled.
    for needed in ("whether a background service is ordinary use of Claude Code is "
                   "Anthropic's to say",
                   "never collects, stores or passes on a Claude credential",
                   "use an API key when in doubt"):
        assert needed in _folded(explained), needed

    assert CLAUDE_CODE_BOUNDARY in _plain(_section(_read(README), "The `kb` command"))
    decisions = _read(ROOT / "docs" / "setup" / "README.md")
    assert without_options in _folded(decisions)
    assert _folded(decisions).index("claude-cli") < _folded(decisions).index(without_options)


def test_the_quickstart_has_the_token_recipe_for_a_server_or_a_container():
    """The recipe, in order: install the command, make a token where a browser is, set it
    in the service's environment, keep the two API-key variables out, write the config.
    It says the engine removes the two variables anyway and never runs `--bare`, and the
    variables it names are the ones the engine's rule is about."""
    from kb_core.ingest.claude_cli_client import OAUTH_TOKEN_VAR, cli_subprocess_env

    levels = _section(_read(QUICKSTART), "Three levels")
    recipe = levels[levels.index("**On a server or in a container**"):]
    steps = re.findall(r"^(\d)\. (.*?)(?=^\d\. |^\S)", recipe, flags=re.DOTALL | re.MULTILINE)
    assert [number for number, _ in steps] == ["1", "2", "3", "4", "5"]
    said = [_folded(step) for _, step in steps]
    assert "Install the `claude` command-line tool" in said[0]
    assert "`claude setup-token`" in said[1] and "a machine with a browser" in said[1]
    assert f"Set `{OAUTH_TOKEN_VAR}`" in said[2]
    assert "Never put it in `kb.toml`, `inference.toml` or a command line" in said[2]
    assert "`ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN`" in said[3]
    assert "The engine removes both from the environment it gives `claude` anyway" in said[3]
    assert "`kb init --llm claude-code`" in said[4] and "neither holds the token" in said[4]
    assert "never runs `claude` with `--bare`" in _folded(recipe)

    # What the fourth step says the engine does is what it does.
    handed = cli_subprocess_env({OAUTH_TOKEN_VAR: "fake-oauth-token-for-tests-0000",
                                 "ANTHROPIC_API_KEY": "fake-api-key-for-tests-0000",
                                 "ANTHROPIC_AUTH_TOKEN": "fake-auth-token-for-tests-0000",
                                 "HOME": "/home/example"})
    assert set(handed) == {OAUTH_TOKEN_VAR, "HOME"}

    # And the warning of `kb serve` the guide quotes is the one it prints.
    told = _folded(recipe)
    assert "`kb serve: warning: the claude-cli inference provider is not ready (...)`" in told
    assert ("`kb serve: warning: the claude-cli inference provider is signed in, with an "
            "end in sight (...)`") in told
    assert "replaced with `<secret>`" in told


def test_the_quickstart_s_claude_code_command_runs_signed_in_and_signed_out(tmp_path, capsys):
    """The `kb init --llm claude-code` line of the quickstart, lifted and run twice: with
    a signed-in stand-in for `claude` on the PATH it is given, and with no `claude`
    anywhere. Each time it does what the guide says under the command."""
    from ego_os import init
    from ego_os.cli import _parser
    from kb_core.inference_routing import COMPLETION, TASKS, load_routing
    from tests.stub_claude import write_stub_claude

    levels = _section(_read(QUICKSTART), "Three levels")
    explained = levels[levels.index("### Your Claude Code login"):]
    (arguments,) = _init_commands(explained)
    assert arguments == ["--database-url-env", "ORCHARD_KB_DATABASE_URL", "--llm",
                         "claude-code", "--embed", "none"]
    said = _folded(explained)

    stub = write_stub_claude(tmp_path / "claude", replies=False)
    outcomes = {}
    for name, env in (("in", {"PATH": str(stub.directory)}), ("out", {})):
        directory = tmp_path / name
        directory.mkdir()
        capsys.readouterr()
        status = init.run(_parser().parse_args(["init", *arguments]), env, directory, None)
        out, err = capsys.readouterr()
        assert (status, err) == (0, ""), err                 # "The exit status is still 0"
        assert sorted(p.name for p in directory.iterdir()) == ["inference.toml", "kb.toml"]
        config = tomllib.loads((directory / "kb.toml").read_text(encoding="utf-8"))
        routes = load_routing({}, path=str(directory / "inference.toml"))
        assert {routes[task].provider for task, spec in TASKS.items()
                if spec.kind == COMPLETION} == {"claude-cli"}
        assert init.CLAUDE_CODE_BOUNDARY in out.splitlines()
        outcomes[name] = (config["enrichment"]["llm_passes"], out)

    assert "writes two files either way" in said
    assert "routes the ten completion tasks to `claude-cli`" in said
    assert sum(spec.kind == COMPLETION for spec in TASKS.values()) == 10
    on, out = outcomes["in"]
    assert on is True and "`[enrichment] llm_passes = true`" in said
    assert "claude is signed in with your Claude Code login" in out
    off, out = outcomes["out"]
    assert off is False and "written with `llm_passes = false`" in said
    for way in ("claude auth login", "claude setup-token"):
        assert any(line.strip().startswith(way) for line in out.splitlines()), way
    assert "`claude auth login`, or the token recipe below" in said
    # Both ways to turn the passes on, as the command prints them.
    assert "set `llm_passes = true` under `[enrichment]` in `kb.toml`" in said
    assert "set llm_passes = true under [enrichment] in the kb.toml" in out
    assert "run `kb init --update --llm claude-code`, which asks `claude` again" in said
    assert "run kb init --update --llm claude-code, which does it for you" in out
    assert "`kb init` never asks for a token" in said
    assert [call["mode"] for call in stub.calls()] == ["auth status"]


def test_the_quickstart_walks_the_whole_path():
    text = _read(QUICKSTART)

    # Install, database, config, check, search, serve, attach: each step is first named
    # where the reader takes it.
    steps = ["git+", "#subdirectory=KB_SDK", "docker run", "kb init", "kb config check",
             "kb sync tickets", "search_memories", "kb serve", "kb mcp --attach"]
    missing = [step for step in steps if step not in text]
    assert missing == []
    first = [text.index(step) for step in steps]
    assert first == sorted(first), dict(zip(steps, first, strict=True))

    # The second level's whole recipe, the first level's source setting, and a pushed
    # record shown inside the receiver's envelope.
    for needed in ("--only ingest,mcp", "llm_passes = false", "enrich = false",
                   '"payload"', *LEVELS):
        assert needed in text, needed
    # No level asks the reader to switch the meaning gate off: its prompt is found among
    # the shipped ones whichever enrichment file is in use.
    assert "KB_INSTANCE_MEANING_GATE" not in text

    # Invented hosts only. The one real address is the repository the install lines
    # name, in the form they give it; a host anywhere else must be an invented one.
    installs = r"git\+https://github\.com/[\w.-]+/[\w.-]+\.git#subdirectory=KB_SDK"
    assert re.search(installs, text), "no install line names a repository"
    rest = re.sub(installs, "", text)
    hosts = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9.-]*\.com\b", rest))
    assert hosts, "the guide names no example.com host"
    assert [host for host in hosts
            if host != "example.com" and not host.endswith(".example.com")] == []


def test_the_step_list_of_the_quickstart_is_its_headings():
    """The list at the top names every numbered step, in order, and each entry's link is
    the anchor of the heading it names, so a step added or renamed is added or renamed in
    both places."""
    text = _read(QUICKSTART)
    listed = re.findall(r"^(\d+)\. \[(.+?)\]\(#([^)]+)\)", text.split("\n## ", 1)[0],
                        flags=re.MULTILINE)
    headings = re.findall(r"^## (.*)$", text, flags=re.MULTILINE)
    numbered = [heading for heading in headings if re.match(r"\d+\. ", heading)]
    assert [f"{number}. {title}" for number, title, _ in listed[:-1]] == numbered
    assert [int(number) for number, _, _ in listed] == list(range(1, len(listed) + 1))
    assert [anchor for _, _, anchor in listed[:-1]] == [slug(h) for h in numbered]
    # The last entry is the section the numbered steps lead to.
    assert listed[-1][1:] == ("Three levels", "three-levels")
    assert headings[len(numbered)] == "Three levels"
    assert numbered[4:7] == ["5. Check the config", "6. First search", "7. Serve"]


def test_the_quickstart_starts_from_an_empty_directory():
    """Step 1 gives the commands that make the directory, the environment and the package
    the connector of step 4 goes in, and says once how that package is found: the
    directory is on `PYTHONPATH`. Step 4 points back at it."""
    text = _read(QUICKSTART)
    install = _section(text, "1. Install")
    start = install[install.index("### Starting from an empty directory"):]
    commands = _commands(start)
    assert commands[0] == "mkdir orchard-desk && cd orchard-desk"
    assert [c.split()[0] for c in commands] == ["mkdir", "uv", "source", "uv", "mkdir", "export"]
    assert commands[1].startswith("uv venv") and commands[2] == "source .venv/bin/activate"
    assert commands[4] == "mkdir my_app && touch my_app/__init__.py"
    assert commands[5] == 'export PYTHONPATH="$PWD"'
    for needed in ("Every command of the steps below is run in this directory",
                   "A new shell needs the `source` and `export` lines again"):
        assert needed in _folded(start), needed
    connector = _folded(_section(text, "4. A connector"))
    assert "Save it as `my_app/kb.py`" in connector
    assert '`export PYTHONPATH="$PWD"` of [step 1](#starting-from-an-empty-directory)' \
        in connector


def test_the_quickstart_gives_one_command_for_a_database_of_the_engine_s_own():
    """A reader with nothing but Docker gets PostgreSQL 16 with the three extensions the
    engine needs from one command, and the line that names it for the engine agrees with
    that command: the same role, password placeholder, port and database. The server is
    published to this machine only, every value is a placeholder, and nothing in the
    guide points at a file or a port of the engine's own repository."""
    from kb_core.db import ENGINE_EXTENSIONS

    text = _read(QUICKSTART)
    section = _section(text, "2. The database")
    own = section[section.index("### A database the engine has to itself"):
                  section.index("### The database your application already uses")]
    (block,) = re.findall(r"```bash\n(.*?)```", own, flags=re.DOTALL)
    run, export = block.strip().splitlines()

    words = shlex.split(run)
    assert words[:3] == ["docker", "run", "-d"], run
    image = words[-1]
    assert image == "pgvector/pgvector:pg16"
    options = words[3:-1]
    assert len(options) % 2 == 0, options
    pairs = list(zip(options[::2], options[1::2], strict=True))
    assert [flag for flag, _ in pairs] == ["--name", "-e", "-e", "-p"], pairs
    settings = dict(value.split("=", 1) for flag, value in pairs if flag == "-e")
    assert set(settings) == {"POSTGRES_PASSWORD", "POSTGRES_DB"}, settings
    (published,) = [value for flag, value in pairs if flag == "-p"]
    address, host_port, container_port = published.split(":")
    assert address == "127.0.0.1" and container_port == "5432"

    name, value = shlex.split(export)[1].split("=", 1)
    assert shlex.split(export)[0] == "export"
    # The variable is the one the next step's `kb init` writes into the config.
    (arguments,) = _init_commands(_section(text, "3. `kb.toml`"))
    assert name == arguments[arguments.index("--database-url-env") + 1]
    url = urlsplit(value)
    # No POSTGRES_USER is set, so the image's role is `postgres`, its superuser.
    assert (url.scheme, url.username) == ("postgresql", "postgres")
    assert url.password == settings["POSTGRES_PASSWORD"] == "<password>"
    assert (url.hostname, str(url.port)) == (address, host_port)
    assert url.path == "/" + settings["POSTGRES_DB"]

    # What the engine needs is what the section says the image offers.
    opening = _folded(section.split("###", 1)[0])
    named = re.search(r"with three extensions available: (.*?)\.", opening)
    assert named is not None, opening
    assert set(re.findall(r"`([a-z_]+)`", named.group(1))) == set(ENGINE_EXTENSIONS)
    said = _folded(own)
    bullet = said[said.index("**The image**"):said.index("**The engine installs itself.**")]
    assert "PostgreSQL 16" in bullet
    assert set(re.findall(r"`([a-z_]+)`", bullet)) - {"orchard"} == set(ENGINE_EXTENSIONS)
    for needed in ('`mode = "managed"`, which the next step writes',
                   "creates the three extensions and the schema `kb`",
                   "publishes the server to this machine only",
                   "**If port 5432 is taken**", "the port in the URL",
                   "the same one in both lines",
                   "A database that also holds your application's tables is not set up "
                   "this way", "(recipes/shared-database.md)"):
        assert needed in said, needed
    # The reader who ran the command is sent past the other case, whose URL would
    # replace the one just set.
    other = section[section.index("### The database your application already uses"):]
    assert "If you ran the command above, go on to [step 3](#3-kbtoml)." in other
    assert other.index("go on to [step 3]") < other.index("export ORCHARD_KB_DATABASE_URL")

    # Nothing of the repository's own setup: its compose file, its database, its port.
    for never in ("docker compose", "docker-compose", "kb_mcp", "5433", "KB_Core"):
        assert never not in text, never


def test_the_first_search_of_the_quickstart_follows_the_config_check():
    """The step exists where a reader needs it, right after the config is known to be
    good and before anything long-running: one sync, then a script that calls the public
    tool `search_memories` on the MCP server over stdio and prints the text it returns.
    The script imports the MCP client and nothing of the engine, because the engine has
    no public search in Python."""
    from tests.test_public_surface import MCP_TOOLS

    text = _read(QUICKSTART)
    step = _section(text, "6. First search")
    assert _commands(step) == ["kb sync tickets", "python search.py"]
    script = _marked_block(step, "python", "# search.py")
    compile(script, "search.py", "exec")
    assert step.index("kb sync tickets") < step.index("# search.py") < step.index(
        "python search.py")
    assert re.findall(r"^(?:from|import) (\S+)", script, flags=re.MULTILINE) == [
        "asyncio", "os", "sys", "mcp", "mcp.client.stdio"]
    (tool, arguments), = re.findall(r'call_tool\("(\w+)", (\{.*?\})\)', script)
    assert tool == "search_memories" and tool in MCP_TOOLS
    assert arguments == '{"query": "refund window"}'
    for needed in ('args=["-m", "ego_os", "mcp"]', "command=sys.executable",
                   "env=dict(os.environ)", "stdio_client(server)", "print(part.text)"):
        assert needed in script, needed
    said = _folded(step)
    for needed in ("`[tickets] upserted=2 deleted=0 errors=0`",
                   "`policy: shipped defaults (no policy.toml)`",
                   "the first command that opens the database",
                   "the ticket titled `Refund window`",
                   "**It needs the `server` extra**", "**Nothing has to be running.**",
                   "**An agent does the same**", "[step 9](#9-attach-an-agent)"):
        assert needed in said, needed
    # The install line of step 1 asks for that extra.
    assert "the first search (step 6)" in _folded(_section(text, "1. Install"))


def test_the_quickstart_reaches_a_first_search(database, tmp_path):
    """The guide, followed: the `kb init` command of step 3, the `[[source]]` and `[mcp]`
    tables added to the file it wrote, the connector of step 4, the check of step 5, the
    sync and the script of step 6. Every file and command is lifted from the Markdown as
    printed and run in a directory that holds nothing else, with an environment built
    from nothing: the variable the guide names holds the database, and `PYTHONPATH` the
    directory, as step 1 sets it. The script prints the refund ticket."""
    text = _read(QUICKSTART)
    host = tmp_path / "orchard-desk"
    host.mkdir()
    (arguments,) = _init_commands(_section(text, "3. `kb.toml`"))
    variable = arguments[arguments.index("--database-url-env") + 1]
    env = clean_env(tmp_path / "home", PYTHONPATH=str(host), **{variable: database})

    def run(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, *argv], cwd=host, env=env, text=True,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=300)

    # Step 1: the package. Step 3: the command, then the two tables added by hand.
    (host / "my_app").mkdir()
    (host / "my_app" / "__init__.py").write_text("", encoding="utf-8")
    done = run("-m", "ego_os", "init", *arguments)
    assert done.returncode == 0, done.stdout + done.stderr
    shown = _marked_block(text, "toml", "# kb.toml")
    by_hand = [table for table in shown.split("\n\n")
               if table.startswith(("[[source]]", "[mcp]"))]
    assert len(by_hand) == 2, by_hand
    config = host / "kb.toml"
    config.write_text(config.read_text(encoding="utf-8") + "\n" + "\n\n".join(by_hand),
                      encoding="utf-8")
    assert tomllib.loads(config.read_text(encoding="utf-8")) == tomllib.loads(shown)

    # Step 4, step 5.
    (host / "my_app" / "kb.py").write_text(_marked_block(text, "python", "# my_app/kb.py"),
                                           encoding="utf-8")
    done = run("-m", "ego_os", "config", "check")
    assert (done.returncode, done.stdout) == (0, f"ok: {config.resolve()}\n"), done.stderr

    # Step 6: the sync says what the guide says it says, and the script finds the ticket.
    step = _section(text, "6. First search")
    done = run("-m", "ego_os", "sync", "tickets")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.strip() == "[tickets] upserted=2 deleted=0 errors=0"
    assert "policy: shipped defaults (no policy.toml)" in done.stderr
    (host / "search.py").write_text(_marked_block(step, "python", "# search.py"),
                                    encoding="utf-8")
    done = run("search.py")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Refund window" in done.stdout, done.stdout + done.stderr
    assert "thirty days after a sale" in done.stdout
    # The other ticket shares no word with the query, and no model widened the search.
    assert "Card reader" not in done.stdout
    # Nothing but the host's own files was left in its directory.
    assert sorted(p.name for p in host.iterdir() if p.name != "__pycache__") == [
        "kb.toml", "my_app", "search.py"]


# ---- the personal quickstart ---------------------------------------------------------------

def _personal_init() -> list[str]:
    """The arguments of the page's first `kb init` command, the one that sets it up."""
    return _init_commands(_section(_read(PERSONAL), "4. Set it up and start it"))[0]


def test_every_kb_command_and_option_of_the_personal_quickstart_exists():
    """Each `kb` command of a shell block parses as printed. In the prose, each command in
    backticks is one the parser has, and each option belongs to `kb init`, or is one of the
    two of other programs the page names."""
    from ego_os.cli import _parser

    text = _read(PERSONAL)
    parser = _parser()
    printed = [c for c in _commands(text) if c.startswith("kb ")]
    assert len(printed) == 4, printed
    for command in printed:
        parser.parse_args(shlex.split(command)[1:])

    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    spans = [" ".join(span.split()) for span in re.findall(r"`([^`]+)`", prose)]
    commands = {span for span in spans if span.startswith("kb ")}
    assert commands == {"kb init", "kb init --update", "kb serve", "kb doctor",
                        "kb sync notes"}
    for command in commands:
        parser.parse_args(command.split()[1:])
    init_options = set(parser.parse_args(["init"]).parser._option_string_actions)
    options = {word for span in spans if span.startswith("--") for word in span.split()
               if word.startswith("--")}
    assert options - init_options == {"--scope"}, options       # `claude mcp add`'s own
    assert {"--port", "--update", "--embed-model"} <= options


def test_the_personal_quickstart_describes_what_its_kb_init_writes(tmp_path, monkeypatch,
                                                                   capsys):
    """The page's command, run beside a folder of notes, writes the source, the listener
    and the switches the page describes, and ends with the line the page has the reader
    run. The two `--update` commands then change what the page says and keep a table a
    person added."""
    from ego_os import init
    from ego_os.cli import _parser
    from kb_core.config.models import Ingest

    text = _read(PERSONAL)
    home, setup = tmp_path / "home", tmp_path / "my-kb"
    for folder in ("Notes", "OtherNotes"):
        (home / folder).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    with fake_embeddings() as ollama:
        monkeypatch.setattr(init, "OLLAMA_URL", ollama.openai_url)
        out = _run_init(setup, _personal_init(), capsys)
    connect = _section(text, "5. Connect Claude Code and ask")
    assert out.splitlines()[-1].strip() == _commands(connect)[0]
    assert sorted(p.name for p in setup.iterdir()) == ["inference.toml", "kb.toml"]

    def written() -> dict:
        return tomllib.loads((setup / "kb.toml").read_text(encoding="utf-8"))

    first = written()
    assert first["database"]["url"] == {"env": "KB_DATABASE_URL"}
    assert first["embedding"] == {"enabled": True}
    assert first["enrichment"] == {"llm_passes": False}
    assert first["mcp"] == {"host": "127.0.0.1", "port": 3000}
    (source,) = first["source"]
    assert (source["name"], source["every"], source["enrich"]) == ("notes", "tick", True)
    assert source["options"] == {"vault": str(home / "Notes"), "layer": "Notes",
                                 "stamp": False}
    folded = _folded(text)
    for needed in ("writes `kb.toml` and `inference.toml`",
                   "`stamp = false` under `[source.options]` in `kb.toml`",
                   f"every {Ingest().tick:g} seconds",
                   f"`ollama pull {init.OLLAMA_MODEL}`",
                   "**needs a new database**"):
        assert needed in folded, needed
    assert init.CALLS_PER_NOTE == 5 and "up to five calls" in folded

    with (setup / "kb.toml").open("a", encoding="utf-8") as f:
        f.write("\n[ingest]\ntick = 30   # mine\n")
    folder, login = _init_commands(_section(text, "7. Change your mind"))
    for arguments in (folder, login):
        # No `claude` is on the PATH given, so it counts as not signed in.
        status = init.run(_parser().parse_args(["init", *arguments]),
                          {"PATH": str(tmp_path)}, setup, None)
        assert (status, capsys.readouterr().err) == (0, ""), arguments
    source["options"]["vault"] = str(home / "OtherNotes")
    assert written() == {**first, "source": [source], "ingest": {"tick": 30}}
    assert "tick = 30   # mine\n" in (setup / "kb.toml").read_text(encoding="utf-8")


def test_the_personal_quickstart_s_question_shares_no_word_with_its_note():
    """The example shows search by meaning only while no word of the question is in the
    note."""
    section = _section(_read(PERSONAL), "5. Connect Claude Code and ask")
    (note,) = re.findall(r"```markdown\n(.*?)```", section, flags=re.DOTALL)
    (question,) = re.findall(r"^> Search my knowledge base: (.*)$", section, re.MULTILINE)
    asked, held = (set(re.findall(r"\w+", words.lower())) for words in (question, note))
    assert len(asked) >= 5 and len(held) >= 8
    assert not asked & held


def test_the_personal_quickstart_installs_and_starts_what_its_commands_need():
    """The install line is the SDK quickstart's own, the Python floor the package's, and
    the URL names the server the `docker` line starts, published to this machine only."""
    text = _read(PERSONAL)
    install = [c for c in _commands(_section(text, "2. Install")) if c.startswith("uv pip ")]
    assert len(install) == 1 and install[0] in _commands(
        _section(_read(QUICKSTART), "1. Install"))
    floor = tomllib.loads((ROOT / "KB_SDK" / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"]["requires-python"].removeprefix(">=")
    assert f"Python {floor} or newer" in _folded(text)

    run, export = _commands(_section(text, "3. Start the database"))
    words = shlex.split(run)
    assert words[:3] == ["docker", "run", "-d"] and words[-1] == "pgvector/pgvector:pg16"
    settings = dict(words[n + 1].split("=", 1) for n, w in enumerate(words) if w == "-e")
    address, port, inside = words[words.index("-p") + 1].split(":")
    assert (address, inside) == ("127.0.0.1", "5432")
    name, value = shlex.split(export)[1].split("=", 1)
    url = urlsplit(value)
    assert name == "KB_DATABASE_URL"
    assert (url.username, url.password) == ("postgres", settings["POSTGRES_PASSWORD"])
    assert (url.hostname, str(url.port), url.path) == (address, port,
                                                       "/" + settings["POSTGRES_DB"])


def test_the_personal_quickstart_reaches_a_doctor_with_nothing_to_say(database, tmp_path,
                                                                      monkeypatch, capsys):
    """The page, followed: `kb init` over a folder that holds the page's note, `kb serve`,
    and `kb doctor`, which prints the lines the page shows, but for the paths, the port and
    the embedder's address. The folder is as it was."""
    from ego_os import init

    text = _read(PERSONAL)
    home, setup, port = tmp_path / "home", tmp_path / "my-kb", free_port()
    env = clean_env(home, KB_DATABASE_URL=database)
    (home / "Notes").mkdir()
    (note,) = re.findall(r"```markdown\n(.*?)```", text, flags=re.DOTALL)
    (home / "Notes" / "Bicycle.md").write_text(note, encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    (shown,) = re.findall(r"```text\n(.*?)```", _section(
        text, "6. When something does not work"), flags=re.DOTALL)

    kb = [sys.executable, "-m", "ego_os"]
    with fake_embeddings() as ollama:
        monkeypatch.setattr(init, "OLLAMA_URL", ollama.openai_url)
        _run_init(setup, [*_personal_init(), "--port", str(port)], capsys)
        with running([*kb, "serve"], env=env, cwd=setup) as serve:
            wait_for_port(port, serve)
            deadline = time.monotonic() + 60
            while True:
                done = subprocess.run([*kb, "doctor"], cwd=setup, env=env, text=True,
                                      stdin=subprocess.DEVNULL, capture_output=True,
                                      timeout=120)
                # Until the note is embedded the database holds no vector yet.
                if "vectors are its own" in done.stdout or time.monotonic() > deadline:
                    break
                time.sleep(0.5)
    printed = done.stdout
    for here, on_the_page in ((str((setup / "kb.toml").resolve()), "/Users/you/my-kb/kb.toml"),
                              (str(setup / "kb.toml"), "/Users/you/my-kb/kb.toml"),
                              (str(home / "Notes"), "/Users/you/Notes"),
                              (ollama.openai_url, "http://127.0.0.1:11434/v1"),
                              (f"127.0.0.1:{port}/", "127.0.0.1:3000/")):
        printed = printed.replace(here, on_the_page)
    assert (done.returncode, printed) == (0, shown), done.stderr + serve.output()
    assert [p.name for p in (home / "Notes").iterdir()] == ["Bicycle.md"]
    assert (home / "Notes" / "Bicycle.md").read_text(encoding="utf-8") == note


def test_the_guides_say_that_a_file_that_cannot_be_named_or_read_stops_removals(
        database, tmp_path, monkeypatch, capsys):
    """One such file, and a deleted note stays stored until it has another name. Two names
    that differ only in punctuation stop nothing."""
    from ego_os.cli import main

    notes, setup = tmp_path / "Notes", tmp_path / "my-kb"
    notes.mkdir()
    for name in ("Bicycle.md", "Rust.md", "Paint.md", "A b.md", "A-b.md"):
        (notes / name).write_text(f"# {name}\n", encoding="utf-8")
    _run_init(setup, ["--notes", str(notes)], capsys)
    monkeypatch.setenv("KB_DATABASE_URL", database)
    monkeypatch.chdir(setup)

    def synced() -> str:
        main(["sync", "notes"])
        return capsys.readouterr().out

    assert synced() == "[notes] upserted=4 deleted=0 errors=1\n"
    (notes / "Rust.md").unlink()
    assert synced() == "[notes] upserted=3 deleted=1 errors=1\n"
    (notes / "Paint.md").unlink()
    (notes / "笔记.md").write_text("# Notes\n", encoding="utf-8")
    assert synced() == "[notes] upserted=2 deleted=0 errors=2\n"
    (notes / "笔记.md").rename(notes / "Diary.md")
    assert synced() == "[notes] upserted=3 deleted=1 errors=1\n"

    page = _read(PERSONAL)
    assert "**nothing is removed**" in _folded(
        _section(page, "6. When something does not work"))
    assert "[nothing is removed](#6-when-something-does-not-work)" in _folded(
        _section(page, "7. Change your mind"))
    assert "nothing is removed from the database" in _folded(_read(README))


def test_the_quickstart_says_which_role_the_engine_connects_as():
    """The headline case is the engine in the database the host application already
    uses, and there the engine refuses to start as a superuser or as the application's
    own role. A reader who is not told so meets the refusal on the first start."""
    section = _folded(_section(_read(QUICKSTART), "2. The database"))

    # The role, who is refused, and where the statements that create it are.
    assert "role of its own" in section
    assert re.search(r"holds nothing on your tables", section), section
    assert re.search(r"superuser is refused[^.]*\. So is the role your application "
                     r"connects as", section), section
    assert "(recipes/shared-database.md)" in section
    # `managed` with a superuser is for a database that holds nothing else.
    assert re.search(r"`managed`:[^|]*superuser[^.]*\.[^|]*database the engine has to "
                     r"itself", section), section
    # What the engine promises is about the host's tables. In `managed` mode it does
    # create something outside its schema: a missing extension.
    assert "creates, reads and changes none of your tables" in section
    assert "nothing outside it" not in section


def test_the_quickstart_first_serves_what_needs_no_model():
    """The guide's config enriches nothing, so the first command a reader runs starts the
    two services that config has work for, and the five-service start is named after it."""
    section = _section(_read(QUICKSTART), "7. Serve")
    commands = re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL)
    assert commands[0].strip() == "kb serve --only ingest,mcp"
    plain = re.search(r"`kb serve` with no option", section)
    assert plain is not None and plain.start() > section.index(commands[0])
    # With nothing sent to a model no provider is asked, so the guide promises no warning
    # on this first start (it used to say one named `embed` every time).
    said = _folded(section)
    assert "no provider is asked and no such warning is printed" in said
    assert "on every start" not in said
    # And the next step says the receiver it switches on needs a restart to exist.
    push = _folded(_section(_read(QUICKSTART), "8. Push records"))
    assert "read when `kb serve` starts: stop it, set the variable in its shell, and " \
           "start it again" in push


def test_the_quickstart_gives_every_reason_for_exit_status_two():
    """`kb mcp --attach` exits 2 for a config it cannot read as well as for a mistake on
    the command line: without `--url` the config is where the address comes from."""
    section = _section(_read(QUICKSTART), "9. Attach an agent")
    row = [line for line in section.splitlines() if line.startswith("| 2 |")]
    assert len(row) == 1, row
    assert "usage error" in row[0]
    assert re.search(r"config that cannot be read[^|]*no `--url`", row[0]), row[0]


def test_the_operator_guide_says_where_a_connector_must_be_importable():
    section = _folded(_section(_read(OPERATIONS), "Adding your own sources"))
    for needed in ("`kb-mcp`", "`kb serve`", "importable"):
        assert needed in section, needed
    # One source that cannot be built stops a sync of any source, not only its own.
    assert re.search(r"cannot be built[^.]*`sync_source`[^.]*`kb-mcp-sync`[^.]*every source",
                     section), section
    # Not only the daemon imports a connector, and a connector of the host's own lives in
    # a package of its own, never inside the engine.
    assert "importable by the daemon" not in section
    assert "KB_Core/src/kb_core/connectors/" not in section


def test_the_operator_guide_names_every_process_that_resolves_the_config():
    """`kb-mcp-sync` resolves the whole config at start as the daemons and `kb-mcp` do, so
    the paragraph that says what differs without a `kb.toml` names it too."""
    section = _folded(_section(_read(OPERATIONS), "Configuration (kb.toml)"))
    match = re.search(r"One thing differs.*?(?=Copy \[)", section)
    assert match is not None, section
    for needed in ("`kb-mcp`", "`kb-mcp-sync`", "`sync_source`", "`sources.toml`"):
        assert needed in match.group(0), needed


def test_the_readme_test_command_names_no_login():
    """No documented setup has a role `kb` with the password `kb` on the docker-compose
    port, so the README gives a placeholder, as the other guides do."""
    text = _read(README)
    assert "@localhost:5433" not in text
    assert "kb:kb@" not in text


def test_every_test_command_of_the_readme_names_the_test_database():
    """Without `KB_TEST_DATABASE_URL` the suite does not refuse: it falls back to the
    address built into `tests/conftest.py` and creates and drops its scratch databases
    on whatever server answers there. The tests that are not marked `install` make
    those databases too. So each command the README gives for running the tests sets
    the variable on its own line, and a reader who copies either line of the block
    runs it against the server they chose."""
    section = _section(_read(README), "Tests")
    commands = [line.strip() for block in re.findall(r"```bash\n(.*?)```", section, re.DOTALL)
                for line in block.splitlines() if re.search(r"\bpytest\b", line)]
    assert len(commands) >= 2, commands
    assert [c for c in commands if '-m "not install"' in c], commands
    for command in commands:
        assert re.match(r"KB_TEST_DATABASE_URL=\S.* uv run pytest\b", command), command


def test_the_guides_say_the_same_about_a_test_run_without_the_database_variable():
    """The README's commands set `KB_TEST_DATABASE_URL`; the contributor guide and the
    operator guide give `uv run pytest -m "not install"` without it. Both are right only
    because the address the suite falls back to is the docker-compose test database, so
    each guide says that, says the suite makes and drops databases on whatever server
    answers there, and sends any other server to the variable. The address is read from
    the fixture and the compose files, so a guide cannot keep saying it after it moves."""
    fallback = re.search(r'"KB_TEST_DATABASE_URL", "postgresql://([^:"]+):([^@"]+)@([^:/"]+):(\d+)/([^"]+)"',
                         (ROOT / "KB_SDK" / "tests" / "conftest.py").read_text(encoding="utf-8"))
    assert fallback is not None
    role, password, host, port, name = fallback.groups()
    compose = (ROOT / "KB_Core" / "docker-compose.yml").read_text(encoding="utf-8")
    roles = (ROOT / "KB_Core" / "db" / "init" / "02-roles.sh").read_text(encoding="utf-8")
    assert f'"127.0.0.1:${{DB_HOST_PORT:-{port}}}:5432"' in compose
    assert host == "localhost"
    assert f"CREATE ROLE {role} LOGIN" in roles and 'test_pass="${KB_TEST_PASSWORD:-' + password + '}"' in roles
    assert re.search(rf"^for db in {re.escape(name)} ", roles, re.MULTILINE)

    readme = _folded(_section(_read(README), "Tests"))
    assert "every run needs it" not in readme
    for needed in ("A run without it does not refuse", "`docker compose up -d` in `KB_Core/`",
                   f"port {port} of `localhost`", f"the role `{role}`",
                   "(../docs/operations.md#tests-and-ci)", "does not check which server answers",
                   "set the variable on any other server"):
        assert needed in readme, needed

    operations = _section(_read(OPERATIONS), "Tests and CI")
    paragraph = [p for p in operations.split("\n\n") if "(cd KB_SDK && uv run pytest" in p]
    assert len(paragraph) == 1, paragraph
    for needed in ("sets no `KB_TEST_DATABASE_URL`", "does not refuse", f"port {port} as `{role}`",
                   "`kb_sdk_test_*` databases on whatever server answers there",
                   "On any other server", "(../KB_SDK/README.md#tests)"):
        assert needed in _folded(paragraph[0]), needed

    # The contributor guide of the engine's own repository gives the command in a block
    # to paste. A tree whose contributor guide gives no `KB_SDK` command (the SDK
    # repository's sends the reader to its README, which sets the variable first) has
    # nothing to hold here.
    contributing = _read(ROOT / "CONTRIBUTING.md")
    if "(cd KB_SDK && uv run pytest" in contributing:
        section = _folded(_section(contributing, "Running the tests"))
        for needed in ("No line above sets `KB_TEST_DATABASE_URL`", f"port {port} of `localhost`",
                       "do not check which server answers there", "`kb_sdk_test_*`",
                       "on any other server set the variable first"):
            assert needed in section, needed


def _commands(section: str) -> list[str]:
    """The commands of a section's `bash` blocks, one string each: a line that ends in a
    backslash is joined with the next, as a shell reads it."""
    blocks = re.findall(r"```bash\n(.*?)```", section, re.DOTALL)
    joined = [re.sub(r"\\\n\s*", "", block) for block in blocks]
    return [line.strip() for block in joined for line in block.splitlines() if line.strip()]


# The extras the shipped commands need, which is what the guides' install lines name:
# clustering (`kb serve`'s consolidation) and everything that serves HTTP or MCP. The
# `telemetry` extra is no command's, so it is in the README's table of extras and in no
# install line.
COMMAND_EXTRAS = ("graph", "server")


def test_the_readme_installs_the_wheels_as_files_with_uv_pip_and_poetry():
    """The wheels are installed by naming the files, with each tool a host may use, and
    built by the one command that checks them. The lines are pinned as written, because
    each was run as written, under zsh and bash, with all three tools:

    - everything is the wheel of `ego-os` by its full file name with the extras the
      commands need (`COMMAND_EXTRAS`), in quotes, and `ego_os_*.whl`, which matches the
      four siblings and not that file;
    - the headless engine is four files by name. `ego_os_*.whl` is never part of it: it
      matches the MCP server's wheel, which brings uvicorn and Starlette.

    An unquoted `.whl[` is never written: a shell reads the brackets as a pattern (zsh
    stops with "no matches found"). And no guide gives the directory to an installer as a
    place to look packages up by name: with a package index in use, pip then asks the
    index for all five names, and they are published nowhere."""
    readme = _read(README)
    section = re.split(r"^### ", readme.split("### From wheels\n", 1)[1],
                       maxsplit=1, flags=re.MULTILINE)[0]
    commands = _commands(section)
    built = [c for c in commands if "KB_SDK/scripts/build_wheels.py --out-dir" in c]
    assert built, commands
    # The script exists where the command says, and the directory the recipes install
    # from is the one the build command fills.
    assert (ROOT / "KB_SDK" / "scripts" / "build_wheels.py").is_file()
    directory = built[0].split("--out-dir", 1)[1].strip()
    assert directory

    # The file names carry the one version of the five, read from where it is written.
    version = tomllib.loads((ROOT / "KB_SDK" / "pyproject.toml").read_text(
        encoding="utf-8"))["project"]["version"]
    extras = ",".join(COMMAND_EXTRAS)

    def wheel(package: str) -> str:
        return f"{directory}/{package}-{version}-py3-none-any.whl"

    everything = f'"{wheel("ego_os")}[{extras}]" {directory}/ego_os_*.whl'
    headless = " ".join(wheel(package) for package in (
        "ego_os", "ego_os_core", "ego_os_retrieval", "ego_os_connectors"))
    installs = [c for c in commands if c not in built]
    assert installs == [f"uv pip install {everything}", f"python -m pip install {everything}",
                        f"poetry add {everything}", f"uv pip install {headless}"], installs
    # The other two tools take the same four files, said in words beside that block.
    assert ("`python -m pip install` and `poetry add` take the same four files"
            in _folded(section))

    # In the whole file and in the quickstart: brackets after a wheel's name only inside
    # quotes, and the glob only where every sibling is meant.
    quickstart = _read(QUICKSTART)
    for text in (readme, quickstart):
        for line in text.splitlines():
            for found in re.finditer(r"\.whl\[", line):
                assert line.count('"', 0, found.start()) % 2 == 1, line
        assert "/*.whl" not in text
    assert "ego_os_*.whl" not in headless and "ego_os_mcp" not in headless

    assert "--find-links" not in readme and "--find-links" not in quickstart
    # The quickstart warns pip off the git URL only, and sends it to the wheels.
    install = _folded(_section(quickstart, "1. Install"))
    assert "Do not use pip with the git URL." in install
    assert "README.md#from-wheels" in install


def test_the_guides_install_lines_name_the_extras_their_commands_need():
    """An install without extras is the headless engine. The quickstart runs `kb serve`,
    the push receiver and `kb mcp --attach`, and its last level runs every service, so
    its install lines ask for both extras the commands need (`COMMAND_EXTRAS`); the
    reference shows both installs from the git URL and says which is which; and the
    operator guide's installed engine runs the dashboard API, the gateway, consolidation
    and the MCP listeners, so it asks for both. `telemetry` is no command's: the README's
    table of extras names it with every other declared one. No guide tells a reader to ask
    a package index for the package by name."""
    declared = sorted(tomllib.loads((ROOT / "KB_SDK" / "pyproject.toml").read_text(
        encoding="utf-8"))["project"]["optional-dependencies"])
    assert set(COMMAND_EXTRAS) < set(declared)
    full = f"ego-os[{','.join(COMMAND_EXTRAS)}] @ git+"

    # Three install lines: into a project, into another environment, and the one of the
    # commands that start from an empty directory.
    quickstart = [c for c in _commands(_section(_read(QUICKSTART), "1. Install"))
                  if c.startswith(("uv add ", "uv pip install "))]
    assert [c.split(" ", 2)[:2] for c in quickstart] == [["uv", "add"], ["uv", "pip"],
                                                         ["uv", "pip"]]
    assert all(f'"{full}' in command for command in quickstart), quickstart

    readme = _read(README)
    from_git = _commands(readme.split("### From a git URL\n", 1)[1].split("\n### ", 1)[0])
    assert [c for c in from_git if f'"{full}' in c] and [c for c in from_git
                                                        if '"ego-os @ git+' in c], from_git
    assert all(c.startswith(("uv pip install ", "uv add ")) for c in from_git), from_git
    installing = _folded(readme.split("\n## Installing\n", 1)[1].split("\n## ", 1)[0])
    assert "An install without extras is headless." in installing
    for extra in declared:
        assert f"| `{extra}` |" in readme, extra

    operations = _read(OPERATIONS)
    assert f'"{full}<the engine repository>@<tag or commit>#subdirectory=KB_SDK"' in operations
    assert '"ego-os @ git+' not in operations

    # `pip install` followed by the name is only ever the start of a git URL requirement
    # (`ego-os @ git+...`, with or without extras), which uv resolves from the repository.
    by_name = r"pip install ['\"]?ego-os(?!(\[[a-z,]+\])? @ git\+)"
    for path in (README, QUICKSTART, PERSONAL, OPERATIONS, CHANGELOG, ROOT / "KB_Core" / "README.md"):
        assert not re.search(by_name, _read(path)), path.name


def test_the_readme_says_the_packages_are_typed_and_names_what_proves_it():
    """The README tells a host its type checker reads the packages, and points at the
    example host and the script that checks it. Both are where it says, and the two
    spellings it says a checker accepts are the ones that host is written in."""
    readme = _read(README)
    section = _folded(readme.split("## Building a config in Python\n", 1)[1]
                      .split("\n## ", 1)[0])
    assert "`py.typed`" in section
    assert "(examples/typed_host/host.py)" in section
    assert "(examples/typed_host/first_sync.py)" in section
    assert "`scripts/ci/typecheck.sh`" in section
    assert "`source=` with a tuple" in section and "`timedelta`" in section
    host = ROOT / "KB_SDK" / "examples" / "typed_host" / "host.py"
    assert (ROOT / "scripts" / "ci" / "typecheck.sh").is_file()
    code = host.read_text(encoding="utf-8").split('"""', 2)[2]
    assert "source=(" in code and "every=timedelta(" in code
    assert "sources=" not in code


def test_the_first_python_example_of_both_guides_is_the_type_checked_one():
    """The first Python a host copies is the README's example of a config built in code,
    which the quickstart repeats. Both are, line for line, the file the type check reads
    (`scripts/ci/typecheck.sh` names it), so neither guide can show a spelling a checker
    refuses or a field that is not public without that check failing."""
    example = ROOT / "KB_SDK" / "examples" / "typed_host" / "first_sync.py"
    code = example.read_text(encoding="utf-8").split('"""', 2)[2].strip()
    assert code.startswith("from ego_os import ") and "source=(" in code
    assert "check \"$host_dir\" first_sync.py" in _read(ROOT / "scripts" / "ci" / "typecheck.sh")

    def blocks(text: str) -> list[str]:
        found = re.findall(r"^( *)```python\n(.*?)^\1```$", text, flags=re.DOTALL | re.MULTILINE)
        return [textwrap.dedent(body).strip() for _indent, body in found]

    in_readme = blocks(_read(README).split("## Building a config in Python\n", 1)[1]
                       .split("\n## ", 1)[0])
    assert in_readme == [code]
    in_quickstart = blocks(_read(QUICKSTART).split("**The config in Python.**", 1)[1]
                           .split("\n- **", 1)[0])
    assert in_quickstart == [code]


def test_the_guides_link_the_example_host_and_its_readme_gives_the_commands_that_are_run():
    """The quickstart and the package README each send a reader to the runnable example,
    by a link that leads to its README. That README says in its first paragraph that the
    example is in no wheel, and its shell lines are the ones written out here: the ones
    `tests.example_host.run_example` lifts and runs, in that order. Its `kb init` is the
    command of the quickstart's step 3, so the config the example runs on is the one the
    guide explains."""
    from tests import example_host

    quickstart = _read(QUICKSTART)
    target = "../../KB_SDK/examples/orchard_desk/README.md"
    linking = [line for line in quickstart.splitlines() if f"({target})" in line]
    assert len(linking) == 1, linking
    assert (QUICKSTART.parent / target).resolve() == example_host.README.resolve()
    assert example_host.README.is_file()
    # It stands in a bullet of its own, after the numbered steps, and not inside the
    # one that holds the type-checked example.
    good_to_know = _section(quickstart, "Good to know")
    bullet = [b for b in re.split(r"^- \*\*", good_to_know, flags=re.MULTILINE) if target in b]
    assert len(bullet) == 1 and bullet[0].startswith("An example you can run.**"), bullet
    assert "```" not in bullet[0]
    said = _folded(bullet[0])
    assert "in no wheel" in said and "needs a checkout" in said

    readme = _read(README)
    building = readme.split("## Building a config in Python\n", 1)[1].split("\n## ", 1)[0]
    assert building.count("(examples/orchard_desk/README.md)") == 1
    assert readme.count("examples/orchard_desk/README.md") == 1
    assert (README.parent / "examples" / "orchard_desk" / "README.md") == example_host.README

    example = example_host.README.read_text(encoding="utf-8")
    opening = _folded(example.split("\n\n", 2)[1])
    assert "part of this repository and of no wheel" in opening
    assert "Everything in it is invented" in opening
    commands = example_host.readme_commands(example)
    assert commands == [
        ["cp", "-R", "KB_SDK/examples/orchard_desk", "../orchard-desk-example"],
        ["cd", "../orchard-desk-example"],
        ["kb", "init", "--database-url-env", "ORCHARD_KB_DATABASE_URL", "--llm", "none",
         "--embed", "none"],
        ["export", "PYTHONPATH=$PWD"],
        ["kb", "config", "check"],
        ["python", "host.py"],
    ], commands
    # Every one of them is a step the runner does, and it does no other.
    assert list(example_host.steps(example)) == [name for name, _ in example_host.STEPS]
    assert (ROOT / commands[0][2]).resolve() == example_host.EXAMPLE.resolve()
    (arguments,) = _init_commands(_section(quickstart, "3. `kb.toml`"))
    assert commands[2][2:] == arguments
    # The database is the quickstart's, by a link to the section that starts one, and the
    # variable is the one that section sets.
    assert "sdk-quickstart.md#a-database-the-engine-has-to-itself" in example
    assert f"export {example_host.DATABASE_VARIABLE}=" in _section(quickstart, "2. The database")
    assert "docker run" in _folded(example) and "```bash\ndocker" not in example
    # Invented hosts only: the example's README names no address at all.
    assert not re.findall(r"[A-Za-z0-9][A-Za-z0-9.-]*\.com\b", example)


def _numbered(text: str, heading: str) -> dict[int, str]:
    """The numbered list that follows the bold lead `heading`, item number to folded
    text, up to the first line that is neither an item nor its continuation."""
    start = text.index(heading)
    items: dict[int, str] = {}
    number = None
    for line in text[start:].splitlines()[1:]:
        found = re.match(r"(\d+)\. (.*)", line)
        if found:
            number = int(found.group(1))
            items[number] = found.group(2)
        elif number is not None and line.startswith("   "):
            items[number] += " " + line.strip()
        elif number is not None:
            break
    return items


def test_the_quickstart_says_which_keys_config_show_leaves_out(tmp_path, capsys):
    """Step 5 used to say that `kb config show` prints every resolved value. On the file
    step 3 has just written it prints `enrichment.llm_passes = false` and no
    `database.migrate` line at all: three kinds of key are printed only once they differ
    from what an install had before they existed. The step and the README now say which,
    and what the missing line means; this runs the command on the guide's own file."""
    from ego_os.cli import main
    from kb_core.config import load_config

    text = _read(QUICKSTART)
    (arguments,) = _init_commands(_section(text, "3. `kb.toml`"))
    _run_init(tmp_path / "host", arguments, capsys)
    config = tmp_path / "host" / "kb.toml"
    assert main(["config", "show", str(config)]) == 0
    shown = {line.split(" = ")[0]: line for line in capsys.readouterr().out.splitlines()[1:]}
    assert shown["enrichment.llm_passes"].startswith("enrichment.llm_passes = false  [file:")
    assert "database.migrate" not in shown
    assert not any(leaf.startswith("preferences.") for leaf in shown)
    assert load_config(config, env={}).config.database.migrate == "auto"

    step = _folded(_section(text, "5. Check the config"))
    assert "prints every resolved value" not in step
    for needed in ("a preference that something set",
                   "`enrichment.llm_passes` when it is `false`",
                   "`database.migrate` when it is `manual`",
                   "no `database.migrate` line, which means `auto`"):
        assert needed in step, needed
    readme = _folded(_read(README))
    assert "prints every resolved value" not in readme
    assert "a `kb.toml` with no `database.migrate` line is on `auto`" in readme


def test_the_reference_lists_match_the_command():
    """The README's synopsis of `kb config show` is the command's own, and both lists of
    what `kb serve` checks before starting go as far as the code does: the first check is
    the optional packages the selection needs, and the ninth and last is the config's
    `[preferences]`."""
    import ego_os.cli

    def synopsis(text: str) -> str:
        lines = [line.strip() for line in text.splitlines()
                 if line.strip().startswith("kb config show ")]
        assert len(lines) == 1, lines
        return " ".join(lines[0].split())

    readme = _read(README)
    assert synopsis(readme) == synopsis(ego_os.cli.__doc__)
    for flag in ("`--prompts`", "`--prompt NAME`"):
        assert flag in _folded(readme), flag

    for text, heading in ((readme, "**Before anything starts**"),
                          (_read(OPERATIONS), "**Checked before anything starts.**")):
        items = _numbered(text, heading)
        assert sorted(items) == list(range(1, 10)), (heading, sorted(items))
        assert "`graph` extra" in items[1] and "`server` extra" in items[1], (heading, items[1])
        assert "`[preferences]`" in items[9], (heading, items[9])
    # The command's own list, in its module's docstring, is the same nine.
    import ego_os.serve
    own = _numbered(ego_os.serve.__doc__, "**Before any child starts.**")
    assert sorted(own) == list(range(1, 10)), sorted(own)
    assert "`graph` extra" in own[1] and "`[preferences]`" in own[9]


def test_the_operator_guide_documents_kb_serve():
    section = _folded(_section(_read(OPERATIONS), "kb serve"))
    for needed in (*(f"`{service}`" for service in SERVICES), "--only", "--except"):
        assert needed in section, needed
    # What a reader coming from `kb-run` would otherwise expect it to start.
    assert re.search(r"dashboard API[^.]*inference server[^.]*not started", section), section


# ---- migrations -------------------------------------------------------------------------

RECIPE = ROOT / "docs" / "setup" / "recipes" / "shared-database.md"
PACKAGES = ("KB_Core", "KB_Connectors", "KB_Retrieval", "KB_MCP", "KB_SDK", "KB_Agent")
# The maintainers' publishing tools: not commands an operator of an install runs, and
# they open no database.
NOT_AN_OPERATORS = {"kb-check-publishable", "kb-publish", "kb-import-pr"}
# Two versions no engine ships, as every guide's example of the refusal names them.
EXAMPLE_VERSIONS = ["0098_example_one", "0099_example_two"]


def _refusal_line() -> str:
    from kb_core.db import MigrationsPending
    return str(MigrationsPending(EXAMPLE_VERSIONS, "kb"))


def test_the_operator_guide_has_the_migration_policy():
    """What a team that runs its own migration process has to be able to read: that
    migrations only go forward and how to go back, what names a version, the two values
    of the key, the command and its `--list`, its exit statuses, and what an engine older
    than its database does today, said as a description and not as a promise."""
    text = _read(OPERATIONS)
    assert "- [Migrations](#migrations)" in text
    section = _folded(_section(text, "Migrations"))
    for needed in ("**Forward only.**", "no down files", "restoring a backup",
                   "`kb-backup restore`", "the file's name without `.sql`",
                   "never renamed and never removed", "next free number",
                   '`migrate = "auto"`, the default', '`migrate = "manual"`',
                   "`kb migrate`", "kb migrate --list", "Exit status 1", "2 is a usage error",
                   "No message shows the database URL",
                   "**What an older engine does with a newer database.**",
                   "no part of it is a compatibility promise",
                   "An engine that is older than the database",
                   "stop the services, take a backup, install the new version",
                   "`KB_CONFIG`", "**Tenant databases are not governed by it.**",
                   "`Engine.open` never migrates"):
        assert needed in section, needed


def test_the_refusal_the_guides_quote_is_the_one_the_engine_prints():
    line = _refusal_line()
    assert f"[ingestd] {line}" in _section(_read(OPERATIONS), "Migrations")
    assert f"kb serve: {line}" in _section(_read(README), "Migrations")


def test_the_migration_table_names_every_command_a_reader_can_run():
    """Every console script the six packages install and every subcommand of `kb` has a
    row in the operator guide's table of what happens under `manual`, so a new command
    cannot ship without the guide saying what it does on a stale schema."""
    section = _section(_read(OPERATIONS), "Migrations")
    scripts = set()
    for package in PACKAGES:
        project = tomllib.loads((ROOT / package / "pyproject.toml").read_text(encoding="utf-8"))
        scripts |= set(project["project"].get("scripts", {}))
    assert {"kb", "kb-mcp", "kb-mcp-ingestd", "kb-healthcheck", "kb-backup"} <= scripts
    import argparse

    import ego_os.cli
    (declared,) = [action for action in ego_os.cli._parser()._actions
                   if isinstance(action, argparse._SubParsersAction)]
    subcommands = {f"kb {name}" for name in declared.choices}
    assert {"kb migrate", "kb serve", "kb sync", "kb mcp", "kb config"} <= subcommands
    table = "\n".join(line for line in section.splitlines() if line.startswith("|"))
    for command in sorted((scripts - {"kb"} - NOT_AN_OPERATORS) | subcommands):
        assert re.search(rf"`{re.escape(command)}[ `]", table), command


def test_the_migrate_key_the_guides_print_is_one_the_engine_loads(tmp_path):
    """The README's two-line table and the shared-database recipe's `[database]` table,
    lifted out of the Markdown as written."""
    readme = _marked_block(_section(_read(README), "Migrations"), "toml", "[database]")
    recipe = [body for body in re.findall(r"```toml\n(.*?)```", _read(RECIPE), flags=re.DOTALL)
              if 'migrate = "manual"' in body]
    assert len(recipe) == 1
    for number, block in enumerate((readme, recipe[0])):
        path = tmp_path / f"kb-{number}.toml"
        path.write_text(block, encoding="utf-8")
        loaded = load_config(path, env={"KB_DATABASE_URL": "postgresql://kb@db.example.com/app"})
        assert loaded.config.database.migrate == "manual"
        assert loaded.provenance["database.migrate"] == f"file:{path.resolve()}"
    assert "(../../operations.md#migrations)" in _read(RECIPE)


def test_the_readme_and_the_quickstart_point_at_the_policy():
    section = _folded(_section(_read(README), "Migrations"))
    for needed in ("`kb migrate --list`", "`kb migrate`", "They only go forward",
                   "restoring a backup", "(../docs/operations.md#migrations)",
                   "`engine.migrate()`"):
        assert needed in section, needed
    serve = _folded(_section(_read(QUICKSTART), "7. Serve"))
    assert '`[database] migrate = "manual"`' in serve and "`kb migrate`" in serve
    assert "(../operations.md#migrations)" in serve


def _changelog_sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) for each second-level section of the changelog, in file order. The
    text above the first heading, where the policy stands, belongs to no section."""
    parts = re.split(r"^## (.*)\n", text, flags=re.MULTILINE)
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts), 2)]


def _release_version(heading: str) -> tuple[int, int, int] | None:
    """The version a release heading names, or None for a heading that is not one."""
    if heading == UNDATED_RELEASE:
        return (0, 1, 0)
    found = _RELEASE_HEADING.fullmatch(heading)
    if found is None:
        return None
    try:
        datetime.date.fromisoformat(found.group(4))
    except ValueError:
        return None
    return (int(found.group(1)), int(found.group(2)), int(found.group(3)))


def _heading_problems(headings: list[str]) -> list[str]:
    """Every way `headings`, the changelog's second-level headings in file order, depart
    from the policy: "Unreleased" first, then one heading per release in the form
    `vX.Y.Z — YYYY-MM-DD`, each release older than the one above it."""
    problems = []
    if headings[:1] != ["Unreleased"]:
        problems.append(f"the first heading is not '## Unreleased': {headings[:1]}")
    above = None
    for heading in headings[1:]:
        version = _release_version(heading)
        if version is None:
            problems.append(f"'## {heading}' is not a release heading of the form "
                            "'## vX.Y.Z — YYYY-MM-DD' with a real date")
            continue
        if above is not None and version >= above:
            problems.append(f"'## {heading}' is not older than the release above it")
        above = version
    return problems


def test_the_changelog_headings_are_unreleased_then_dated_releases_newest_first():
    """A second-level heading of the changelog is "Unreleased" or a release, so the policy
    is prose above them and release notes can be cut from the file by heading."""
    headings = [heading for heading, _ in _changelog_sections(_read(CHANGELOG))]
    problems = _heading_problems(headings)
    assert problems == [], "; ".join(problems)
    assert UNDATED_RELEASE in headings


def test_the_heading_rule_refuses_what_the_policy_does_not_allow():
    """The rule itself, on headings that are not in the file: it accepts a dated release
    above the undated first one, and names each heading it refuses."""
    assert _heading_problems(["Unreleased", "v0.2.0 — 2027-01-15", UNDATED_RELEASE]) == []
    assert _heading_problems(["Unreleased", "v0.10.0 — 2027-03-01", "v0.9.1 — 2027-02-01",
                              UNDATED_RELEASE]) == []

    def refused(headings: list[str], named: str) -> None:
        problems = _heading_problems(headings)
        assert len(problems) == 1 and named in problems[0], problems

    refused(["Unreleased", "v0.2.0", UNDATED_RELEASE], "'## v0.2.0'")
    refused(["Unreleased", "v0.2.0 — first tagged release", UNDATED_RELEASE], "'## v0.2.0 —")
    refused(["Unreleased", "v0.2.0 — 2027-02-30", UNDATED_RELEASE], "2027-02-30")
    refused(["Unreleased", "v0.2.0 - 2027-01-15", UNDATED_RELEASE], "'## v0.2.0 - ")
    refused(["Unreleased", "Versioning policy", UNDATED_RELEASE], "'## Versioning policy'")
    refused(["Unreleased", UNDATED_RELEASE, "v0.2.0 — 2027-01-15"], "not older")
    refused(["Unreleased", "v0.2.0 — 2027-01-15", "v0.2.0 — 2027-01-20", UNDATED_RELEASE],
            "not older")
    refused(["v0.2.0 — 2027-01-15", UNDATED_RELEASE], "'## Unreleased'")


def test_the_changelog_opens_with_the_versioning_policy():
    """The policy stands between the title and "Unreleased", as prose with no heading of
    its own, and says what it rules on: the 0.x numbering, what a breaking change is, the
    five packages at one version, the Python and dependency ranges, and the upgrade notes
    a breaking release carries. What it points at is where it says."""
    text = _read(CHANGELOG)
    assert text.startswith("# Changelog\n")
    above = text.split("\n## Unreleased\n", 1)[0]
    assert [line for line in above.splitlines()[1:] if line.startswith("#")] == []
    policy = _folded(above)
    for needed in ("0.x", "breaking", *(f"`{name}`" for name in RELEASE_TRAIN), "Python",
                   "upper bound", "Upgrading from", "`## vX.Y.Z — YYYY-MM-DD`"):
        assert needed in policy, needed

    # The list of what is public is the README's section, linked from the policy.
    assert "(KB_SDK/README.md#public-api-and-stability)" in policy
    assert "\n## Public API and stability\n" in _read(README)
    # The baseline a release replaces is named as the contract test holds it.
    contract = ROOT / "KB_SDK" / "tests" / "test_public_surface.py"
    assert "`KB_SDK/tests/test_public_surface.py`" in policy
    source = contract.read_text(encoding="utf-8")
    for literal in ("BASELINE_SURFACE", "BASELINE_COMMAND", "BASELINE_MCP_TOOLS",
                    "BASELINE_LOG_VARIABLES"):
        assert f"`{literal}`" in policy, literal
        assert re.search(rf"^{literal}\b.*= [\[{{]$", source, flags=re.MULTILINE), literal

    # The README sends a reader to the policy from the two places that raise the question.
    readme = _read(README)
    pointer = "versioning policy at the top of [`CHANGELOG.md`](../CHANGELOG.md)"
    for heading in ("Installing", "Public API and stability"):
        assert pointer in _folded(_section(readme, heading)), heading


def test_the_changes_since_the_first_release_open_with_their_upgrade_notes():
    """The section above the v0.1.0 entry holds changes that break a v0.1.0 install, so
    its first subsection is the upgrade notes: "Unreleased" today, and the next release's
    section once that text moves under its heading. Wherever a section carries upgrade
    notes they come first and name an older release."""
    sections = _changelog_sections(_read(CHANGELOG))
    headings = [heading for heading, _ in sections]
    subsections = {heading: re.findall(r"^### (.*)$", body, flags=re.MULTILINE)
                   for heading, body in sections}

    since_first = headings[headings.index(UNDATED_RELEASE) - 1]
    assert subsections[since_first][:1] == ["Upgrading from v0.1.0"], since_first

    for position, heading in enumerate(headings):
        notes = [sub for sub in subsections[heading] if sub.startswith("Upgrading from")]
        if not notes:
            continue
        assert subsections[heading][0] == notes[0] and len(notes) == 1, (heading, notes)
        found = re.fullmatch(r"Upgrading from v(\d+)\.(\d+)\.(\d+)", notes[0])
        assert found is not None, (heading, notes[0])
        older = [_release_version(below) for below in headings[position + 1:]]
        assert tuple(int(part) for part in found.groups()) in older, (heading, notes[0])
