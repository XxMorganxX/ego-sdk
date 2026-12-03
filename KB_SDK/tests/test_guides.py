"""The guides a host follows are held to the code, so the two cannot drift apart.

The quickstart gives a host two files to write: a `kb.toml` and a connector module. The
first test lifts both out of the Markdown as written, puts them where the guide says they
go, and runs what `kb config check` runs on them. If the engine comes to refuse the
config the guide prints, or the connector it prints no longer fits the contract, this
fails. The others hold the quickstart and the operator guide to what a reader needs from
them: the steps in the order they are taken, which role the engine connects as in a
database that holds the host's tables, the first `kb serve` being the one that needs no
model, the push envelope, what each exit status of an attached relay means, the three
levels, where a connector has to be importable, which processes resolve the whole
config, what `kb serve` starts and does not start, and what it checks before it starts.
The README of the `kb` command is held to the command: its synopsis of `kb config show`
is the module's own, and its test command names no login a reader does not have.

No database is used and no process is started. A tree that carries no documentation (a
package installed on its own) skips every test here.
"""
import importlib
import re
import sys
from pathlib import Path

import pytest

from kb_core.config import load_config
from kb_core.config.cli import check_loaded

ROOT = Path(__file__).resolve().parents[2]
QUICKSTART = ROOT / "docs" / "setup" / "sdk-quickstart.md"
OPERATIONS = ROOT / "docs" / "operations.md"
README = ROOT / "KB_SDK" / "README.md"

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
    for needed in ("add_memory", "llm_passes = false", "enabled = false"):
        assert needed in levels, needed


def test_the_quickstart_walks_the_whole_path():
    text = _read(QUICKSTART)

    # Install, check, serve, attach: each step is first named where the reader takes it.
    steps = ["git+", "#subdirectory=KB_SDK", "kb config check", "kb serve", "kb mcp --attach"]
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
    section = _section(_read(QUICKSTART), "6. Serve")
    commands = re.findall(r"```bash\n(.*?)```", section, flags=re.DOTALL)
    assert commands[0].strip() == "kb serve --only ingest,mcp"
    plain = re.search(r"`kb serve` with no option", section)
    assert plain is not None and plain.start() > section.index(commands[0])


def test_the_quickstart_gives_every_reason_for_exit_status_two():
    """`kb mcp --attach` exits 2 for a config it cannot read as well as for a mistake on
    the command line: without `--url` the config is where the address comes from."""
    section = _section(_read(QUICKSTART), "8. Attach an agent")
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


def test_the_reference_lists_match_the_command():
    """The README's synopsis of `kb config show` is the command's own, and both lists of
    what `kb serve` checks before starting go as far as the code does: the eighth check is
    the config's `[preferences]`."""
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
        assert sorted(items) == list(range(1, 9)), (heading, sorted(items))
        assert "`[preferences]`" in items[8], (heading, items[8])


def test_the_operator_guide_documents_kb_serve():
    section = _folded(_section(_read(OPERATIONS), "kb serve"))
    for needed in (*(f"`{service}`" for service in SERVICES), "--only", "--except"):
        assert needed in section, needed
    # What a reader coming from `kb-run` would otherwise expect it to start.
    assert re.search(r"dashboard API[^.]*inference server[^.]*not started", section), section
