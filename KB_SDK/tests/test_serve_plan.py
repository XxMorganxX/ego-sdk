"""What `kb serve` decides before it starts anything: which services run, what each child
is given, which starts are refused, and what is only a warning.

Nothing here starts a service. The pieces of `ego_os.serve` are called one at a time with
a config written by the test and an environment the test builds, never the process's own:
the checks read whatever environment they are handed, and a variable left in a developer's
shell must not decide a test.

Every `[mcp]` and receiver port a config names comes from `free_port()`. The port check
connects to whatever the config names, and the defaults may belong to an install running
on the same machine.
"""
import importlib.util
import socket
import subprocess
import sys
from pathlib import Path

import psycopg
import pytest

import ego_os.cli
from ego_os import serve
from ego_os.serve import (
    MCP_HOSTS,
    MODEL_SERVICES,
    MODULES,
    OPTIONAL_SERVICES,
    SERVICES,
    ServeRefusal,
    child_command,
    child_env,
    claude_cli_warnings,
    drop_model_services,
    inference_warnings,
    main,
    migrate_database,
    remote_embedder_check,
    safe_reason,
    select_services,
    start_up_checks,
    with_http,
)
from kb_core.config import LoadedConfig, load_config
from kb_core.inference_routing import COMPLETION, TASKS, render_routing
from tests.fake_completions import fake_endpoint
from tests.fake_embeddings import fake_embeddings, remote_routing
from tests.hosts import SECRET, applied_versions, every_version, migrate_as_an_older_engine
from tests.processes import free_port
from tests.stub_claude import (
    FAKE_API_KEY,
    FAKE_TOKEN,
    STUB_EMAIL,
    in_days,
    write_stub_claude,
)

# A database URL nothing answers on. It is handed over and never connected to, except by
# the one test that shows what a database that does not answer is reported as.
DSN = "postgresql://kb:kb@127.0.0.1:1/kb_sdk_test_absent"

# An invented embedding key: present, and plainly not a credential.
KEY = "not-a-real-key"

_CONFIG = '[database]\nurl = { env = "HOST_DATABASE_URL" }\nschema = "kb"\n'


# The hosts of this file run the LLM passes and embed unless a test says otherwise, and a
# `kb.toml` has to say so: left out, each switch is off.
_LLM_PASSES_ON = "\n[enrichment]\nllm_passes = true\n"
_EMBEDDING_ON = "\n[embedding]\nenabled = true\n"


def _write(tmp_path: Path, body: str = "") -> Path:
    """A host's `kb.toml`: the database URL read from the host's own variable, the engine
    in a schema of its own, then `body`. A body that sets no `[mcp]` table gets one on a
    free port, one with no `[enrichment]` table gets the LLM passes switched on, and one
    with no `[embedding]` table gets embedding switched on."""
    text = _CONFIG + body
    if "[enrichment]" not in body:
        text += _LLM_PASSES_ON
    if "[embedding]" not in body:
        text += _EMBEDDING_ON
    if "[mcp]" not in body:
        text += f"\n[mcp]\nport = {free_port()}\n"
    path = tmp_path / "kb.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _loaded(tmp_path: Path, body: str = "", **env: str) -> LoadedConfig:
    """That file, resolved against `env` and nothing else."""
    return load_config(_write(tmp_path, body), env=env)


def _receiver(port: int) -> str:
    return f"\n[ingest]\nreceiver = {{ enabled = true, port = {port} }}\n"


# ---- which services ---------------------------------------------------------------------

def test_services_are_selected_in_a_fixed_order():
    assert select_services(None, None) == list(SERVICES)
    # The order typed is not the order started.
    assert select_services("mcp, ingest", None) == ["ingest", "mcp"]
    assert select_services(None, "reanalyze,resolve,consolidate") == ["ingest", "mcp"]
    assert select_services("ingest,mcp,resolve", " resolve ") == ["ingest", "mcp"]

    with pytest.raises(ValueError) as unknown:
        select_services("backend", None)
    assert "backend" in str(unknown.value)
    assert all(name in str(unknown.value) for name in SERVICES)

    with pytest.raises(ValueError) as unknown:
        select_services(None, "frontend")
    assert "frontend" in str(unknown.value)

    with pytest.raises(ValueError) as nothing:
        select_services("mcp", "mcp")
    assert all(name in str(nothing.value) for name in SERVICES)


def test_children_are_modules_of_this_interpreter():
    assert set(MODULES) == {*SERVICES, *OPTIONAL_SERVICES}
    for service in (*SERVICES, *OPTIONAL_SERVICES):
        assert child_command(service) == [sys.executable, "-P", "-m", MODULES[service]]
        assert importlib.util.find_spec(MODULES[service]) is not None


def test_a_child_does_not_import_from_the_working_directory(tmp_path):
    """A host starts `kb serve` in its application's directory, and a file there may be
    named like a module a service imports. Run as a plain `python -m`, a child would
    import that file in place of the installed module, exit, and be restarted for ever,
    after every start-up check had passed in a process that never saw the file."""
    host = tmp_path / "host"
    host.mkdir()
    (host / "uvicorn.py").write_text(
        "raise SystemExit('the working directory stood in for an installed module')\n",
        encoding="utf-8")
    # A stand-in for a service: a module on the path that imports what a service imports.
    # It is run with `-m`, as a child is, from a directory the host put on PYTHONPATH.
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "stand_in_service.py").write_text(
        "import uvicorn\nprint(uvicorn.__file__)\n", encoding="utf-8")
    argv = child_command("mcp")
    flags = argv[1:argv.index("-m")]
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(installed)}

    def imported(*interpreter_flags: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, *interpreter_flags, "-m", "stand_in_service"],
            cwd=host, env=env, capture_output=True, text=True, timeout=60)

    as_started = imported(*flags)
    assert as_started.returncode == 0, as_started.stderr
    assert str(tmp_path) not in as_started.stdout and "uvicorn" in as_started.stdout

    # Without the flag the file in the working directory is the one imported: the
    # assertions above are about something.
    assert "stood in for an installed module" in imported().stderr


def test_an_unknown_service_is_a_usage_error_of_the_command(capsys):
    with pytest.raises(SystemExit) as stop:
        ego_os.cli.main(["serve", "--only", "backend"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "kb serve: error:" in err and "backend" in err

    with pytest.raises(SystemExit) as stop:
        ego_os.cli.main(["serve", "--except", ",".join(SERVICES)])
    assert stop.value.code == 2
    assert "kb serve: error:" in capsys.readouterr().err


# ---- what each child is given -----------------------------------------------------------

def test_every_child_gets_the_resolved_database_url(tmp_path):
    """The MCP server takes the owner's database from `KB_DATABASE_URL` and, without it,
    from an address it builds on the local machine. A config that reads the URL from a
    variable of the host's own would send that one child somewhere else."""
    loaded = _loaded(tmp_path, HOST_DATABASE_URL=DSN)
    env = {"PATH": "/usr/bin", "HOST_DATABASE_URL": DSN, "KB_SUPERVISOR": "launchd",
           "KB_CONFIG": "elsewhere.toml"}
    before = dict(env)

    for service in SERVICES:
        child = child_env(service, loaded, env, DSN)
        assert child["KB_DATABASE_URL"] == DSN
        assert child["KB_CONFIG"] == str(loaded.path)
        assert child["KB_SUPERVISOR"] == "none"
        assert child["PYTHONUNBUFFERED"] == "1"
        # What the supervisor's own environment held is passed on.
        assert child["PATH"] == "/usr/bin" and child["HOST_DATABASE_URL"] == DSN
        if service != "mcp":
            assert "KB_MCP_TRANSPORT" not in child

    assert env == before


def test_the_mcp_child_is_local_and_unauthenticated(tmp_path):
    """Settings of the public listener left in the supervisor's environment must not reach
    the listener `kb serve` starts: one would put an auth wall on it, the other would
    stop it at start-up."""
    loaded = _loaded(tmp_path, '\n[mcp]\nhost = "localhost"\nport = 3111\n',
                     HOST_DATABASE_URL=DSN)
    env = {"HOST_DATABASE_URL": DSN, "KB_MCP_AUTH": "cf-access",
           "KB_MCP_PUBLIC_HOSTNAME": "kb.example.com", "KB_MCP_TRANSPORT": "stdio"}

    child = child_env("mcp", loaded, env, DSN)

    assert child["KB_MCP_TRANSPORT"] == "http"
    assert child["KB_MCP_HOST"] == "localhost"
    assert child["KB_MCP_PORT"] == "3111"
    assert "KB_MCP_AUTH" not in child and "KB_MCP_PUBLIC_HOSTNAME" not in child
    # A daemon is not a listener: it is given none of this, and nothing is taken from it.
    daemon = child_env("ingest", loaded, env, DSN)
    assert daemon["KB_MCP_TRANSPORT"] == "stdio" and "KB_MCP_HOST" not in daemon
    assert env["KB_MCP_AUTH"] == "cf-access"


def test_a_boot_from_the_environment_names_no_config():
    loaded = load_config(env={"KB_DATABASE_URL": DSN})
    assert loaded.path is None

    child = child_env("ingest", loaded, {"KB_CONFIG": "", "KB_DATABASE_URL": DSN}, DSN)

    assert "KB_CONFIG" not in child
    assert child["KB_DATABASE_URL"] == DSN


# ---- the starts that are refused --------------------------------------------------------

def test_a_service_whose_extra_is_not_installed_is_refused_and_never_left_out(
        tmp_path, monkeypatch):
    """The first check of all: the optional packages the selection needs. A service is
    never dropped because its packages are missing. The start is refused with the line
    every missing extra gives, before the config is judged or a variable read, and the
    line says how to run without the service."""
    from kb_core import extras

    port = free_port()
    env = {"HOST_DATABASE_URL": DSN, "KB_INGEST_SECRET": SECRET}
    plain = _loaded(tmp_path, **env)
    assert start_up_checks(plain, list(SERVICES), env) == DSN      # everything installed

    def refusal(loaded: LoadedConfig, services: list[str]) -> str:
        with pytest.raises(ServeRefusal) as refused:
            # No variable is set: a later check would refuse for the database URL.
            start_up_checks(loaded, services, {})
        line = str(refused.value)
        assert "\n" not in line and "pip install" not in line
        return line

    # The clustering packages: only `consolidate` needs them.
    monkeypatch.setitem(sys.modules, "leidenalg", None)
    line = refusal(plain, list(SERVICES))
    assert line.startswith(extras.message("graph", "the consolidate service of kb serve"))
    assert line.endswith(" To run without: kb serve --except consolidate.")
    assert "as well" not in line
    assert start_up_checks(plain, ["ingest", "reanalyze", "resolve", "mcp"], env) == DSN

    # The MCP server too: the first service short is named, and the line says the
    # selection needs the other extra as well.
    monkeypatch.setitem(sys.modules, "mcp", None)
    line = refusal(plain, list(SERVICES))
    assert line.startswith(extras.message("graph", "the consolidate service of kb serve"))
    assert "needs [server] as well: 'ego-os[graph,server]' holds both." in line
    assert line.endswith(" To run without: kb serve --except consolidate,mcp.")
    line = refusal(plain, ["ingest", "mcp"])
    assert line.startswith(extras.message("server", "the mcp service of kb serve"))
    assert line.endswith(" To run without: kb serve --except mcp.")
    monkeypatch.delitem(sys.modules, "leidenalg")
    monkeypatch.delitem(sys.modules, "mcp")

    # The receiver, only when the config switches it on and `ingest` runs.
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert start_up_checks(plain, ["ingest"], env) == DSN
    receiving = _loaded(tmp_path, _receiver(port), **env)
    line = refusal(receiving, ["ingest"])
    assert line.startswith(extras.message(
        "server", "the push receiver of kb serve ([ingest.receiver] enabled = true)"))
    assert line.endswith(" To run without: [ingest.receiver] enabled = false in the config.")
    assert start_up_checks(receiving, ["resolve"], env) == DSN

    # With no kb.toml the receiver is on unless a variable switches it off. Nobody wrote
    # a config setting there, so the line names the variable: as the default when it is
    # unset, and as what switched the receiver on when it is set, which holds for a
    # kb.toml too, because a variable that is set outranks the file.
    line = refusal(load_config(env={"KB_DATABASE_URL": DSN}), ["ingest"])
    assert line.startswith(extras.message(
        "server", "the push receiver of kb serve (on by default without a kb.toml)"))
    assert line.endswith(" To run without: KB_INGEST_RECEIVER=0.")
    assert "[ingest.receiver]" not in line
    for by_variable in (load_config(env={"KB_DATABASE_URL": DSN, "KB_INGEST_RECEIVER": "on"}),
                        _loaded(tmp_path, _receiver(port), KB_INGEST_RECEIVER="1", **env)):
        line = refusal(by_variable, ["ingest"])
        assert line.startswith(extras.message(
            "server", "the push receiver of kb serve (switched on by KB_INGEST_RECEIVER)"))
        assert line.endswith(" To run without: KB_INGEST_RECEIVER=0.")
    # Switched off that way, the check passes without the packages.
    switched_off = load_config(env={"KB_DATABASE_URL": DSN, "KB_INGEST_RECEIVER": "0"})
    assert serve._check_extras(["ingest"], switched_off) is None


def test_kb_mcp_says_which_extra_it_needs_before_it_reads_anything(monkeypatch, capsys,
                                                                   tmp_path):
    """`kb mcp` and `kb mcp --attach` in an install without the MCP packages: status 1 and
    the one line, with no config read (the working directory holds none, and no file is
    named) and no traceback from an import."""
    from kb_core import extras

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "mcp", None)
    for argv, command in ((["mcp"], "kb mcp"), (["mcp", "--attach"], "kb mcp --attach")):
        assert ego_os.cli.main(argv) == 1
        said = capsys.readouterr()
        assert said.out == ""
        # The line opens with the command's name once, not twice.
        assert said.err == extras.message("server", command) + "\n"
        assert said.err.startswith(f"{command} needs ") and said.err.count(command) == 1
    # The relay needs the mcp library and not the server package; the server needs both.
    monkeypatch.delitem(sys.modules, "mcp")
    monkeypatch.setitem(sys.modules, "kb_mcp", None)
    assert ego_os.cli.main(["mcp"]) == 1
    assert capsys.readouterr().err == extras.message("server", "kb mcp") + "\n"


def test_a_start_that_would_loop_is_refused_first(tmp_path):
    """Each of these would otherwise be a child that exits at start-up and is started
    again for ever. Every case sets all that an earlier check needs, so it is refused by
    the check it is about."""
    everything = list(SERVICES)

    # The variable the config reads the database URL from is not set.
    loaded = _loaded(tmp_path)
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, everything, {})
    assert "HOST_DATABASE_URL" in str(refused.value)

    # The receiver is on and its key is one anybody could guess.
    port = free_port()
    env = {"HOST_DATABASE_URL": DSN, "KB_INGEST_SECRET": "abcd-1234"}
    loaded = _loaded(tmp_path, _receiver(port), **env)
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, ["ingest", "mcp"], env)
    assert "KB_INGEST_SECRET" in str(refused.value)
    assert "abcd-1234" not in str(refused.value)
    # The receiver belongs to the ingest daemon: without it nothing asks for the key.
    assert start_up_checks(loaded, ["mcp"], env) == DSN
    env = {"HOST_DATABASE_URL": DSN, "KB_INGEST_SECRET": SECRET}
    assert start_up_checks(_loaded(tmp_path, _receiver(port), **env), everything, env) == DSN

    # A source whose connector does not import.
    env = {"HOST_DATABASE_URL": DSN}
    loaded = _loaded(
        tmp_path, '\n[[source]]\nname = "tickets"\nconnector = "absent_module:Nope"\n', **env)
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, everything, env)
    assert "source.tickets" in str(refused.value)

    # A routing file that is not there.
    loaded = _loaded(tmp_path, '\n[files]\ninference = "absent.toml"\n', **env)
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, everything, env)
    assert "inference" in str(refused.value)

    # A remote embedder whose key variable is not set.
    routing = remote_routing(tmp_path, "http://127.0.0.1:1/v1")
    loaded = _loaded(tmp_path, f'\n[files]\ninference = "{routing}"\n', **env)
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, everything, env)
    assert "KB_EMBED_API_KEY" in str(refused.value)
    with pytest.raises(ServeRefusal):
        start_up_checks(loaded, everything, {**env, "KB_EMBED_API_KEY": "  "})
    assert start_up_checks(loaded, everything, {**env, "KB_EMBED_API_KEY": KEY}) == DSN


def test_an_enrichment_file_of_the_hosts_own_needs_no_prompt_beside_it(tmp_path):
    """The meaning judge and the two labellers read their prompts from code, whatever the
    enrichment file holds. A host that names a file of its own, with no passes and no
    prompt directory, is still started: those prompts are the ones the engine ships."""
    env = {"HOST_DATABASE_URL": DSN}
    (tmp_path / "enrichment.toml").write_text("# no passes\n", encoding="utf-8")
    loaded = _loaded(tmp_path, '\n[files]\nenrichment = "enrichment.toml"\n', **env)
    assert not (tmp_path / "prompts").exists()

    # With the meaning gate at its default, which is on.
    assert start_up_checks(loaded, list(SERVICES), env) == DSN


def test_a_policy_or_prompt_no_daemon_would_start_with_is_refused(tmp_path, capsys,
                                                                 entry_point_logging):
    """Each daemon resolves its policy, its passes and the prompts it reads from code
    before it does any work, and exits when one does not load. Refused here, each by the
    services that would have looped and by no other."""
    from kb_core.concept_judge import SYSTEM_FILE as concept_prompt
    from kb_core.lobes import LOBE_SYSTEM_FILE as area_prompt
    from kb_core.meaning_judge import SYSTEM_FILE as meaning_prompt

    env = {"HOST_DATABASE_URL": DSN}

    # A policy file that is named and is not there: every child loads the policy.
    loaded = _loaded(tmp_path, '\n[files]\npolicy = "absent-policy.toml"\n', **env)
    for services in (["mcp"], ["resolve"], list(SERVICES)):
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, services, env)
        assert "absent-policy.toml" in str(refused.value)
        # Named by the setting that holds the path, not by the variable the engine's
        # view of the environment carries it in, which nobody set.
        assert f"(set by [files] policy in {loaded.path})" in str(refused.value)
        assert "KB_POLICY_CONFIG" not in str(refused.value)

    # A policy whose overlay replaces a prompt with one that includes a file nobody has.
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (tmp_path / "policy.toml").write_text(
        f'[prompts]\noverlay_dir = "{overlay}"\n', encoding="utf-8")
    loaded = _loaded(tmp_path, '\n[files]\npolicy = "policy.toml"\n', **env)
    broken = "{{include:absent.examples.md}}"
    others = ["reanalyze", "resolve", "mcp"]

    (overlay / meaning_prompt).write_text(broken, encoding="utf-8")
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, ["ingest"], env)
    assert "absent.examples.md" in str(refused.value)
    # The daemon reads that prompt only for the gate, and only the ingest daemon does.
    assert start_up_checks(loaded, ["ingest"], {**env, "KB_INSTANCE_MEANING_GATE": "off"}) == DSN
    assert start_up_checks(loaded, [*others, "consolidate"], env) == DSN
    (overlay / meaning_prompt).unlink()

    (overlay / concept_prompt).write_text(broken, encoding="utf-8")
    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, ["consolidate"], env)
    assert "absent.examples.md" in str(refused.value)
    assert start_up_checks(loaded, ["ingest", *others], env) == DSN
    (overlay / concept_prompt).unlink()

    (overlay / area_prompt).write_text(broken, encoding="utf-8")
    with pytest.raises(ServeRefusal):
        start_up_checks(loaded, ["consolidate"], env)
    assert start_up_checks(loaded, ["consolidate"], {**env, "KB_CONSOLIDATE_LOBES": "off"}) == DSN
    (overlay / area_prompt).unlink()
    assert start_up_checks(loaded, list(SERVICES), env) == DSN

    # An enrichment file whose pass names a schema that is in neither place: the two
    # daemons that load the passes would stop, the others never open the file.
    (tmp_path / "enrichment.toml").write_text(
        '[[pass]]\nname = "entity_gate"\nsystem = "s"\nuser = "u"\n'
        'schema_file = "schemas/absent.json"\n', encoding="utf-8")
    loaded = _loaded(tmp_path, '\n[files]\nenrichment = "enrichment.toml"\n', **env)
    for service in ("ingest", "reanalyze"):
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, [service], env)
        assert "enrichment passes" in str(refused.value)
        assert "absent.json" in str(refused.value)
    assert start_up_checks(loaded, ["resolve", "consolidate", "mcp"], env) == DSN

    # The policy loader's own notice about built-in defaults is each child's to print.
    assert "policy:" not in capsys.readouterr().err


def test_an_incomplete_set_of_recrawl_passes_is_refused_for_reanalysis(tmp_path):
    """The reanalysis daemon runs with no recrawl pass (it has nothing to do and finishes)
    or with every pass a re-crawl reason needs; with some of them it stops at start, and
    would be started again for ever. Refused here for that daemon alone."""
    from kb_core.defaults import checkout_dir, packaged_dir

    shipped = (packaged_dir() or checkout_dir()) / "enrichment.toml"
    blocks = shipped.read_text(encoding="utf-8").split("\n[[pass]]\n")
    kept = [block for block in blocks
            if not ('name        = "doc_kind"' in block and 'phase       = "recrawl"' in block)]
    assert len(kept) == len(blocks) - 1
    assert any('phase       = "recrawl"' in block for block in kept)
    (tmp_path / "enrichment.toml").write_text("\n[[pass]]\n".join(kept), encoding="utf-8")
    env = {"HOST_DATABASE_URL": DSN}
    loaded = _loaded(tmp_path, '\n[files]\nenrichment = "enrichment.toml"\n', **env)

    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, ["reanalyze"], env)
    assert "enrichment passes" in str(refused.value) and "doc_kind" in str(refused.value)
    assert start_up_checks(loaded, ["ingest"], env) == DSN
    assert start_up_checks(loaded, ["ingest", "resolve", "consolidate", "mcp"], env) == DSN


@pytest.mark.parametrize("case", ["routing-not-toml", "policy-a-directory", "pass-not-a-table",
                                  "passes-a-table"])
def test_a_file_that_does_not_load_is_one_line_not_a_traceback(tmp_path, monkeypatch, capsys,
                                                                case):
    """A file the children read that fails in a way its loader does not put in its own
    words (not TOML, a directory, a `pass` that is not a list of tables) is refused like
    any other: one line naming what failed, exit status 1, and no traceback."""
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    env = {"HOST_DATABASE_URL": DSN}
    if case == "routing-not-toml":
        (tmp_path / "routing.toml").write_text("this is = = not toml\n", encoding="utf-8")
        body, expected = '\n[files]\ninference = "routing.toml"\n', "inference routing file"
    elif case == "policy-a-directory":
        (tmp_path / "policy-dir").mkdir()
        body, expected = '\n[files]\npolicy = "policy-dir"\n', "policy file"
    else:
        text = 'pass = "x"\n' if case == "pass-not-a-table" else '[pass]\nname = "x"\n'
        (tmp_path / "enrichment.toml").write_text(text, encoding="utf-8")
        body, expected = '\n[files]\nenrichment = "enrichment.toml"\n', "enrichment passes"
    loaded = _loaded(tmp_path, body, **env)

    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, list(SERVICES), env)
    assert expected in str(refused.value)
    assert "\n" not in str(refused.value)

    assert main(str(tmp_path / "kb.toml"), env=env) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("kb serve: ") and expected in captured.err
    assert captured.err.count("\n") == 1 and "Traceback" not in captured.err
    assert captured.out == ""


# ---- preferences ------------------------------------------------------------------------

# Two preferences, as a host writes them. The engine's own test fixtures are not imported:
# they belong to another package's tests.
_PREFERENCES = '[preferences]\ndomain = "Orchard notes."\n[preferences.concepts]\nname_max_words = 4\n'

_POLICY_FILE = '\n[files]\npolicy = "policy.toml"\n'


def _refused_preferences(tmp_path: Path) -> list[tuple[str, str, Path]]:
    """Two configs whose preferences no child could start with, written one after the
    other into `tmp_path`: (the body of the config, the leaf, the other file named)."""
    overlay = tmp_path / "overlay"
    overlay.mkdir(exist_ok=True)
    # A whole-file replacement of the concept prompt with no marker in it: the emphasis
    # has nowhere to render.
    concept = overlay / "concept_judge.system.md"
    return [
        (f'[prompts]\noverlay_dir = "{overlay}"\n',
         _POLICY_FILE + '\n[preferences.concepts]\nemphasize = "the customer problem"\n',
         "preferences.concepts.emphasize", concept),
        ('[taxonomy]\ncategories = [{ name = "vendor", kind = "organization", '
         'description = "a supplier" }]\n',
         _POLICY_FILE + '\n[[preferences.entities.categories]]\nname = "incident"\n'
         'kind = "event"\ndescription = "a dated outage or service problem"\n',
         "preferences.entities.categories", tmp_path / "policy.toml"),
    ]


def test_serve_refuses_preferences_no_child_could_start_with(tmp_path, monkeypatch):
    """Every child builds a `KnowledgeBase`, and a `KnowledgeBase` built with a preference
    that has nowhere to render refuses to start. So whatever services are selected, the
    start is refused here, once, by the leaf and the file that lacks its place."""
    monkeypatch.chdir(tmp_path)
    env = {"HOST_DATABASE_URL": DSN}
    (tmp_path / "overlay").mkdir()
    (tmp_path / "overlay" / "concept_judge.system.md").write_text(
        "Name the concept and describe it.\n", encoding="utf-8")

    for policy, body, leaf, other in _refused_preferences(tmp_path):
        (tmp_path / "policy.toml").write_text(policy, encoding="utf-8")
        loaded = _loaded(tmp_path, body, **env)
        for services in (["mcp"], ["resolve"], list(SERVICES)):
            with pytest.raises(ServeRefusal) as refused:
                start_up_checks(loaded, services, env)
            assert str(refused.value).startswith(leaf)
            assert str(other.resolve()) in str(refused.value)


def test_serve_exits_one_before_any_child_for_a_refused_preference(
        tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    def reached(*args, **kwargs):
        pytest.fail("a refused start reached the database or the supervisor")

    monkeypatch.setattr(serve, "migrate_database", reached)
    monkeypatch.setattr(serve, "Supervisor", reached)
    env = {"HOST_DATABASE_URL": DSN}
    (tmp_path / "overlay").mkdir()
    (tmp_path / "overlay" / "concept_judge.system.md").write_text(
        "Name the concept and describe it.\n", encoding="utf-8")

    for policy, body, _leaf, _other in _refused_preferences(tmp_path):
        (tmp_path / "policy.toml").write_text(policy, encoding="utf-8")
        assert main(str(_write(tmp_path, body)), env=env) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith("kb serve: preferences.")
        assert captured.err.count("\n") == 1 and captured.out == ""

    # A value outside its bound is the loader's refusal, by the same one line.
    path = _write(tmp_path, "\n[preferences.descriptions]\nmax_chars = 12\n")
    assert main(str(path), env=env) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("kb serve: preferences.descriptions.max_chars")
    assert captured.err.count("\n") == 1 and captured.out == ""


def test_serve_prints_how_many_preferences_are_set(tmp_path, monkeypatch, capsys):
    class Started:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self) -> int:
            return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(serve, "migrate_database", lambda *args, **kwargs: [])
    monkeypatch.setattr(serve, "inference_warnings", lambda *args, **kwargs: [])
    monkeypatch.setattr(serve, "Supervisor", Started)
    env = {"HOST_DATABASE_URL": DSN}

    path = _write(tmp_path, "\n" + _PREFERENCES)
    assert main(str(path), env=env) == 0
    out = capsys.readouterr().out.splitlines()
    at = out.index(f"[kb-serve] config: {path.resolve()}")
    assert out[at + 1] == (f"[kb-serve] 2 preferences set in {path.resolve()}: "
                           "domain, concepts.name_max_words")

    path = _write(tmp_path)
    assert main(str(path), env=env) == 0
    assert not [line for line in capsys.readouterr().out.splitlines()
                if "preferences" in line]


def test_serve_with_default_preferences_checks_what_it_checked_before(
        tmp_path, monkeypatch):
    """A config without preferences never reaches the engine's preference code."""
    import kb_core.preferences

    monkeypatch.chdir(tmp_path)
    def reached(*args, **kwargs):
        pytest.fail("a config without preferences reached the preference code")

    monkeypatch.setattr(kb_core.preferences, "apply_preferences", reached)
    env = {"HOST_DATABASE_URL": DSN}

    assert start_up_checks(_loaded(tmp_path, **env), list(SERVICES), env) == DSN


def test_a_receiver_key_read_from_another_variable_is_named_by_that_variable(tmp_path):
    env = {"HOST_DATABASE_URL": DSN, "HOST_INGEST_KEY": "abcd-1234"}
    loaded = _loaded(
        tmp_path,
        f'\n[ingest]\nreceiver = {{ enabled = true, port = {free_port()}, '
        'secret = { env = "HOST_INGEST_KEY" } }\n', **env)

    with pytest.raises(ServeRefusal) as refused:
        start_up_checks(loaded, ["ingest"], env)

    assert "HOST_INGEST_KEY" in str(refused.value)
    assert "abcd-1234" not in str(refused.value)
    assert start_up_checks(loaded, ["ingest"], {**env, "HOST_INGEST_KEY": SECRET}) == DSN


def test_the_hosts_serve_accepts_are_the_hosts_the_listener_protects():
    """`kb serve` keeps its own list of the hosts it will start the unauthenticated
    listener on, and the MCP server keeps the list of hosts it checks the Host header
    for. A host on the first and not the second would be a listener with no
    authentication and no Host check, so the two are held together here."""
    import kb_mcp.server

    assert set(MCP_HOSTS) == set(kb_mcp.server._PROTECTED_LOCAL_HOSTS)
    for host in MCP_HOSTS:
        settings = kb_mcp.server.local_transport_security(host)
        assert settings is not None and settings.enable_dns_rebinding_protection
    for host in ("127.0.0.2", "0.0.0.0", "kb.example.com"):
        assert host not in MCP_HOSTS
        assert kb_mcp.server.local_transport_security(host) is None


def test_serve_announces_the_address_attach_resolves(tmp_path, database, monkeypatch, capsys):
    """The address printed at start and the address `kb mcp --attach` works out from the
    same config are one function's answer, for an IPv6 listener too."""
    from ego_os import attach

    monkeypatch.setattr(serve.Supervisor, "run", lambda self: 0)
    for host, shown in (("127.0.0.1", "127.0.0.1"), ("::1", "[::1]")):
        port = free_port()
        path = _write(tmp_path, f'\n[mcp]\nhost = "{host}"\nport = {port}\n')
        env = {"HOST_DATABASE_URL": database}

        assert main(str(path), only="mcp", env=env) == 0

        announced = [line for line in capsys.readouterr().out.splitlines()
                     if "MCP listener" in line]
        assert announced == [f"[kb-serve] MCP listener: http://{shown}:{port}/mcp"]
        assert announced[0].endswith(attach.resolve_url(None, str(path), env))


def test_an_mcp_host_the_library_does_not_protect_is_refused(tmp_path):
    """The MCP library checks the Host header of a request only for a listener on one of
    three names. Any other address, loopback or not, would be served without that check
    and without authentication."""
    env = {"HOST_DATABASE_URL": DSN}
    for host in ("127.0.0.2", "0.0.0.0"):
        loaded = _loaded(tmp_path, f'\n[mcp]\nhost = "{host}"\nport = {free_port()}\n', **env)
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, ["ingest", "mcp"], env)
        assert "[mcp] host" in str(refused.value)
        # The rejected value is not repeated: the three names that are accepted are.
        assert host not in str(refused.value)
        assert all(name in str(refused.value) for name in MCP_HOSTS)
        assert start_up_checks(loaded, ["ingest"], env) == DSN

    for host in MCP_HOSTS:
        loaded = _loaded(tmp_path, f'\n[mcp]\nhost = "{host}"\nport = {free_port()}\n', **env)
        assert start_up_checks(loaded, ["mcp"], env) == DSN


def test_a_port_something_listens_on_is_refused(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]

        env = {"HOST_DATABASE_URL": DSN}
        loaded = _loaded(tmp_path, f"\n[mcp]\nport = {port}\n", **env)
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, ["mcp"], env)
        assert "[mcp] port" in str(refused.value)
        assert str(port) in str(refused.value) and "in use" in str(refused.value)
        # A listener that is not started needs no port.
        assert start_up_checks(loaded, ["ingest"], env) == DSN

        env = {"HOST_DATABASE_URL": DSN, "KB_INGEST_SECRET": SECRET}
        loaded = _loaded(tmp_path, _receiver(port), **env)
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, ["ingest", "mcp"], env)
        assert "[ingest] receiver port" in str(refused.value)
        assert str(port) in str(refused.value) and "in use" in str(refused.value)
        assert start_up_checks(loaded, ["mcp"], env) == DSN


def test_a_database_that_does_not_answer_is_a_refusal_that_never_shows_the_url(tmp_path):
    env = {"HOST_DATABASE_URL": DSN}
    loaded = _loaded(tmp_path, **env)

    with pytest.raises(ServeRefusal) as refused:
        migrate_database(loaded, DSN, env)

    text = str(refused.value)
    assert "HOST_DATABASE_URL" in text
    assert DSN not in text and "kb:kb" not in text

    # A value the driver cannot read at all. Its own complaint quotes pieces of the
    # value, and a piece of a mistyped URL can be the password, so none of it is shown.
    mistyped = "orchard-pay-password host=127.0.0.1"
    with pytest.raises(ServeRefusal) as refused:
        migrate_database(loaded, mistyped, {"HOST_DATABASE_URL": mistyped})
    assert "HOST_DATABASE_URL" in str(refused.value)
    assert "orchard" not in str(refused.value)


@pytest.mark.parametrize("rest, refused", [
    ("kb:My?x@Sekr3t@127.0.0.1/example", True),
    ("kb:My?x@Se/kr3t@127.0.0.1/example", True),
    ("127.0.0.1/example@orchard", True),
    ("kb:kb@127.0.0.1/example@orchard", True),
    ("kb:kb@127.0.0.1/example%40orchard", False),
    ("kb:My?x@127.0.0.1/example", False),
    ("kb:kb@127.0.0.1/example?application_name=a@b", False),
    ("127.0.0.1/example?user=kb@orchard", False),
])
def test_a_bare_at_sign_is_refused_where_the_driver_would_misplace_it(rest, refused):
    """The line names each part the @ can be in, for a database's name looks like the end
    of a password; and it quotes nothing. An @ the driver reads as it is meant is taken."""
    if not refused:
        assert safe_reason(f"postgresql://{rest}", "HOST_DATABASE_URL")(OSError("x")) == "x"
        return
    with pytest.raises(ServeRefusal) as raised:
        safe_reason(f"postgresql://{rest}", "HOST_DATABASE_URL")
    assert str(raised.value) == (
        "database.url: the value of HOST_DATABASE_URL is not a database URL the driver can "
        "read as it is meant: in a user name, a password or a database name, @ is written "
        "%40, / is %2F and : is %3A")


# ---- what is only a warning -------------------------------------------------------------

def test_an_unreachable_provider_is_a_warning_never_a_refusal(tmp_path):
    """A provider that does not answer fails the tasks routed to it, and those tasks are
    retried; the services still have work they can do. So it is said, and the start goes
    on."""
    closed = free_port()

    # The packaged routing sends embed to the local inference server.
    env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": f"http://127.0.0.1:{closed}"}
    loaded = _loaded(tmp_path, **env)
    warnings = inference_warnings(loaded, env, timeout=2.0)
    assert len(warnings) == 1
    assert all(word in warnings[0] for word in ("local", "unreachable", "embed"))
    assert f"http://127.0.0.1:{closed}" in warnings[0]
    assert start_up_checks(loaded, list(SERVICES), env) == DSN

    with fake_embeddings() as fake:
        env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": fake.url}
        assert inference_warnings(_loaded(tmp_path, **env), env, timeout=2.0) == []
        # The question asked carries no text: one GET, nothing posted.
        assert [(r.get("method"), r["path"]) for r in fake.requests] == [("GET", "/health")]

        # A remote embedder nothing answers for, beside a local server that does.
        routing = remote_routing(tmp_path, f"http://127.0.0.1:{closed}/v1")
        env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": fake.url, "KB_EMBED_API_KEY": KEY}
        loaded = _loaded(tmp_path, f'\n[files]\ninference = "{routing}"\n', **env)
        warnings = inference_warnings(loaded, env, timeout=2.0)
        assert len(warnings) == 1
        assert "openai-compatible" in warnings[0] and "embed" in warnings[0]
        assert KEY not in warnings[0]
        assert start_up_checks(loaded, list(SERVICES), env) == DSN


# ---- the claude command-line tool ---------------------------------------------------------
#
# The packaged routing sends the ten completion tasks to claude-cli. Every environment
# here is a dict the test builds, with the stub's directory as the PATH it searches (or no
# `claude` on it at all); the suite's tripwire is never reached.

_CLAUDE_TASKS = ", ".join(sorted(name for name, spec in TASKS.items()
                                 if spec.kind == COMPLETION))


def _claude_env(stub=None, **more: str) -> dict:
    path = "/usr/bin:/bin" if stub is None else f"{stub.directory}:/usr/bin:/bin"
    return {"HOST_DATABASE_URL": DSN, "PATH": path, **more}


def _not_ready(detail: str) -> str:
    return (f"the claude-cli inference provider is not ready ({detail}); tasks that need "
            f"it: {_CLAUDE_TASKS}; they fail until it is; sign in with claude auth login, "
            "or set CLAUDE_CODE_OAUTH_TOKEN from claude setup-token")


def _ending(detail: str) -> str:
    return (f"the claude-cli inference provider is signed in, with an end in sight "
            f"({detail}); tasks that run through it: {_CLAUDE_TASKS}; they run until the "
            "sign-in ends; sign in again before then with claude auth login, or set "
            "CLAUDE_CODE_OAUTH_TOKEN from claude setup-token")


def test_a_claude_cli_that_is_missing_signed_out_or_expiring_is_one_line_naming_its_tasks(
        tmp_path):
    """One line each, naming all ten tasks and the two ways to sign in. A warning: the
    start-up checks pass with the same config and environment.

    A command that cannot run the tasks is "not ready" and its tasks "fail until it is".
    A command that is signed in and gives an end within days runs them, and its line
    says neither: the words "not ready" and "fail" are for a provider that does not
    work."""
    assert _CLAUDE_TASKS.count(",") == 9

    env = _claude_env()
    loaded = _loaded(tmp_path, **env)
    assert claude_cli_warnings(loaded, env) == [_not_ready("claude was not found on PATH")]
    assert start_up_checks(loaded, list(SERVICES), env) == DSN

    stub = write_stub_claude(tmp_path / "stub", replies=False)
    env = _claude_env(stub)
    loaded = _loaded(tmp_path, **env)
    stub.signed_out()
    assert claude_cli_warnings(loaded, env) == [_not_ready("claude is signed out")]

    stub.auth("Error: the configuration could not be read\n", exit_status=1)
    assert claude_cli_warnings(loaded, env) == [_not_ready("its sign-in could not be read")]

    stub.signed_in(expires=in_days(3.04))
    (line,) = claude_cli_warnings(loaded, env)
    day = in_days(3.04)[:10]
    assert line == _ending(f"its sign-in ends in 3.0 days ({day})")
    assert "not ready" not in line and "fail" not in line
    assert start_up_checks(loaded, list(SERVICES), env) == DSN

    # The last day of a sign-in is said too. The date is given as the command's own,
    # because a date that close has not been observed to be the sign-in's end.
    stub.signed_in(expires=in_days(0.4))
    (line,) = claude_cli_warnings(loaded, env)
    assert line == _ending("claude gives an end of sign-in less than a day ahead, or "
                           f"past ({in_days(0.4)[:10]})")
    assert "not ready" not in line and "fail" not in line

    # So is a date already past while the command says it is signed in: the passes run.
    stub.signed_in(expires=in_days(-3))
    (line,) = claude_cli_warnings(loaded, env)
    assert line == _ending("claude gives an end of sign-in less than a day ahead, or "
                           f"past ({in_days(-3)[:10]})")
    assert [call["mode"] for call in stub.calls()] == ["auth status"] * 5


def test_a_signed_in_claude_cli_is_no_warning_by_login_or_by_token(tmp_path):
    stub = write_stub_claude(tmp_path / "stub", replies=False)
    env = _claude_env(stub)
    loaded = _loaded(tmp_path, **env)
    assert claude_cli_warnings(loaded, env) == []
    stub.signed_in(expires=in_days(25))
    assert claude_cli_warnings(loaded, env) == []

    # A token install: the token reaches the command, an API key left in the shell does
    # not, and neither is in anything said.
    stub.signed_in(method="oauth_token")
    env = _claude_env(stub, CLAUDE_CODE_OAUTH_TOKEN=FAKE_TOKEN, ANTHROPIC_API_KEY=FAKE_API_KEY)
    assert claude_cli_warnings(_loaded(tmp_path, **env), env) == []
    assert stub.calls()[-1] == {"mode": "auth status", "token": "expected", "bare": False,
                                "anthropic": []}

    # The command is found through KB_CLAUDE_CLI_BIN as the provider finds it.
    env = {"HOST_DATABASE_URL": DSN, "KB_CLAUDE_CLI_BIN": str(stub.path)}
    assert claude_cli_warnings(_loaded(tmp_path, **env), env) == []
    assert len(stub.calls()) == 4


@pytest.mark.parametrize("switch", ["\n[enrichment]\nllm_passes = false\n", None],
                         ids=["written-false", "left-out"])
def test_with_the_llm_passes_off_the_claude_cli_is_never_run(tmp_path, switch):
    """Off means nothing is asked: the command is signed out here, and it is neither
    warned about nor run."""
    stub = write_stub_claude(tmp_path / "stub", replies=False)
    stub.signed_out()
    env = _claude_env(stub)
    if switch is None:
        path = tmp_path / "kb.toml"
        path.write_text(_CONFIG + f"\n[mcp]\nport = {free_port()}\n", encoding="utf-8")
        off = load_config(path, env=env)
    else:
        off = _loaded(tmp_path, switch, **env)
    assert off.config.enrichment.llm_passes is False
    assert claude_cli_warnings(off, env) == []
    assert stub.calls() == []
    # The same host with the passes on is told.
    assert claude_cli_warnings(_loaded(tmp_path, **env), env) == [
        _not_ready("claude is signed out")]


def test_a_routing_that_sends_nothing_to_the_claude_cli_never_runs_it(tmp_path):
    stub = write_stub_claude(tmp_path / "stub", replies=False)
    stub.signed_out()
    routing = tmp_path / "inference.toml"
    routing.write_text(render_routing(
        completion="openai-compatible", embed="local", url="https://example.com/v1",
        completion_model="example-chat"), encoding="utf-8")
    env = _claude_env(stub)
    loaded = _loaded(tmp_path, '\n[files]\ninference = "inference.toml"\n', **env)
    assert claude_cli_warnings(loaded, env) == []
    assert stub.calls() == []


def test_the_claude_cli_warning_holds_no_credential_and_no_address(tmp_path):
    stub = write_stub_claude(tmp_path / "stub", replies=False)
    stub.auth('{"loggedIn": false, "email": "%s", "note": "{env:CLAUDE_CODE_OAUTH_TOKEN}"}'
              % STUB_EMAIL, exit_status=1)
    env = _claude_env(stub, CLAUDE_CODE_OAUTH_TOKEN=FAKE_TOKEN, ANTHROPIC_API_KEY=FAKE_API_KEY)
    (line,) = claude_cli_warnings(_loaded(tmp_path, **env), env)
    assert line == _not_ready("claude is signed out")
    assert not any(secret in line for secret in (FAKE_TOKEN, FAKE_API_KEY, STUB_EMAIL))


def test_serve_prints_the_claude_cli_warning_and_starts_all_the_same(
        tmp_path, database, monkeypatch, capsys):
    """Through the command: one `kb serve: warning:` line for the signed-out command, and
    the supervisor is still handed every service. Signed in, no line at all."""
    started = []

    class Recorder:
        def __init__(self, services, **kwargs):
            started.append(list(services))

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "Supervisor", Recorder)
    monkeypatch.setattr(serve, "inference_warnings", lambda *a, **k: [])
    stub = write_stub_claude(tmp_path / "stub", replies=False)
    stub.signed_out()
    path = _write(tmp_path)
    env = _claude_env(stub, HOST_DATABASE_URL=database)

    assert main(str(path), only="ingest,mcp", env=env) == 0
    err = capsys.readouterr().err
    assert err == "kb serve: warning: " + _not_ready("claude is signed out") + "\n"

    stub.signed_in()
    assert main(str(path), only="ingest,mcp", env=env) == 0
    assert capsys.readouterr().err == ""
    assert started == [["ingest", "mcp"], ["ingest", "mcp"]]


# ---- the command as a whole -------------------------------------------------------------

class _NeverStarted:
    """Stands in for the supervisor in a test of a start that must not get that far."""

    def __init__(self, *args, **kwargs) -> None:
        raise AssertionError("the supervisor was built for a start that should be refused")


def test_a_tenant_process_is_refused(monkeypatch, capsys):
    """A tenant's services are started by the command that knows the tenant registry. The
    refusal comes before any file is read."""
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    monkeypatch.setattr(serve, "load_config", _NeverStarted)

    assert main(env={"KB_TENANT": "alice", "KB_DATABASE_URL": DSN}) == 2

    captured = capsys.readouterr()
    assert captured.err.startswith("kb serve:") and "kb-run --tenant" in captured.err
    assert captured.out == ""


def test_a_refusal_is_one_line_and_nothing_is_started(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    path = _write(tmp_path)

    assert main(str(path), env={}) == 1
    captured = capsys.readouterr()
    assert captured.err == ("kb serve: database.url: the environment variable "
                            "HOST_DATABASE_URL is not set\n")
    assert captured.out == ""

    # A config that does not validate is refused the same way, by the loader's own text.
    path.write_text(_CONFIG + "nope = 1\n", encoding="utf-8")
    assert main(str(path), env={"HOST_DATABASE_URL": DSN}) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("kb serve: ") and "database.nope" in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""

    # A selection that names no service of this command is a usage error.
    assert main(str(path), only="backend", env={"HOST_DATABASE_URL": DSN}) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("kb serve: ") and "backend" in captured.err


def test_main_migrates_then_hands_the_selected_children_to_the_supervisor(
        tmp_path, database, monkeypatch, capsys):
    """The order of a start that is not refused: the checks, the migration in this
    process, the warnings, three lines saying what is about to run, then the supervisor,
    which is given this command's label and told to leave a child that exits 0 finished."""
    seen = {}

    class Recorder:
        def __init__(self, services, *, command, env, label, restart_clean_exit):
            with psycopg.connect(database) as c:
                seen["migrated"] = c.execute(
                    "SELECT count(*) FROM kb.schema_migrations").fetchone()[0]
            seen.update(services=services, label=label, restart_clean_exit=restart_clean_exit,
                        commands={s: command(s) for s in services},
                        envs={s: env(s) for s in services})

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "Supervisor", Recorder)
    closed = free_port()
    path = _write(tmp_path)
    port = load_config(path, env={}).config.mcp.port
    env = {"HOST_DATABASE_URL": database, "KB_INFERENCE_URL": f"http://127.0.0.1:{closed}",
           "KB_MCP_AUTH": "cf-access"}

    assert main(str(path), only="mcp,ingest", env=env) == 0

    assert seen["migrated"] > 0
    assert seen["services"] == ["ingest", "mcp"]
    assert seen["label"] == "kb-serve" and seen["restart_clean_exit"] is False
    assert seen["commands"] == {s: child_command(s) for s in ("ingest", "mcp")}
    for service in ("ingest", "mcp"):
        assert seen["envs"][service]["KB_DATABASE_URL"] == database
        assert seen["envs"][service]["KB_CONFIG"] == str(path.resolve())
    assert "KB_MCP_AUTH" not in seen["envs"]["mcp"]

    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        f"[kb-serve] config: {path.resolve()}",
        f"[kb-serve] MCP listener: http://127.0.0.1:{port}/mcp",
        "[kb-serve] starting: ingest, mcp (Ctrl-C stops everything)",
    ]
    warnings = [line for line in captured.err.splitlines()
                if line.startswith("kb serve: warning: ")]
    # Two things this host's routing needs and this environment does not have: the local
    # inference server, and a `claude` command (the environment has no PATH at all).
    assert len(warnings) == 2
    assert "the local inference provider is unreachable" in warnings[0]
    assert warnings[1].startswith(
        "kb serve: warning: the claude-cli inference provider is not ready "
        "(claude was not found on PATH); tasks that need it: ")
    assert database not in captured.err + captured.out


def test_under_manual_serve_refuses_a_stale_schema_and_starts_nothing(
        tmp_path, database, monkeypatch, capsys):
    """`[database] migrate = "manual"` and a schema an earlier engine migrated: the
    command's own migrate step applies nothing and is refused with the one line that
    names what is missing. Exit status 1, nothing on stdout, no supervisor, no child.
    Once the migrations are applied the same start goes on, and still applies nothing."""
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    path = _write(tmp_path, 'migrate = "manual"\n')
    missing = migrate_as_an_older_engine(database, tmp_path / "older", schema="kb")
    older = set(every_version()) - set(missing)
    env = {"HOST_DATABASE_URL": database, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}

    assert main(str(path), only="mcp,ingest", env=env) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        'kb serve: [database] migrate is "manual" and the engine\'s tables in schema "kb" '
        f'lack 2 migrations: {", ".join(missing)}; nothing was applied; run kb migrate\n')
    assert database not in captured.err
    assert applied_versions(database, "kb") == older

    # What `kb migrate` does, then the same start.
    assert migrate_database(load_config(path, env=env), database, env,
                            action=serve.apply_migrations) == missing
    seen = {}

    class Recorder:
        def __init__(self, services, **rest):
            seen["services"] = services

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "Supervisor", Recorder)
    monkeypatch.setattr(serve, "apply_migrations",
                        lambda engine: pytest.fail("serve applied the migrations"))
    assert main(str(path), only="mcp,ingest", env=env) == 0
    assert seen["services"] == ["ingest", "mcp"]
    assert applied_versions(database, "kb") == set(every_version())


def test_without_manual_serve_applies_what_is_pending(tmp_path, database, monkeypatch):
    """The same stale schema under a config that leaves the key out: the start applies
    the two migrations before any child, as it always did."""
    seen = {}

    class Recorder:
        def __init__(self, services, **rest):
            seen["applied"] = applied_versions(database, "kb")

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "Supervisor", Recorder)
    path = _write(tmp_path)
    migrate_as_an_older_engine(database, tmp_path / "older", schema="kb")
    env = {"HOST_DATABASE_URL": database, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}

    assert main(str(path), only="mcp,ingest", env=env) == 0
    assert seen["applied"] == set(every_version())


def test_an_install_with_no_config_file_is_served_from_the_environment(
        tmp_path, database, monkeypatch, capsys):
    """No `kb.toml` anywhere: the variables an install has always been configured with
    are the config, the engine is in `public`, and no child is pointed at a file."""
    seen = {}

    class Recorder:
        def __init__(self, services, *, env, **rest):
            seen.update(services=services, envs={s: env(s) for s in services})

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "Supervisor", Recorder)
    monkeypatch.chdir(tmp_path)
    port = free_port()
    env = {"KB_DATABASE_URL": database, "KB_CONFIG": " ", "KB_INGEST_RECEIVER": "0",
           "KB_MCP_PORT": str(port), "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}

    assert main(only="ingest,mcp", env=env) == 0

    assert seen["services"] == ["ingest", "mcp"]
    for child in seen["envs"].values():
        assert "KB_CONFIG" not in child and child["KB_DATABASE_URL"] == database
    assert seen["envs"]["mcp"]["KB_MCP_PORT"] == str(port)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "[kb-serve] config: the environment (no kb.toml)"
    assert out[1] == f"[kb-serve] MCP listener: http://127.0.0.1:{port}/mcp"
    with psycopg.connect(database) as c:
        assert c.execute("SELECT count(*) FROM public.schema_migrations").fetchone()[0] > 0

    # Without the engine's own variable there is no database to serve.
    del env["KB_DATABASE_URL"]
    assert main(only="ingest,mcp", env=env) == 1
    assert capsys.readouterr().err == ("kb serve: database.url: the environment variable "
                                       "KB_DATABASE_URL is not set\n")


# ---- with the LLM passes off ------------------------------------------------------------

_LLM_PASSES_OFF = "\n[enrichment]\nllm_passes = false\n"


def test_with_the_llm_passes_off_only_ingest_and_the_listener_are_services():
    """The three services that only make model calls are left out of the default, may be
    excluded as before, and are refused by name when `--only` asks for one."""
    assert MODEL_SERVICES == ("reanalyze", "resolve", "consolidate")
    everything = select_services(None, None)
    assert drop_model_services(everything, only=None, llm_passes=False) == ["ingest", "mcp"]
    assert drop_model_services(select_services(None, "resolve,mcp"), only=None,
                               llm_passes=False) == ["ingest"]
    assert drop_model_services(["ingest", "mcp"], only="ingest,mcp",
                               llm_passes=False) == ["ingest", "mcp"]
    for only in ("reanalyze", "ingest,resolve", "consolidate,mcp,reanalyze"):
        with pytest.raises(ServeRefusal) as refused:
            drop_model_services(select_services(only, None), only=only, llm_passes=False)
        text = str(refused.value)
        assert text.startswith("enrichment.llm_passes is false; ")
        assert "\n" not in text
        assert all(name in text for name in select_services(only, None)
                   if name in MODEL_SERVICES)
    # Named in --only and then excluded again: nothing is asked for that cannot run.
    assert drop_model_services(select_services("ingest,resolve", "resolve"),
                               only="ingest,resolve", llm_passes=False) == ["ingest"]
    # With the passes on, whatever was selected is what runs.
    for only in (None, "reanalyze", "ingest,mcp"):
        chosen = select_services(only, None)
        assert drop_model_services(chosen, only=only, llm_passes=True) == chosen


def test_with_the_llm_passes_off_no_enrichment_file_or_prompt_is_checked(tmp_path):
    """The passes and the meaning judge's prompt are what the ingest daemon would read; with
    the switch off it reads neither, so neither is checked, also when `[files] enrichment`
    names a file that would not load and a prompt beside it would not resolve."""
    from kb_core.meaning_judge import SYSTEM_FILE as meaning_prompt

    env = {"HOST_DATABASE_URL": DSN}
    (tmp_path / "enrichment.toml").write_text("[[pass]\nnot toml", encoding="utf-8")
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / meaning_prompt).write_text("{{include:absent.examples.md}}",
                                                       encoding="utf-8")
    files = '\n[files]\nenrichment = "enrichment.toml"\n'
    on = _loaded(tmp_path, files, **env)
    with pytest.raises(ServeRefusal):
        start_up_checks(on, ["ingest", "mcp"], env)
    off = _loaded(tmp_path, files + _LLM_PASSES_OFF, **env)
    assert start_up_checks(off, ["ingest", "mcp"], env) == DSN


def _completions_routed_to(tmp_path: Path, url: str) -> str:
    """The `[files]` table of a host whose routing file sends every completion task to the
    OpenAI-compatible endpoint at `url`, its key read from `HOST_LLM_API_KEY`, and embeds
    with the local server. The routing is written by the engine's own renderer."""
    (tmp_path / "inference.toml").write_text(render_routing(
        completion="openai-compatible", embed="local", url=url,
        api_key_env="HOST_LLM_API_KEY", completion_model="example-chat"), encoding="utf-8")
    return '\n[files]\ninference = "inference.toml"\n'


@pytest.mark.parametrize("switch", [_LLM_PASSES_OFF, None], ids=["written-false", "left-out"])
def test_with_the_llm_passes_off_nothing_is_asked_of_a_completion_provider(tmp_path, switch):
    """Every completion task is routed to an endpoint whose key variable is not set. With
    the passes off no service ever asks that endpoint anything, so the start is not
    refused for the key, no warning names the endpoint, and nothing is sent to it: the
    same for a config that writes `false` and for one that leaves the switch out."""
    with fake_endpoint() as endpoint, fake_embeddings() as local:
        env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": local.url}
        files = _completions_routed_to(tmp_path, endpoint.openai_url)
        if switch is None:
            path = tmp_path / "kb.toml"
            path.write_text(_CONFIG + files + _EMBEDDING_ON
                            + f"\n[mcp]\nport = {free_port()}\n", encoding="utf-8")
            assert "enrichment" not in path.read_text(encoding="utf-8")
            off = load_config(path, env=env)
        else:
            off = _loaded(tmp_path, files + switch, **env)
        assert off.config.enrichment.llm_passes is False
        assert "HOST_LLM_API_KEY" not in env

        assert start_up_checks(off, ["ingest", "mcp"], env) == DSN
        assert inference_warnings(off, env, timeout=2.0) == []
        assert endpoint.requests == []
        # The embedder is in use, and its provider was the one asked.
        assert [(r.get("method"), r["path"]) for r in local.requests] == [("GET", "/health")]

    # Both servers are gone. The local one is named, for the embedder alone; the endpoint
    # still is not, and no completion task is listed as needing anything.
    warnings = inference_warnings(off, env, timeout=2.0)
    assert len(warnings) == 1 and "the local inference provider" in warnings[0]
    assert "tasks that need it: embed;" in warnings[0]
    assert "openai-compatible" not in warnings[0]


def test_with_the_llm_passes_on_a_completion_endpoint_s_missing_key_refuses_the_start(
        tmp_path):
    """The same host with the passes on: its daemons would stop at the first completion
    client they build, so the start is refused, in one line that names the variable and
    the tasks. With the key set the start goes on, and the endpoint is then asked whether
    it answers, with the key and no text."""
    with fake_endpoint() as endpoint, fake_embeddings() as local:
        env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": local.url}
        files = _completions_routed_to(tmp_path, endpoint.openai_url)
        on = _loaded(tmp_path, files, **env)
        assert on.config.enrichment.llm_passes is True

        for missing in (env, {**env, "HOST_LLM_API_KEY": "  "}):
            with pytest.raises(ServeRefusal) as refused:
                start_up_checks(on, list(SERVICES), missing)
            text = str(refused.value)
            assert "\n" not in text
            assert text.startswith("the inference routing names HOST_LLM_API_KEY for the "
                                   "key of the openai-compatible endpoint")
            assert text.endswith("and that variable is not set")
            for name, spec in TASKS.items():
                assert (name in text) is (spec.kind == COMPLETION), name
        assert endpoint.requests == [] and local.requests == []    # refused, nothing asked

        keyed = {**env, "HOST_LLM_API_KEY": KEY}
        assert start_up_checks(on, list(SERVICES), keyed) == DSN
        assert endpoint.requests == []                              # the check asks nobody
        assert inference_warnings(on, keyed, timeout=2.0) == []
        (asked,) = endpoint.requests
        assert (asked["method"], asked["path"]) == ("GET", "/v1/models")
        assert asked["headers"]["Authorization"] == f"Bearer {KEY}"

    # The endpoint is gone: a warning, naming the completion tasks, and never the key.
    warnings = inference_warnings(on, keyed, timeout=2.0)
    named = [w for w in warnings if "the openai-compatible inference provider" in w]
    assert len(named) == 1 and "unreachable" in named[0] and "doc_kind" in named[0]
    assert KEY not in "".join(warnings)
    assert start_up_checks(on, list(SERVICES), keyed) == DSN


def test_a_completion_endpoint_that_needs_no_key_is_never_refused_for_one(tmp_path):
    env = {"HOST_DATABASE_URL": DSN}
    (tmp_path / "inference.toml").write_text(render_routing(
        completion="openai-compatible", embed="local", url="http://127.0.0.1:1/v1",
        completion_model="example-chat"), encoding="utf-8")
    on = _loaded(tmp_path, '\n[files]\ninference = "inference.toml"\n', **env)
    assert start_up_checks(on, list(SERVICES), env) == DSN


def test_serve_refuses_a_model_service_in_only_before_anything_starts(tmp_path, monkeypatch,
                                                                      capsys):
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    monkeypatch.setattr(serve, "migrate_database", _NeverStarted)
    path = _write(tmp_path, _LLM_PASSES_OFF)

    assert main(str(path), only="ingest,reanalyze", env={"HOST_DATABASE_URL": DSN}) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("kb serve: enrichment.llm_passes is false; ")
    assert "reanalyze" in captured.err and DSN not in captured.err


def test_with_the_llm_passes_off_an_exclusion_that_leaves_nothing_is_refused():
    """`--except ingest,mcp` leaves the three model services, and the switch drops those:
    nothing is left, which is a refusal and not an empty run."""
    for excluded in ("ingest,mcp", "mcp,ingest,resolve"):
        with pytest.raises(ServeRefusal) as refused:
            drop_model_services(select_services(None, excluded), only=None,
                                llm_passes=False)
        text = str(refused.value)
        assert text.startswith("enrichment.llm_passes is false; no service is left to run")
        assert "\n" not in text


def test_serve_refuses_an_exclusion_that_leaves_nothing_before_anything_starts(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    monkeypatch.setattr(serve, "migrate_database", _NeverStarted)
    path = _write(tmp_path, _LLM_PASSES_OFF)

    assert main(str(path), excluded="ingest,mcp", env={"HOST_DATABASE_URL": DSN}) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("\n") == 1
    assert captured.err.startswith("kb serve: enrichment.llm_passes is false; ")
    assert DSN not in captured.err


def test_serve_with_the_llm_passes_off_starts_ingest_and_the_listener(
        tmp_path, database, monkeypatch, capsys):
    seen = {}

    class Recorder:
        def __init__(self, services, **_rest):
            seen["services"] = services

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "Supervisor", Recorder)
    path = _write(tmp_path, _LLM_PASSES_OFF)
    env = {"HOST_DATABASE_URL": database, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}

    assert main(str(path), env=env) == 0
    assert seen["services"] == ["ingest", "mcp"]
    assert "[kb-serve] starting: ingest, mcp (Ctrl-C stops everything)" in \
        capsys.readouterr().out.splitlines()


# ---- the remote embedder is proved before anything starts -------------------------------

def _remote_serve(tmp_path, monkeypatch, url: str, body: str = ""):
    """`main` for a config whose `embed` routes to the remote embedder at `url`, with the
    migration and the supervisor recorded instead of run. Returns (path, env, seen)."""
    seen: list = []

    class Recorder:
        def __init__(self, services, **_rest):
            seen.append("started")

        def run(self) -> int:
            return 0

    monkeypatch.setattr(serve, "migrate_database", lambda *a, **k: seen.append("migrated"))
    monkeypatch.setattr(serve, "inference_warnings", lambda *a, **k: [])
    monkeypatch.setattr(serve, "Supervisor", Recorder)
    routing = remote_routing(tmp_path, url)
    path = _write(tmp_path, f'\n[files]\ninference = "{routing}"\n' + body)
    env = {"HOST_DATABASE_URL": DSN, "KB_EMBED_API_KEY": KEY}
    return path, env, seen


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_remote_embedder_that_rejects_an_embed_refuses_the_start(tmp_path, monkeypatch,
                                                                    capsys, status):
    """One real embed of one text, before the database is touched: a rejection is one
    line naming the endpoint and the status, and neither the key nor the text is in it."""
    with fake_embeddings(status=status, echo_auth=True) as fake:
        path, env, seen = _remote_serve(tmp_path, monkeypatch, fake.openai_url)
        assert main(str(path), only="ingest,mcp", env=env) == 1
        sent = fake.requests[0]["body"]["input"]
    assert seen == [] and len(sent) == 1
    captured = capsys.readouterr()
    assert captured.err.count("\n") == 1 and captured.out == ""
    assert captured.err.startswith(f"kb serve: the remote embedder at {fake.openai_url}/embeddings ")
    assert f"HTTP {status}" in captured.err
    assert KEY not in captured.err and sent[0] not in captured.err


def test_a_remote_embedder_of_another_width_refuses_the_start(tmp_path, monkeypatch, capsys):
    with fake_embeddings(dimensions=768) as fake:
        path, env, seen = _remote_serve(tmp_path, monkeypatch, fake.openai_url)
        assert main(str(path), only="ingest,mcp", env=env) == 1
    assert seen == []
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "768" in err and "1024" in err


def test_a_remote_embedder_that_embeds_lets_the_start_go_on(tmp_path, monkeypatch):
    with fake_embeddings() as fake:
        path, env, seen = _remote_serve(tmp_path, monkeypatch, fake.openai_url)
        assert main(str(path), only="ingest,mcp", env=env) == 0
        assert [r["path"] for r in fake.requests] == ["/v1/embeddings"]
    assert seen == ["migrated", "started"]


def test_an_unreachable_remote_embedder_is_still_only_a_warning(tmp_path, monkeypatch):
    path, env, seen = _remote_serve(tmp_path, monkeypatch, f"http://127.0.0.1:{free_port()}/v1")
    assert main(str(path), only="ingest,mcp", env=env) == 0
    assert seen == ["migrated", "started"]


_EMBEDDING_OFF = "\n[embedding]\nenabled = false\n"


def test_with_embedding_off_nothing_is_asked_of_an_embedding_provider(tmp_path):
    """Embedding off is an install with no embedder. Its routing file still names `embed`,
    because a routing file names every task, but no service builds an embedder: so the
    key variable of a remote one is not asked for, no warning names the provider `embed`
    routes to, and no request is sent to it. The same files with embedding on are
    refused, and asked."""
    with fake_embeddings() as local, fake_embeddings() as remote:
        # The routing the engine ships: `embed` to the local inference server.
        env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": local.url}
        off = _loaded(tmp_path, _EMBEDDING_OFF, **env)
        assert off.config.embedding.enabled is False
        assert start_up_checks(off, list(SERVICES), env) == DSN
        assert inference_warnings(off, env, timeout=2.0) == []
        assert local.requests == []

        # A remote embedder whose key variable is not set.
        routing = remote_routing(tmp_path, remote.openai_url)
        files = f'\n[files]\ninference = "{routing}"\n'
        off = _loaded(tmp_path, files + _EMBEDDING_OFF, **env)
        assert "KB_EMBED_API_KEY" not in env
        assert start_up_checks(off, list(SERVICES), env) == DSN
        remote_embedder_check(off, env)
        assert inference_warnings(off, env, timeout=2.0) == []
        assert remote.requests == []

        # Said the other way round: on, the same file is refused for the key.
        on = _loaded(tmp_path, files + "\n[embedding]\nenabled = true\n", **env)
        with pytest.raises(ServeRefusal, match="KB_EMBED_API_KEY"):
            start_up_checks(on, list(SERVICES), env)

    # Both servers are gone, and a host that never configured an embedder is told nothing
    # about the local inference server its shipped routing names for `embed`.
    assert inference_warnings(_loaded(tmp_path, _EMBEDDING_OFF, **env), env, timeout=2.0) == []
    on = _loaded(tmp_path, "\n[embedding]\nenabled = true\n", **env)
    (warning,) = inference_warnings(on, env, timeout=2.0)
    assert "the local inference provider is unreachable" in warning
    assert "tasks that need it: embed;" in warning
    # The file with the remote embedder sends its completion tasks to the local server,
    # and this host runs the passes: that server is named, for them and not for `embed`,
    # and the endpoint that would only have embedded is not named at all.
    (warning,) = inference_warnings(_loaded(tmp_path, files + _EMBEDDING_OFF, **env), env,
                                    timeout=2.0)
    assert "the local inference provider is unreachable" in warning
    assert "embed," not in warning and "embed;" not in warning
    assert "openai-compatible" not in warning


def test_a_config_that_leaves_embedding_out_has_no_embedder_and_no_warning(tmp_path):
    """The default: a `kb.toml` that does not mention `[embedding]` embeds nothing. With
    the routing the engine ships and no inference server anywhere, the start is not
    refused and the host is told nothing about the server `embed` is routed to."""
    path = tmp_path / "kb.toml"
    path.write_text(_CONFIG + f"\n[mcp]\nport = {free_port()}\n", encoding="utf-8")
    assert "embedding" not in path.read_text(encoding="utf-8")
    env = {"HOST_DATABASE_URL": DSN, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    loaded = load_config(path, env=env)
    assert loaded.config.embedding.enabled is False
    assert loaded.config.enrichment.llm_passes is False
    assert start_up_checks(loaded, ["ingest", "mcp"], env) == DSN
    remote_embedder_check(loaded, env)
    assert inference_warnings(loaded, env, timeout=2.0) == []


def test_no_embed_is_sent_with_embedding_off(tmp_path, monkeypatch):
    with fake_embeddings(status=401) as fake:
        path, env, seen = _remote_serve(tmp_path, monkeypatch, fake.openai_url,
                                        "\n[embedding]\nenabled = false\n")
        assert main(str(path), only="ingest,mcp", env=env) == 0
        assert fake.requests == [] and seen == ["migrated", "started"]


# ---- the HTTP API: a service a config switches on -----------------------------------------
#
# `http` (kb_core.httpapi) is not one of the five. It is off for every install with no
# kb.toml and for every config that does not say `[http] enabled = true`, and those start
# exactly what they started before it existed.

# 64 characters, four distinct: it passes the strength rule and is plainly no credential.
HTTP_SECRET = "wxyz" * 16


def _http(port: int | None = None, more: str = "") -> str:
    return f"\n[http]\nenabled = true\nport = {free_port() if port is None else port}\n{more}"


class _Recorder:
    """Stands where the supervisor is built: records the services and starts nothing."""

    seen: dict = {}

    def __init__(self, services, *, command, env, **_rest):
        type(self).seen = {"services": list(services),
                           "commands": {s: command(s) for s in services},
                           "envs": {s: env(s) for s in services}}

    def run(self) -> int:
        return 0


def test_a_config_without_http_runs_the_same_five_services(tmp_path, database, monkeypatch,
                                                           capsys):
    assert len(SERVICES) == 5 and OPTIONAL_SERVICES == ("http",)
    assert select_services(None, None) == list(SERVICES)
    for body in ("", "\n[http]\nenabled = false\n", "\n[http]\nport = 8051\n"):
        loaded = _loaded(tmp_path, body, HOST_DATABASE_URL=DSN)
        assert loaded.config.http.enabled is False
        assert with_http(select_services(None, None), only=None, excluded=None,
                         enabled=loaded.config.http.enabled) == list(SERVICES)
    # And the whole command: the five, and not a word about the HTTP API.
    monkeypatch.setattr(serve, "Supervisor", _Recorder)
    path = _write(tmp_path)
    env = {"HOST_DATABASE_URL": database, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    assert main(str(path), env=env) == 0
    assert _Recorder.seen["services"] == list(SERVICES)
    captured = capsys.readouterr()
    assert "[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp " in captured.out
    assert "HTTP API" not in captured.out + captured.err
    assert "[http]" not in captured.out + captured.err
    assert [line.split(":")[0] for line in captured.out.splitlines()] == [
        "[kb-serve] config", "[kb-serve] MCP listener", "[kb-serve] starting"]


def test_an_install_with_no_kb_toml_has_http_off(tmp_path, monkeypatch):
    """No variable maps to the section, so whatever the environment holds, an install
    with no kb.toml has the listener off and starts the five."""
    from kb_core.config import Http
    from kb_core.config.legacy import PROCESS_VARIABLES

    monkeypatch.chdir(tmp_path)
    env = {"KB_DATABASE_URL": DSN, "KB_HTTP_ENABLED": "1", "KB_HTTP": "true",
           "KB_HTTP_HOST": "0.0.0.0", "KB_HTTP_PORT": "8050", "KB_HTTP_SECRET": HTTP_SECRET,
           "KB_API_ENABLED": "1", "HTTP_ENABLED": "1", "KB_SERVE_HTTP": "1"}
    loaded = load_config(env=env)
    assert loaded.path is None and loaded.config.http == Http()
    assert all(origin == "default" for leaf, origin in loaded.provenance.items()
               if leaf.startswith("http."))
    assert not [variable.name for variable in PROCESS_VARIABLES if variable.leaf[0] == "http"]
    assert with_http(select_services(None, None), only=None, excluded=None,
                     enabled=loaded.config.http.enabled) == list(SERVICES)
    # A kb.toml boot does not take the switch from a variable either.
    assert _loaded(tmp_path, "", **env, HOST_DATABASE_URL=DSN).config.http == Http()


def test_http_joins_the_default_selection_only_when_the_config_enables_it(tmp_path):
    def chosen(only, excluded, enabled=True):
        return with_http(select_services(only, excluded), only=only, excluded=excluded,
                         enabled=enabled)

    assert chosen(None, None) == [*SERVICES, "http"]
    assert chosen(None, "http") == list(SERVICES)
    assert chosen(None, "mcp, http") == ["ingest", "reanalyze", "resolve", "consolidate"]
    assert chosen(None, "reanalyze,resolve,consolidate") == ["ingest", "mcp", "http"]
    assert chosen("http", None) == ["http"]
    assert chosen("http, ingest", None) == ["ingest", "http"]        # the order started
    assert chosen("mcp", None) == ["mcp"]                           # --only means only
    assert chosen("mcp,http", "http") == ["mcp"]
    # Off, `--except http` is accepted and changes nothing.
    assert chosen(None, "http", enabled=False) == list(SERVICES)
    assert chosen("mcp", "http", enabled=False) == ["mcp"]
    # The child is the engine's module, with the config and the database of every child.
    assert child_command("http") == [sys.executable, "-P", "-m", "kb_core.httpapi"]
    loaded = _loaded(tmp_path, _http(), HOST_DATABASE_URL=DSN)
    child = child_env("http", loaded, {"HOST_DATABASE_URL": DSN, "ORCHARD_HTTP_SECRET": "x"},
                      DSN)
    assert child["KB_CONFIG"] == str(loaded.path) and child["KB_DATABASE_URL"] == DSN
    assert child["ORCHARD_HTTP_SECRET"] == "x" and "KB_MCP_TRANSPORT" not in child


def test_only_http_with_the_setting_off_is_refused(tmp_path, monkeypatch, capsys):
    with pytest.raises(ServeRefusal) as refused:
        with_http(select_services("http", None), only="http", excluded=None, enabled=False)
    assert str(refused.value) == ("http.enabled is false; --only names the http service, "
                                  "which runs only with [http] enabled = true")
    with pytest.raises(ServeRefusal):
        with_http(select_services("mcp,http", None), only="mcp,http", excluded=None,
                  enabled=False)
    # The command: one line, exit 1, nothing started and no database opened.
    monkeypatch.setattr(serve, "Supervisor", _NeverStarted)
    path = _write(tmp_path)
    assert main(str(path), only="http", env={"HOST_DATABASE_URL": DSN}) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"kb serve: {refused.value}\n"
    # It is a name the command knows: a usage error is for a name it does not.
    assert select_services("http", None) == ["http"]
    with pytest.raises(ValueError) as unknown:
        select_services("https", None)
    assert "http" in str(unknown.value).split("the services are ")[1].split(", ")


def test_http_enabled_without_the_extra_is_refused(tmp_path, monkeypatch):
    from kb_core import extras

    env = {"HOST_DATABASE_URL": DSN}
    loaded = _loaded(tmp_path, _http(), **env)
    assert start_up_checks(loaded, ["http"], env) == DSN                # installed
    for missing in ("fastapi", "starlette", "uvicorn"):
        monkeypatch.setitem(sys.modules, missing, None)
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, ["ingest", "http"], {})
        line = str(refused.value)
        assert "\n" not in line and "pip install" not in line
        assert line.startswith(extras.message("server", "the http service of kb serve"))
        assert line.endswith(" To run without: kb serve --except http.")
        # A selection without it is not refused for it.
        assert start_up_checks(loaded, ["ingest"], env) == DSN
        monkeypatch.delitem(sys.modules, missing)


def test_http_keeps_running_when_llm_passes_are_off(tmp_path, database, monkeypatch):
    assert "http" not in MODEL_SERVICES
    assert drop_model_services([*SERVICES, "http"], only=None, llm_passes=False) == [
        "ingest", "mcp", "http"]
    assert drop_model_services(["http"], only="http", llm_passes=False) == ["http"]
    monkeypatch.setattr(serve, "Supervisor", _Recorder)
    path = _write(tmp_path, _LLM_PASSES_OFF + _http())
    env = {"HOST_DATABASE_URL": database, "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    assert main(str(path), env=env) == 0
    assert _Recorder.seen["services"] == ["ingest", "mcp", "http"]


def test_a_kb_toml_without_http_still_loads(tmp_path):
    """The section is optional, strict, and holds no secret: a config written before it
    existed loads as it did, an unknown key is refused by name, and a secret typed into
    the file is refused without being repeated."""
    from kb_core.config import ConfigError, Http, Secret

    assert _loaded(tmp_path, "", HOST_DATABASE_URL=DSN).config.http == Http()
    assert Http() == Http(enabled=False, host="127.0.0.1", port=8050, secret=None,
                          pool_max=8, max_inflight=32)
    full = _loaded(tmp_path, '\n[http]\nenabled = true\nhost = "localhost"\nport = 8123\n'
                             'secret = { env = "ORCHARD_HTTP_SECRET" }\npool_max = 4\n'
                             "max_inflight = 9\n", HOST_DATABASE_URL=DSN).config.http
    assert full == Http(enabled=True, host="localhost", port=8123,
                        secret=Secret.env("ORCHARD_HTTP_SECRET"), pool_max=4, max_inflight=9)
    typed = "a-value-typed-into-the-file-0123456789"
    for body, field in ((f'secret = "{typed}"', "http.secret"),
                        (f'secret = {{ value = "{typed}" }}', "http.secret"),
                        ('scope = "team-a"', "http.scope"), ('key = "x"', "http.key"),
                        ('enabled = "yes"', "http.enabled"), ("port = 70000", "http.port"),
                        ("pool_max = 0", "http.pool_max"),
                        ("max_inflight = 0", "http.max_inflight")):
        with pytest.raises(ConfigError) as refused:
            _loaded(tmp_path, f"\n[http]\n{body}\n", HOST_DATABASE_URL=DSN)
        assert refused.value.field == field and typed not in str(refused.value)


def test_serve_holds_the_http_api_to_its_bind_plan(tmp_path):
    """The start-up checks ask the function the child's own `main` asks, so the answer
    is the same line either way: no host off loopback without a secret, no secret that
    resolves to nothing or to a weak value."""
    from kb_core.httpapi.auth import BindRefused, bind_plan

    env = {"HOST_DATABASE_URL": DSN}
    named = 'secret = { env = "ORCHARD_HTTP_SECRET" }\n'
    refused_starts = [
        ('host = "0.0.0.0"\n', {}, "[http] secret is not set"),
        ('host = "127.0.0.2"\n', {}, "[http] secret is not set"),
        (named, {}, "ORCHARD_HTTP_SECRET is unset or empty"),
        (named, {"ORCHARD_HTTP_SECRET": "   "}, "ORCHARD_HTTP_SECRET is unset or empty"),
        (named, {"ORCHARD_HTTP_SECRET": "too-short"}, "ORCHARD_HTTP_SECRET is shorter than"),
        ('host = "0.0.0.0"\n' + named, {"ORCHARD_HTTP_SECRET": "change-me-" + "k" * 40},
         "ORCHARD_HTTP_SECRET is a placeholder value"),
        # The receiver's own key does not stand in for this listener's.
        (named, {"KB_INGEST_SECRET": HTTP_SECRET}, "ORCHARD_HTTP_SECRET is unset or empty"),
    ]
    for more, extra, said in refused_starts:
        loaded = _loaded(tmp_path, _http(more=more), **env)
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, ["http"], {**env, **extra})
        line = str(refused.value)
        assert said in line and "\n" not in line, line
        assert all(value not in line for value in extra.values())
        with pytest.raises(BindRefused) as by_the_module:
            bind_plan(loaded.config.http, {**env, **extra})
        assert line == str(by_the_module.value)
        # Not asked of a selection that leaves the listener out.
        assert start_up_checks(loaded, ["mcp"], {**env, **extra}) == DSN
    for more, extra in (("", {}), ('host = "localhost"\n', {}), ('host = "::1"\n', {}),
                        (named, {"ORCHARD_HTTP_SECRET": HTTP_SECRET}),
                        ('host = "0.0.0.0"\n' + named, {"ORCHARD_HTTP_SECRET": HTTP_SECRET})):
        loaded = _loaded(tmp_path, _http(more=more), **env)
        assert start_up_checks(loaded, ["http"], {**env, **extra}) == DSN


def test_a_port_the_http_api_would_bind_is_refused_when_in_use(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        env = {"HOST_DATABASE_URL": DSN}
        loaded = _loaded(tmp_path, _http(port), **env)
        with pytest.raises(ServeRefusal) as refused:
            start_up_checks(loaded, ["mcp", "http"], env)
        assert str(refused.value) == f"[http] port {port} on 127.0.0.1 is in use"
        assert start_up_checks(loaded, ["mcp"], env) == DSN


def test_serve_announces_the_http_api_and_warns_off_loopback(tmp_path, database,
                                                             monkeypatch, capsys):
    monkeypatch.setattr(serve, "Supervisor", _Recorder)
    base = {"HOST_DATABASE_URL": database,
            "KB_INFERENCE_URL": f"http://127.0.0.1:{free_port()}"}
    named = 'secret = { env = "ORCHARD_HTTP_SECRET" }\n'
    for host, shown, more, extra, warned in (
            ("127.0.0.1", "127.0.0.1", "", {}, False),
            ("::1", "[::1]", "", {}, False),
            ("localhost", "localhost", named, {"ORCHARD_HTTP_SECRET": HTTP_SECRET}, False),
            ("0.0.0.0", "0.0.0.0", named, {"ORCHARD_HTTP_SECRET": HTTP_SECRET}, True)):
        port = free_port()
        path = _write(tmp_path, _http(port, f'host = "{host}"\n{more}'))
        assert main(str(path), only="http", env={**base, **extra}) == 0
        assert _Recorder.seen["services"] == ["http"]
        captured = capsys.readouterr()
        assert captured.out.splitlines() == [
            f"[kb-serve] config: {path.resolve()}",
            f"[kb-serve] HTTP API: http://{shown}:{port}",
            "[kb-serve] starting: http (Ctrl-C stops everything)"]
        about_http = [line for line in captured.err.splitlines() if "HTTP API" in line]
        if warned:
            assert about_http == [
                "kb serve: warning: the HTTP API is bound to '0.0.0.0', which other "
                "machines may reach; its secret is a bearer token sent over plain HTTP, "
                "so put TLS in front of it (a reverse proxy or a tunnel)"]
        else:
            assert about_http == []
        assert HTTP_SECRET not in captured.out + captured.err
    # Selected by default beside the five, it is listed last and announced after MCP.
    path = _write(tmp_path, _http())
    assert main(str(path), env=base) == 0
    assert _Recorder.seen["services"] == [*SERVICES, "http"]
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in out] == [
        "[kb-serve] config", "[kb-serve] MCP listener", "[kb-serve] HTTP API",
        "[kb-serve] starting"]
    assert out[-1] == ("[kb-serve] starting: ingest, reanalyze, resolve, consolidate, mcp, "
                       "http (Ctrl-C stops everything)")
