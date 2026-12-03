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
    SERVICES,
    ServeRefusal,
    child_command,
    child_env,
    drop_model_services,
    inference_warnings,
    main,
    migrate_database,
    select_services,
    start_up_checks,
)
from kb_core.config import LoadedConfig, load_config
from tests.fake_embeddings import fake_embeddings, remote_routing
from tests.hosts import SECRET
from tests.processes import free_port

# A database URL nothing answers on. It is handed over and never connected to, except by
# the one test that shows what a database that does not answer is reported as.
DSN = "postgresql://kb:kb@127.0.0.1:1/kb_sdk_test_absent"

# An invented embedding key: present, and plainly not a credential.
KEY = "not-a-real-key"

_CONFIG = '[database]\nurl = { env = "HOST_DATABASE_URL" }\nschema = "kb"\n'


def _write(tmp_path: Path, body: str = "") -> Path:
    """A host's `kb.toml`: the database URL read from the host's own variable, the engine
    in a schema of its own, then `body`. A body that sets no `[mcp]` table gets one on a
    free port."""
    text = _CONFIG + body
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
    assert set(MODULES) == set(SERVICES)
    for service in SERVICES:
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


def test_a_policy_or_prompt_no_daemon_would_start_with_is_refused(tmp_path, capsys):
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
    assert len(warnings) == 1 and "local" in warnings[0]
    assert database not in captured.err + captured.out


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


def test_no_embed_is_sent_with_embedding_off(tmp_path, monkeypatch):
    with fake_embeddings(status=401) as fake:
        path, env, seen = _remote_serve(tmp_path, monkeypatch, fake.openai_url,
                                        "\n[embedding]\nenabled = false\n")
        assert main(str(path), only="ingest,mcp", env=env) == 0
        assert fake.requests == [] and seen == ["migrated", "started"]
