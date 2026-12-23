"""`python -m kb_core.config check|show`, and the committed `kb.toml.example`.

`check` is the promise that a file which passes is a file the engine opens: it applies the
same refusal the engine does and validates every enabled source against its connector,
building nothing. `show` prints what was resolved and where each value came from, and never
a secret.

`main` reads the process environment, so every test starts with the variables that feed a
config removed and in an empty working directory: a developer's own shell, or a
`sources.toml` lying around, must not add a notice or a provenance line to these
assertions."""
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from kb_connectors.obsidian.adapter import ObsidianAdapter
from kb_core.config import ConfigError, Secret, load_config
from kb_core.config.cli import describe, main
from kb_core.config.legacy import LEGACY_SOURCE_VARIABLES
from kb_core.connectors import RecordDecoder
from kb_core.ingest.sources import build_sources

EXAMPLE = Path(__file__).resolve().parents[1] / "kb.toml.example"

# The variables that still override a `kb.toml`, one per process-level setting.
OVERRIDING_VARIABLES = (
    "KB_DATABASE_URL", "KB_TICK_SECONDS", "KB_INGEST_RECEIVER", "KB_INGEST_HOST",
    "KB_INGEST_PORT", "KB_INGEST_SECRET", "KB_MCP_TRANSPORT", "KB_MCP_HOST", "KB_MCP_PORT")
# The ones a `kb.toml` boot reports on, or a legacy boot records as provenance.
REPORTED_VARIABLES = (
    "KB_EMBED_ENABLED", "KB_POLICY_CONFIG", "KB_INFERENCE_ROUTING", "KB_ENRICHMENT_CONFIG")


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in ("KB_CONFIG", "KB_TENANT", *LEGACY_SOURCE_VARIABLES, *OVERRIDING_VARIABLES,
                 *REPORTED_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


# ---- the committed template -------------------------------------------------------------

def test_the_example_passes_check(monkeypatch, tmp_path, capsys):
    assert main(["check", str(EXAMPLE)]) == 0
    assert capsys.readouterr().out.strip() == f"ok: {EXAMPLE.resolve()}"


def test_the_example_holds_only_placeholders():
    text = EXAMPLE.read_text()
    assert "/Users/you/Notes" in text and "@" not in text
    assert not re.search(r"temp|temporary|revert", text, re.I)


# ---- check ------------------------------------------------------------------------------

def test_check_without_a_config_reports_the_legacy_boot(monkeypatch, tmp_path, capsys):
    assert main(["check"]) == 0
    assert capsys.readouterr().out.strip() == "ok: legacy boot (no kb.toml named)"


def test_check_reads_kb_config(monkeypatch, tmp_path, capsys):
    p = tmp_path / "kb.toml"
    p.write_text("[mcp]\nport = \"3000\"\n")
    monkeypatch.setenv("KB_CONFIG", str(p))
    assert main(["check"]) == 1
    assert capsys.readouterr().err.startswith("kb config: mcp.port: ")


def test_check_names_the_field_and_exits_non_zero(monkeypatch, tmp_path, capsys):
    p = tmp_path / "kb.toml"
    public = "[database]\nschema = \"public\"\n"
    obsidian = "kb_connectors.obsidian:ObsidianAdapter"
    for text, field in (
            ("[database]\ncolour = 1\n", "database.colour"),
            ('[database]\nschema = "pg_catalog"\n', "database.schema"),
            (public + "[[source]]\nname = \"n\"\nconnector = \"nope_pkg.mod:Thing\"\n",
             "source.n.connector"),
            (public + f"[[source]]\nname = \"n\"\nconnector = \"{obsidian}\"\n",
             "source.n.options.vault")):
        p.write_text(text)
        assert main(["check", str(p)]) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith(f"kb config: {field}: ") and "Traceback" not in captured.err
        assert captured.out == ""


def test_check_accepts_the_default_schema(tmp_path, capsys):
    p = tmp_path / "kb.toml"
    p.write_text("[mcp]\nport = 3999\n")
    assert main(["check", str(p)]) == 0
    assert capsys.readouterr().out.strip() == f"ok: {p.resolve()}"


def test_a_sources_file_that_cannot_be_read_is_one_line_not_a_traceback(monkeypatch, tmp_path,
                                                                       capsys):
    monkeypatch.setenv("KB_SOURCES_CONFIG", str(tmp_path))          # a directory
    for args in (["check"], ["show"]):
        assert main(args) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith(f"kb config: source: {tmp_path}: cannot be read: ")
        assert "KB_SOURCES_CONFIG" in captured.err and captured.out == ""


def test_check_reports_a_file_that_is_not_there(tmp_path, capsys):
    assert main(["check", str(tmp_path / "absent.toml")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("kb config: config: ") and "no such file" in err


def test_check_does_not_resolve_a_disabled_source(monkeypatch, tmp_path):
    p = tmp_path / "kb.toml"
    p.write_text("[database]\nschema = \"public\"\n[[source]]\nname = \"n\"\n"
                 "connector = \"nope_pkg.mod:Thing\"\nenabled = false\n")
    assert main(["check", str(p)]) == 0


def test_check_refuses_a_layer_the_connector_would_refuse(monkeypatch, tmp_path, capsys):
    """`check` passing and the daemon then refusing the same file is the failure this
    pins: both must name the same setting."""
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[[source]]\nname = "notes"\n'
                 'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
                 '[source.options]\nvault = "/Users/you/Notes"\nlayer = "!!!"\n')
    assert main(["check", str(p)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("kb config: source.notes.options.layer: ") and "!!!" not in err
    with pytest.raises(ConfigError) as refused:
        build_sources(load_config(p, env={}).config.sources)
    assert refused.value.field == "source.notes.options.layer"
    # The same for an install with no kb.toml, where the layer is a variable.
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", "/Users/you/Notes")
    monkeypatch.setenv("KB_OBSIDIAN_LAYER", "!!!")
    assert main(["check"]) == 1
    assert capsys.readouterr().err.startswith("kb config: source.obsidian.options.layer: ")


def test_check_names_the_input_that_set_a_refused_value_on_a_legacy_boot(monkeypatch, tmp_path,
                                                                        capsys):
    """With no kb.toml nobody wrote `source.obsidian.options.layer`: `check` says which
    variable, or which sources file, holds the value, in the words the daemons use."""
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", "/Users/you/Notes")
    monkeypatch.setenv("KB_OBSIDIAN_LAYER", "!!!")
    assert main(["check"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("kb config: source.obsidian.options.layer: ") and "!!!" not in err
    assert err.rstrip("\n").endswith("(set by KB_OBSIDIAN_LAYER)") and err.count("\n") == 1
    monkeypatch.delenv("KB_OBSIDIAN_LAYER")
    sources = tmp_path / "sources.toml"
    sources.write_text('[vault]\nenabled = true\nlayer = "!!!"\n')
    monkeypatch.setenv("KB_SOURCES_CONFIG", str(sources))
    assert main(["check"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("kb config: source.vault.options.layer: ")
    assert err.rstrip("\n").endswith(f"(set in {sources})")


def test_check_constructs_no_connector(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("built")
    monkeypatch.setattr(ObsidianAdapter, "__init__", refuse)
    assert main(["check", str(EXAMPLE)]) == 0


def test_notices_go_to_stderr(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", "/Users/you/Notes")
    assert main(["check", str(EXAMPLE)]) == 0
    assert capsys.readouterr().err.startswith(
        "kb config: note: kb.toml declares [[source]] entries")


# ---- show -------------------------------------------------------------------------------

def test_show_prints_every_leaf_with_its_provenance(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KB_MCP_PORT", "3100")
    assert main(["show", str(EXAMPLE)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"# kb.toml: {EXAMPLE.resolve()}"
    assert f'database.schema = "public"  [file:{EXAMPLE.resolve()}]' in lines
    assert "mcp.port = 3100  [env:KB_MCP_PORT]" in lines
    assert f'source.obsidian.every = "tick"  [file:{EXAMPLE.resolve()}]' in lines
    assert f'source.orders.every = "1m"  [file:{EXAMPLE.resolve()}]' in lines
    assert "source.orders.enabled = true  [default]" in lines
    assert f'database.url = "<secret:env KB_DATABASE_URL>"  [file:{EXAMPLE.resolve()}]' in lines
    # Every leaf the loader recorded, except a preference nothing set, the LLM-pass
    # switch while it is on, the migrate setting while it is `auto`, the telemetry
    # switch while it is off and the HTTP API's settings while it is off, has its line,
    # and nothing else is printed. The example sets no preference, leaves the switch on
    # and writes neither the migrate key, the telemetry one nor the [http] table (its
    # [telemetry] and [http] tables are comments).
    loaded = load_config(EXAMPLE)
    assert not loaded.config.telemetry.enabled and not loaded.config.http.enabled
    assert [line.split(" = ")[0] for line in lines[1:]] == \
        [leaf for leaf in loaded.provenance
         if not leaf.startswith(("preferences.", "http."))
         and leaf not in ("enrichment.llm_passes", "database.migrate", "telemetry.enabled")]


def test_show_names_the_variable_that_decides_a_files_path(monkeypatch, tmp_path, capsys):
    """A kb.toml with no `[files] inference` in a shell that sets KB_INFERENCE_ROUTING: the
    process loads the file the variable names, so that is what `show` reports."""
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n')
    monkeypatch.setenv("KB_INFERENCE_ROUTING", "/Users/you/conf/inference.toml")
    assert main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert 'files.inference = "/Users/you/conf/inference.toml"  [env:KB_INFERENCE_ROUTING]' in lines
    assert "files.enrichment = null  [default]" in lines
    # The legacy boot of the same shell says the same thing.
    assert main(["show"]) == 0
    assert ('files.inference = "/Users/you/conf/inference.toml"  [env:KB_INFERENCE_ROUTING]'
            in capsys.readouterr().out.splitlines())


def test_show_never_prints_a_secret_value(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://kb:hunter2-hunter2@127.0.0.1:5432/kb")
    monkeypatch.setenv("KB_INGEST_SECRET", "s3cr3t-" + "x" * 40)
    for args in (["show", str(EXAMPLE)], ["show", str(EXAMPLE), "--json"], ["show"],
                 ["show", "--json"], ["check", str(EXAMPLE)], ["check"]):
        assert main(args) == 0
        both = capsys.readouterr()
        assert "hunter2" not in both.out + both.err and "s3cr3t" not in both.out + both.err


class _TokenConnector:
    """A pull connector with one credential, typed as a secret reference, and one plain
    option."""

    class Options(BaseModel):
        token: Secret
        api_url: str = "https://example.com/api"

    def __init__(self, options):
        self.options = options

    def fetch(self):
        return iter(())


class _Login(BaseModel):
    user: str
    password: Secret


@dataclass
class _Proxy:
    host: str
    password: Secret


class _LayeredConnector:
    """A pull connector whose model reaches a secret five different ways, and three
    options that are nothing of the kind."""

    class Options(BaseModel):
        token: Secret | None = None
        login: _Login | None = None
        proxy: _Proxy | None = None
        keys: list[Secret] = []
        signing: Annotated[Secret | None, Field(alias="signing-key")] = None
        region: Annotated[str, Field(min_length=1)] = "north"
        mode: Literal["full", "delta"] = "full"
        labels: dict[str, list[str]] = {}

    def __init__(self, options):
        self.options = options

    def fetch(self):
        return iter(())


class _NoOptions:
    """A pull connector that declares no options model."""

    def fetch(self):
        return iter(())


def _one_source(connector, options, extra=""):
    """A `kb.toml` with one source named `n`, built by `connector`, with `options` as the
    body of its `[source.options]` table."""
    return (f'[database]\nschema = "public"\n[[source]]\nname = "n"\n'
            f'connector = "{connector}"\n{extra}[source.options]\n{options}')


def _shown(capsys, *args):
    """The lines `show` printed for `args`, after checking that it succeeded."""
    assert main(["show", *args]) == 0
    return capsys.readouterr().out.splitlines()


def test_a_credential_option_is_a_reference_and_no_command_prints_a_literal(tmp_path, capsys):
    """What stands between a connector's credential and the screen. Written as a reference
    it is shown as one and its variable is never read. Typed into the file, `check` turns
    it down without repeating it and `show` prints `<secret>` in its place: the
    connector's own model says the option is a secret, so the file's text is not echoed."""
    connector = f"{__name__}:_TokenConnector"
    p = tmp_path / "kb.toml"
    origin = f"[file:{p.resolve()}]"

    p.write_text(_one_source(connector, 'token = { env = "TICKETS_TOKEN" }\n'))
    assert main(["check", str(p)]) == 0
    capsys.readouterr()
    assert f'source.n.options.token = {{"env": "TICKETS_TOKEN"}}  {origin}' in _shown(capsys, str(p))

    p.write_text(_one_source(
        connector, 'token = "hunter2-hunter2"\napi_url = "https://example.com/v2"\n'))
    assert main(["check", str(p)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("kb config: source.n.options.token: ")
    assert "hunter2" not in captured.out + captured.err
    for args in ([str(p)], [str(p), "--json"]):
        assert main(["show", *args]) == 0
        captured = capsys.readouterr()
        assert "hunter2" not in captured.out + captured.err
    lines = _shown(capsys, str(p))
    assert f'source.n.options.token = "<secret>"  {origin}' in lines
    # The option beside it is not a secret, and is still shown as the file wrote it.
    assert f'source.n.options.api_url = "https://example.com/v2"  {origin}' in lines

    # From Python a literal secret is an object, and that never prints.
    loaded = load_config(env={}, overrides={"source": [{
        "name": "n", "connector": connector, "options": {"token": Secret.value("hunter2-hunter2")}}]})
    values = {leaf: value for leaf, value, _ in describe(loaded)}
    assert values["source.n.options.token"] == "<secret>"
    assert "hunter2" not in json.dumps(list(values.values()))


def test_show_withholds_the_options_of_a_connector_it_cannot_load(tmp_path, capsys):
    """With no connector to say which option is a credential, none is taken on trust: text
    is withheld, and what cannot be a pasted credential (a reference, a number, a switch)
    is still shown. The same goes for a source that is switched off, whose connector need
    not be installed on this machine."""
    options = ('token = "hunter2-hunter2"\napi_url = "https://example.com/api"\n'
               'page_size = 50\nverify = true\nkey = { env = "TICKETS_TOKEN" }\n'
               'since = 2026-01-01\n[source.options.login]\nuser = "you"\n'
               'password = "hunter2-hunter2"\n')
    p = tmp_path / "kb.toml"
    origin = f"[file:{p.resolve()}]"
    for extra in ("", "enabled = false\n"):
        p.write_text(_one_source("nope_pkg.mod:Thing", options, extra))
        for args in ([str(p)], [str(p), "--json"]):
            assert main(["show", *args]) == 0
            captured = capsys.readouterr()
            assert "hunter2" not in captured.out + captured.err
        lines = _shown(capsys, str(p))
        assert f'source.n.connector = "nope_pkg.mod:Thing"  {origin}' in lines
        assert f'source.n.options.token = "<hidden>"  {origin}' in lines
        assert f'source.n.options.api_url = "<hidden>"  {origin}' in lines
        assert f'source.n.options.since = "<hidden>"  {origin}' in lines
        assert f"source.n.options.page_size = 50  {origin}" in lines
        assert f"source.n.options.verify = true  {origin}" in lines
        assert f'source.n.options.key = {{"env": "TICKETS_TOKEN"}}  {origin}' in lines
        assert (f'source.n.options.login = {{"user": "<hidden>", "password": "<hidden>"}}  {origin}'
                in lines)


def test_show_withholds_an_option_the_connector_does_not_declare(tmp_path, capsys):
    """A credential under a mistyped key is still a credential. Only an option the
    connector's model declares, and does not type as a secret, is shown as written."""
    p = tmp_path / "kb.toml"
    origin = f"[file:{p.resolve()}]"
    p.write_text(_one_source(f"{__name__}:_TokenConnector",
                             'tokn = "hunter2-hunter2"\napi_url = "https://example.com/v2"\n'))
    lines = _shown(capsys, str(p))
    assert f'source.n.options.tokn = "<hidden>"  {origin}' in lines
    assert f'source.n.options.api_url = "https://example.com/v2"  {origin}' in lines
    # A connector that declares no options model vouches for no option at all.
    p.write_text(_one_source(f"{__name__}:_NoOptions", 'token = "hunter2-hunter2"\n'))
    assert f'source.n.options.token = "<hidden>"  {origin}' in _shown(capsys, str(p))


def test_an_option_is_a_secret_wherever_its_type_mentions_one():
    """Optional, inside a list, inside a nested model or dataclass, or under an alias: when
    the option's type can hold a `Secret`, every literal in its value is withheld and
    every reference is still shown. An option whose type holds none is shown as written,
    however the type is built."""
    def options_shown(options):
        loaded = load_config(env={}, overrides={"source": [{
            "name": "n", "connector": _LayeredConnector, "options": options}]})
        return {leaf.removeprefix("source.n.options."): value
                for leaf, value, _ in describe(loaded) if ".options." in leaf}

    typed = options_shown({
        "token": "hunter2-hunter2",
        "login": {"user": "you", "password": "hunter2-hunter2"},
        "keys": ["hunter2-hunter2", {"env": "SECOND_KEY"}, Secret.value("hunter2-hunter2")],
        "proxy": {"host": "proxy.example.com", "password": "hunter2-hunter2"},
        "signing-key": "hunter2-hunter2",
        "region": "south", "mode": "delta", "labels": {"kind": ["ticket", "open"]}})
    assert typed == {
        "token": "<secret>",
        "login": {"user": "<secret>", "password": "<secret>"},
        "keys": ["<secret>", {"env": "SECOND_KEY"}, "<secret>"],
        "proxy": {"host": "<secret>", "password": "<secret>"},
        "signing-key": "<secret>",
        "region": "south", "mode": "delta", "labels": {"kind": ["ticket", "open"]}}
    json.dumps(typed)                                   # still plain data

    referenced = options_shown({
        "token": {"env": "TICKETS_TOKEN"}, "signing": Secret.env("SIGNING_KEY"),
        "login": {"user": "you", "password": {"env": "TICKETS_PASSWORD"}}})
    assert referenced == {
        "token": {"env": "TICKETS_TOKEN"}, "signing": "<secret:env SIGNING_KEY>",
        "login": {"user": "<secret>", "password": {"env": "TICKETS_PASSWORD"}}}


def test_a_connector_that_prints_while_it_is_imported_leaves_show_json_one_object(
        tmp_path, monkeypatch, capsys):
    """`show` imports a connector to read its options model. Whatever the module writes
    to stdout on the way in is sent to stderr, so the JSON on stdout is still all there
    is."""
    (tmp_path / "chatty_connector.py").write_text(
        "from pydantic import BaseModel\n"
        "print('chatty connector loading')\n"
        "class Feed:\n"
        "    class Options(BaseModel):\n"
        "        region: str\n"
        "    def fetch(self):\n"
        "        return iter(())\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    # Out of the module cache when the test ends, and not there when it starts.
    monkeypatch.delitem(sys.modules, "chatty_connector", raising=False)
    p = tmp_path / "kb.toml"
    p.write_text(_one_source("chatty_connector:Feed", 'region = "north"\n'))
    assert main(["show", str(p), "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["values"]["source.n.options.region"]["value"] == "north"
    assert "chatty connector loading" in captured.err


def test_show_json_is_one_object(monkeypatch, tmp_path, capsys):
    assert main(["show", str(EXAMPLE), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {"path", "legacy", "notices", "values"}
    assert data["path"] == str(EXAMPLE.resolve()) and data["legacy"] is False
    assert data["notices"] == []
    assert data["values"]["mcp.port"] == {"value": 3000, "source": f"file:{EXAMPLE.resolve()}"}
    assert data["values"]["ingest.receiver.secret"]["value"] == "<secret:env KB_INGEST_SECRET>"


def test_show_json_carries_the_notices(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", "/Users/you/Notes")
    assert main(["show", str(EXAMPLE), "--json"]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)          # the notice on stderr leaves stdout one object
    assert len(data["notices"]) == 1
    assert data["notices"][0].startswith("kb.toml declares [[source]] entries")
    assert captured.err.startswith("kb config: note: kb.toml declares [[source]] entries")


def test_show_of_a_legacy_boot(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", "/Users/you/Notes")
    assert main(["show"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "# legacy boot (no kb.toml named)"
    assert 'source.obsidian.options.vault = "/Users/you/Notes"  [env:KB_OBSIDIAN_VAULT]' in lines
    assert 'database.schema = "public"  [default]' in lines

    assert main(["show", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["path"] is None and data["legacy"] is True


def test_show_prints_a_config_the_engine_would_refuse(tmp_path, capsys):
    """`show` says what was resolved, supported or not, and needs no connector to import
    to do it: it is how an operator reads a file that `check` has just turned down."""
    p = tmp_path / "kb.toml"
    p.write_text("[[source]]\nname = \"n\"\nconnector = \"nope_pkg.mod:Thing\"\n")
    assert main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert 'database.schema = "kb"  [default]' in lines
    assert f'source.n.connector = "nope_pkg.mod:Thing"  [file:{p.resolve()}]' in lines
    assert main(["check", str(p)]) == 1


def test_show_reports_an_error_as_check_does(tmp_path, capsys):
    p = tmp_path / "kb.toml"
    p.write_text("[database]\ncolour = 1\n")
    for args in (["show", str(p)], ["show", str(p), "--json"]):
        assert main(args) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith("kb config: database.colour: ") and captured.out == ""


# ---- who applies the migrations ---------------------------------------------------------

def test_show_prints_the_http_section_only_when_it_is_enabled(tmp_path, capsys):
    """Left out, or written with `enabled = false`, the `[http]` table adds nothing to
    `show`, in text or as JSON: an install that does not run the HTTP API prints what it
    printed before the section existed, whatever else the table says. Enabled, the whole
    section is printed after the telemetry switch's place and before `[files]`, with the
    secret as its reference and never a value. `check` accepts all three."""
    p = tmp_path / "kb.toml"
    base = '[database]\nschema = "public"\n'
    p.write_text(base)
    assert main(["show", str(p)]) == 0
    before = capsys.readouterr().out
    assert not [line for line in before.splitlines() if line.startswith("http.")]
    assert main(["show", str(p), "--json"]) == 0
    values_before = json.loads(capsys.readouterr().out)["values"]
    assert not [leaf for leaf in values_before if leaf.startswith("http")]

    off = ('\n[http]\nenabled = false\nhost = "0.0.0.0"\nport = 8123\n'
           'secret = { env = "ORCHARD_HTTP_SECRET" }\npool_max = 2\nmax_inflight = 3\n')
    p.write_text(base + off)
    assert main(["show", str(p)]) == 0
    assert capsys.readouterr().out == before
    assert main(["show", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["values"] == values_before
    assert main(["check", str(p)]) == 0
    capsys.readouterr()
    # The loader still records every leaf: only what `show` prints leaves them out.
    assert load_config(p, env={}).provenance["http.port"] == f"file:{p.resolve()}"

    p.write_text(base + off.replace("enabled = false", "enabled = true"))
    assert main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    origin = f"[file:{p.resolve()}]"
    section = [line for line in lines if line.startswith("http.")]
    assert section == [
        f"http.enabled = true  {origin}", f'http.host = "0.0.0.0"  {origin}',
        f"http.port = 8123  {origin}",
        f'http.secret = "<secret:env ORCHARD_HTTP_SECRET>"  {origin}',
        f"http.pool_max = 2  {origin}", f"http.max_inflight = 3  {origin}"]
    assert lines[lines.index(section[-1]) + 1].startswith("files.")
    assert [line for line in lines if not line.startswith("http.")] == before.splitlines()
    assert main(["show", str(p), "--json"]) == 0
    values = json.loads(capsys.readouterr().out)["values"]
    assert values["http.secret"]["value"] == "<secret:env ORCHARD_HTTP_SECRET>"
    assert {leaf: row for leaf, row in values.items()
            if not leaf.startswith("http.")} == values_before
    assert main(["check", str(p)]) == 0
    capsys.readouterr()

    # Enabled with nothing else written: the defaults, each marked as one.
    p.write_text(base + "\n[http]\nenabled = true\n")
    assert main(["show", str(p)]) == 0
    section = [line for line in capsys.readouterr().out.splitlines()
               if line.startswith("http.")]
    assert section == [
        f"http.enabled = true  {origin}", 'http.host = "127.0.0.1"  [default]',
        "http.port = 8050  [default]", "http.secret = null  [default]",
        "http.pool_max = 8  [default]", "http.max_inflight = 32  [default]"]


def test_show_prints_the_migrate_setting_only_when_it_is_manual(tmp_path, capsys):
    """Left out or written as `auto`, the key adds nothing to `show`, so an install that
    does not use it prints what it printed before the key existed. `manual` is one line,
    after the other `[database]` keys, and `check` accepts both."""
    p = tmp_path / "kb.toml"
    base = '[database]\nschema = "public"\n'
    p.write_text(base)
    assert main(["show", str(p)]) == 0
    before = capsys.readouterr().out
    assert "database.migrate" not in before
    p.write_text(base + 'migrate = "auto"\n')
    assert main(["show", str(p)]) == 0
    assert capsys.readouterr().out == before
    assert main(["show", str(p), "--json"]) == 0
    assert "database.migrate" not in json.loads(capsys.readouterr().out)["values"]
    assert main(["check", str(p)]) == 0
    capsys.readouterr()

    p.write_text(base + 'migrate = "manual"\n')
    assert main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    shown = f'database.migrate = "manual"  [file:{p.resolve()}]'
    assert shown in lines
    assert lines[lines.index(shown) - 1].startswith("database.mode = ")
    assert [line for line in lines if "database.migrate" not in line] == before.splitlines()
    assert main(["show", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["values"]["database.migrate"] == {
        "value": "manual", "source": f"file:{p.resolve()}"}
    assert main(["check", str(p)]) == 0
    capsys.readouterr()

    p.write_text(base + 'migrate = "sometimes"\n')
    assert main(["check", str(p)]) == 1
    assert capsys.readouterr().err.startswith("kb config: database.migrate: ")


# ---- the LLM-pass switch ----------------------------------------------------------------

def test_show_prints_the_llm_pass_switch_only_when_it_is_off(tmp_path, capsys):
    """Written as `true`, the switch adds nothing to `show`. Off, it is one line that says
    where the value came from: the file that wrote `false`, or the default of a file that
    left the key out. An install with no `kb.toml` has the passes on and prints what it
    printed before the key existed."""
    p = tmp_path / "kb.toml"
    base = '[database]\nschema = "public"\n'
    p.write_text(base + "[enrichment]\nllm_passes = true\n")
    assert main(["show", str(p)]) == 0
    before = capsys.readouterr().out
    assert "llm_passes" not in before
    assert main(["show", str(p), "--json"]) == 0
    assert "enrichment.llm_passes" not in json.loads(capsys.readouterr().out)["values"]

    p.write_text(base)
    assert main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "enrichment.llm_passes = false  [default]" in lines
    assert [line for line in lines if "llm_passes" not in line] == before.splitlines()

    assert main(["show"]) == 0                          # no kb.toml: the passes are on
    assert "llm_passes" not in capsys.readouterr().out

    p.write_text(base + "[enrichment]\nllm_passes = false\n")
    assert main(["show", str(p)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"enrichment.llm_passes = false  [file:{p.resolve()}]" in lines
    assert [line for line in lines if "llm_passes" not in line] == before.splitlines()
    assert main(["show", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["values"]["enrichment.llm_passes"] == {
        "value": False, "source": f"file:{p.resolve()}"}


@pytest.mark.parametrize("value", ["embed", "full"])
def test_check_refuses_agent_notes_as_an_unknown_key(tmp_path, capsys, value):
    """`[enrichment]` has no `agent_notes` key, so `check` refuses a file that names it
    as it refuses any unknown key."""
    p = tmp_path / "kb.toml"
    p.write_text(f'[enrichment]\nagent_notes = "{value}"\n')
    assert main(["check", str(p)]) == 1
    assert capsys.readouterr().err.startswith("kb config: enrichment.agent_notes: unknown key")


@pytest.mark.parametrize("flags", [["--prompts"], ["--prompt", "extract_entities"]])
def test_show_refuses_the_prompts_of_an_install_that_sends_none(tmp_path, capsys, flags):
    """With the switch off no prompt is sent and no enrichment file or prompt is read, so
    `show` does not read them either: it says so in one line, also when the enrichment
    file named beside the switch would not load."""
    (tmp_path / "enrichment.toml").write_text("[[pass]\nnot toml", encoding="utf-8")
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[enrichment]\nllm_passes = false\n'
                 '[files]\nenrichment = "enrichment.toml"\n')
    assert main(["show", str(p), *flags]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    refusals = [line for line in captured.err.splitlines() if ": note: " not in line]
    assert refusals == ["kb config: enrichment.llm_passes: is false, so this install sends "
                        "no prompt and there is none to show"]


def test_check_passes_the_switch_and_says_an_enrichment_file_beside_it_is_not_read(
        tmp_path, capsys):
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[enrichment]\nllm_passes = false\n')
    assert main(["check", str(p)]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"ok: {p.resolve()}" and captured.err == ""

    # The file need not exist: it is never opened.
    p.write_text('[database]\nschema = "public"\n[enrichment]\nllm_passes = false\n'
                 '[files]\nenrichment = "enrichment.toml"\n')
    assert main(["check", str(p)]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"ok: {p.resolve()}"
    assert captured.err.splitlines() == [
        "kb config: note: [files] enrichment is not read: "
        "[enrichment] llm_passes = false runs no LLM pass"]


# ---- describe ---------------------------------------------------------------------------

def test_describe_gives_each_leaf_in_model_order_as_plain_data():
    loaded = load_config(env={"KB_INGEST_PORT": "8031"}, overrides={
        "database": {"schema": "public"},
        "sources": [{"name": "orders", "connector": RecordDecoder, "every": "90s",
                     "options": {"region": "north"}},
                    {"name": "regional", "connector": _LayeredConnector,
                     "options": {"region": "north"}}]})
    rows = describe(loaded)
    assert [leaf for leaf, _, _ in rows] == \
        [leaf for leaf in loaded.provenance
         if not leaf.startswith(("preferences.", "http."))
         and leaf not in ("enrichment.llm_passes", "database.migrate", "telemetry.enabled")]
    by_leaf = {leaf: (value, origin) for leaf, value, origin in rows}
    assert by_leaf["database.url"] == ("<secret:env KB_DATABASE_URL>", "default")
    assert by_leaf["database.schema"] == ("public", "code")
    # A class is written the way a file would name it, and a duration the way a file spells it.
    assert by_leaf["source.orders.connector"] == (
        "kb_core.connectors.record:RecordDecoder", "code")
    assert by_leaf["source.orders.every"] == ("90s", "code")
    assert by_leaf["source.orders.prune"] == (None, "default")
    # An option is given as it was written when the connector's own model declares it,
    # which the webhook decoder's does not.
    assert by_leaf["source.regional.options.region"] == ("north", "code")
    assert by_leaf["source.orders.options.region"] == ("<hidden>", "code")
    assert by_leaf["ingest.receiver.port"] == (8031, "env:KB_INGEST_PORT")
    assert by_leaf["ingest.receiver.secret"] == ("<secret:env KB_INGEST_SECRET>", "default")
    json.dumps([value for _, value, _ in rows])        # every value is plain data


# ---- under another command's name -------------------------------------------------------

def test_the_usage_text_names_the_program_it_was_given(capsys):
    """The `kb` command runs these two commands as `kb config`, and a usage text that
    named the module instead would tell its reader to type something else."""
    for given, expected in (({"prog": "kb config"}, "usage: kb config"),
                            ({}, "usage: python -m kb_core.config")):
        with pytest.raises(SystemExit) as stop:
            main(["--help"], **given)
        assert stop.value.code == 0
        assert capsys.readouterr().out.startswith(expected)


# ---- as a command -----------------------------------------------------------------------

def test_the_module_runs_as_a_command(tmp_path):
    env = {k: v for k, v in os.environ.items()
           if k not in ("KB_CONFIG", "KB_TENANT", *LEGACY_SOURCE_VARIABLES)}
    r = subprocess.run([sys.executable, "-m", "kb_core.config", "check", str(EXAMPLE)],
                       cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == f"ok: {EXAMPLE.resolve()}"
