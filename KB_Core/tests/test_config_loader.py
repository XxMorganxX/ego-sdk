"""The config loader: which input a process reads (a named `kb.toml`, or today's
`sources.toml` and environment), how the layers stack, and that every resolved value says
where it came from.

Every test passes its own `env` mapping, so the developer's shell never takes part, and
runs in an empty working directory, so no `sources.toml` or `kb.toml` lying around does
either."""
from datetime import timedelta
from pathlib import Path

import pytest

from kb_core.config import (
    CONFIG_ENV,
    ConfigError,
    Database,
    EngineConfig,
    LoadedConfig,
    Secret,
    Source,
    command_config_path,
    config_path,
    database_target,
    load_config,
    require_supported,
)

FULL = """\
[database]
url = { env = "APP_DB_URL" }
schema = "public"
[[source]]
name = "tickets"
connector = "my_app.kb:Tickets"
every = "5m"
enrich = false
[source.options]
api_url = "https://example.com/api"
[ingest]
tick = "7s"
[mcp]
transport = "http"
port = 3999
[files]
inference = "routing/inference.toml"
"""

IGNORED_SOURCES_NOTICE = (
    "kb.toml declares [[source]] entries; the engine's sources come from them and the "
    "legacy source inputs are ignored "
    "(sources.toml, KB_SOURCES_CONFIG, KB_OBSIDIAN_VAULT, KB_OBSIDIAN_LAYER, "
    "KB_OBSIDIAN_STAMP, KB_VAULT_LAYER)")


@pytest.fixture(autouse=True)
def _empty_working_directory(tmp_path, monkeypatch):
    """A legacy boot looks for `./sources.toml`. The package directory the suite runs from
    has one, so every test starts somewhere that does not."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)


def _write(tmp_path, text):
    path = tmp_path / "kb.toml"
    path.write_text(text)
    return path


def test_no_config_named_means_no_lookup_in_the_working_directory(tmp_path, monkeypatch):
    _write(tmp_path, "[mcp]\nport = 1\n")
    monkeypatch.chdir(tmp_path)
    got = load_config(env={})
    assert got.legacy and got.path is None and got.config.mcp.port == 3000
    assert config_path({}) is None


def test_kb_config_names_the_file(tmp_path):
    p = _write(tmp_path, FULL)
    got = load_config(env={"KB_CONFIG": str(p)})
    assert not got.legacy and got.path == p.resolve()
    c = got.config
    assert c.database.url == Secret.env("APP_DB_URL") and c.database.schema_name == "public"
    assert [(s.name, s.connector, s.every, s.enrich, s.options) for s in c.sources] == [
        ("tickets", "my_app.kb:Tickets", timedelta(minutes=5), False,
         {"api_url": "https://example.com/api"})]
    assert c.ingest.tick == 7.0 and c.ingest.receiver.enabled is False   # off unless configured
    assert (c.mcp.transport, c.mcp.port) == ("http", 3999)
    assert c.files.inference == str((tmp_path / "routing" / "inference.toml").resolve())


def test_config_path_reads_kb_config_and_nothing_else():
    assert CONFIG_ENV == "KB_CONFIG"
    assert config_path({"KB_CONFIG": " conf/kb.toml "}).as_posix() == "conf/kb.toml"   # as named
    for unset in ({}, {"KB_CONFIG": ""}, {"KB_CONFIG": "   "}):
        assert config_path(unset) is None


def test_an_explicit_path_beats_kb_config(tmp_path):
    a = _write(tmp_path, "[mcp]\nport = 1111\n")
    b = tmp_path / "other.toml"
    b.write_text("[mcp]\nport = 2222\n")
    assert load_config(b, env={"KB_CONFIG": str(a)}).config.mcp.port == 2222
    assert load_config(str(b), env={"KB_CONFIG": str(a)}).path == b.resolve()


def test_kb_config_is_ignored_under_a_tenant_process(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                              # no sources.toml in this directory
    p = _write(tmp_path, FULL)
    got = load_config(env={"KB_CONFIG": str(p), "KB_TENANT": "alice"})
    assert got.legacy and got.config.sources == ()
    assert got.notices == (
        "KB_CONFIG is ignored under KB_TENANT=alice: a tenant process never reads kb.toml",)
    assert config_path({"KB_CONFIG": str(p), "KB_TENANT": "alice"}) is None
    for owner in ("owner", "", "   "):                       # the rule load_policy applies
        assert not load_config(env={"KB_CONFIG": str(p), "KB_TENANT": owner}).legacy
    with pytest.raises(ConfigError) as e:
        load_config(p, env={"KB_TENANT": "alice"})
    assert e.value.field == "config" and "alice" in e.value.message
    # A tenant process that was never pointed at a kb.toml has nothing to be told.
    assert load_config(env={"KB_TENANT": "alice"}).notices == ()


def test_the_tenant_process_rule_has_a_public_name(monkeypatch):
    """A command that starts the owner's services asks the question the loader asks, and
    gets the loader's answer: the slug, or None for the owner."""
    import kb_core.config
    from kb_core.policy import _tenant_process

    assert "tenant_process" in kb_core.config.__all__
    for value, slug in (("alice", "alice"), (" alice ", "alice"), ("owner", None),
                        ("", None), ("   ", None)):
        env = {"KB_TENANT": value}
        assert kb_core.config.tenant_process(env) == slug == _tenant_process(env)
    assert kb_core.config.tenant_process({}) is None
    # With no mapping given it reads the process's own environment.
    monkeypatch.setenv("KB_TENANT", "alice")
    assert kb_core.config.tenant_process() == "alice"


def test_the_kb_command_default_config(tmp_path, monkeypatch):
    """The `kb` command, and nothing else, takes `./kb.toml` when no file was named: a path
    given to it wins, a `KB_CONFIG` that names something is left for the loader to read,
    and a tenant process never looks. The loader itself still never looks in the working
    directory."""
    monkeypatch.chdir(tmp_path)
    assert command_config_path(env={}) is None               # nothing lying here
    _write(tmp_path, "[mcp]\nport = 1\n")
    assert command_config_path(env={}) == Path("kb.toml")
    assert command_config_path(
        "other.toml", env={"KB_CONFIG": "x.toml", "KB_TENANT": "alice"}) == Path("other.toml")
    assert command_config_path(env={"KB_CONFIG": "x.toml"}) is None
    assert command_config_path(env={"KB_CONFIG": "  "}) == Path("kb.toml")
    assert command_config_path(env={"KB_TENANT": "alice"}) is None
    assert load_config(env={}).path is None


def test_listed_variables_override_the_file_and_code_overrides_both(tmp_path):
    p = _write(tmp_path, FULL)
    env = {"KB_DATABASE_URL": "postgresql://x", "KB_MCP_PORT": "3100", "KB_TICK_SECONDS": "3",
           "KB_INGEST_RECEIVER": "1", "KB_INGEST_PORT": "9001",
           "KB_INFERENCE_ROUTING": "/elsewhere.toml"}
    got = load_config(p, env=env, overrides={"mcp": {"port": 4242}})
    c = got.config
    assert c.database.url == Secret.env("KB_DATABASE_URL") and c.ingest.tick == 3.0
    assert c.ingest.receiver.enabled is True and c.ingest.receiver.port == 9001
    assert c.mcp.port == 4242
    # [files]: the file wins over its variable.
    assert c.files.inference == str((tmp_path / "routing" / "inference.toml").resolve())
    pr = got.provenance
    assert pr["database.url"] == "env:KB_DATABASE_URL" and pr["mcp.port"] == "code"
    assert pr["mcp.transport"] == f"file:{p.resolve()}" and pr["mcp.host"] == "default"
    assert pr["ingest.receiver.port"] == "env:KB_INGEST_PORT"
    assert pr["source.tickets.options.api_url"] == f"file:{p.resolve()}"
    assert pr["source.tickets.enabled"] == "default"


def test_present_but_empty_variables_still_override(tmp_path):
    p = _write(tmp_path, "[ingest]\nreceiver = { enabled = false }\n[mcp]\nhost = \"localhost\"\n")
    c = load_config(p, env={"KB_INGEST_RECEIVER": "", "KB_MCP_HOST": ""}).config
    assert c.ingest.receiver.enabled is True and c.mcp.host == "127.0.0.1"


def test_a_variable_that_is_absent_leaves_the_file_s_value_alone(tmp_path):
    p = _write(tmp_path, "[ingest]\ntick = \"7s\"\nreceiver = { enabled = true, port = 9100 }\n")
    got = load_config(p, env={})
    r = got.config.ingest.receiver
    assert (got.config.ingest.tick, r.enabled, r.port) == (7.0, True, 9100)
    assert r.secret == Secret.env("KB_INGEST_SECRET")
    assert got.provenance["ingest.receiver.enabled"] == f"file:{p.resolve()}"
    assert got.provenance["ingest.receiver.secret"] == "default"


def test_a_files_variable_decides_a_key_the_file_leaves_out_and_says_so(tmp_path):
    """The loaders behind the engine read these variables, so with the key absent from the
    file the variable is the path in force. The resolved config has to say that: reporting
    the key as unset while a variable decides the file is a wrong answer about the
    install. The value is carried as written, relative paths and the empty string too."""
    p = _write(tmp_path, '[files]\npolicy = "policy.toml"\n')
    env = {"KB_POLICY_CONFIG": "/elsewhere/policy.toml",
           "KB_INFERENCE_ROUTING": "conf/routing.toml", "KB_ENRICHMENT_CONFIG": ""}
    got = load_config(p, env=env)
    files, pr = got.config.files, got.provenance
    assert files.policy == str((tmp_path / "policy.toml").resolve())      # the file's key wins
    assert pr["files.policy"] == f"file:{p.resolve()}"
    assert files.inference == "conf/routing.toml"
    assert pr["files.inference"] == "env:KB_INFERENCE_ROUTING"
    assert files.enrichment == "" and pr["files.enrichment"] == "env:KB_ENRICHMENT_CONFIG"
    # The same environment with no kb.toml resolves the two variable-set paths identically.
    legacy = load_config(env=env)
    assert legacy.config.files.inference == "conf/routing.toml"
    assert legacy.config.files.enrichment == ""
    assert legacy.provenance["files.inference"] == pr["files.inference"]
    # Absent from both, the key is unset and the shipped default applies.
    bare = load_config(p, env={})
    assert bare.config.files.inference is None
    assert bare.provenance["files.inference"] == "default"
    # Code still outranks the variable.
    coded = load_config(p, env=env, overrides={"files": {"inference": "/code.toml"}})
    assert coded.config.files.inference == "/code.toml"
    assert coded.provenance["files.inference"] == "code"


def test_every_leaf_has_provenance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for got in (load_config(env={"KB_OBSIDIAN_VAULT": "/v"}),
                load_config(_write(tmp_path, FULL), env={})):
        leaves = set(got.provenance)
        assert {"database.url", "database.schema", "database.mode", "ingest.tick",
                "ingest.receiver.enabled", "ingest.receiver.host", "ingest.receiver.port",
                "ingest.receiver.secret", "mcp.transport", "mcp.host", "mcp.port",
                "embedding.enabled", "files.policy", "files.inference",
                "files.enrichment"} <= leaves
        assert got.config.sources
        for s in got.config.sources:
            assert {f"source.{s.name}.{k}"
                    for k in ("connector", "every", "enrich", "enabled", "prune")} <= leaves
            assert {f"source.{s.name}.options.{k}" for k in s.options} <= leaves
        assert all(v == "default" or v == "code" or v.startswith(("file:", "env:"))
                   for v in got.provenance.values())


def test_provenance_is_in_model_order_and_read_only(tmp_path):
    got = load_config(_write(tmp_path, FULL), env={})
    assert list(got.provenance) == [
        "database.url", "database.schema", "database.mode", "database.migrate",
        "source.tickets.connector", "source.tickets.every", "source.tickets.enrich",
        "source.tickets.enabled", "source.tickets.prune", "source.tickets.options.api_url",
        "ingest.tick", "ingest.receiver.enabled", "ingest.receiver.host",
        "ingest.receiver.port", "ingest.receiver.secret",
        "mcp.transport", "mcp.host", "mcp.port", "embedding.enabled",
        "enrichment.llm_passes", "telemetry.enabled",
        "http.enabled", "http.host", "http.port", "http.secret", "http.pool_max",
        "http.max_inflight",
        "files.policy", "files.inference", "files.enrichment",
        "preferences.domain", "preferences.entities.categories",
        "preferences.entities.prioritize", "preferences.entities.deprioritize",
        "preferences.entities.examples.durable", "preferences.entities.examples.local",
        "preferences.entities.examples.not_durable", "preferences.descriptions.max_chars",
        "preferences.descriptions.lead_with", "preferences.concepts.name_max_words",
        "preferences.concepts.description_sentences", "preferences.concepts.emphasize",
        "preferences.documents.kinds"]
    with pytest.raises(TypeError):
        got.provenance["mcp.port"] = "code"


def test_legacy_boot_provenance_names_the_sources_file_and_the_variables(tmp_path):
    f = tmp_path / "sources.toml"
    f.write_text("[obsidian]\nperiod_seconds = 0\nlayer = \"Notes\"\n")
    got = load_config(env={"KB_SOURCES_CONFIG": str(f), "KB_OBSIDIAN_VAULT": "/v"})
    pr = got.provenance
    assert pr["source.obsidian.every"] == f"file:{f}"
    assert pr["source.obsidian.options.layer"] == f"file:{f}"
    assert pr["source.obsidian.options.vault"] == "env:KB_OBSIDIAN_VAULT"
    assert pr["source.obsidian.options.stamp"] == "default"
    assert got.config.database.schema_name == "public"
    assert got.config.ingest.receiver.enabled is True
    assert got.config.sources[0].every == timedelta(0)


def test_sources_in_kb_toml_replace_the_legacy_inputs_with_one_notice(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _write(tmp_path, FULL)
    got = load_config(p, env={"KB_OBSIDIAN_VAULT": "/v"})
    assert [s.name for s in got.config.sources] == ["tickets"]
    assert got.notices == (IGNORED_SOURCES_NOTICE,)
    assert load_config(p, env={}).notices == ()              # nothing to ignore, nothing said
    assert load_config(p, env={"KB_OBSIDIAN_VAULT": ""}).notices == ()   # empty means unset
    assert load_config(p, env={"KB_VAULT_LAYER": ""}).notices == (IGNORED_SOURCES_NOTICE,)
    (tmp_path / "sources.toml").write_text("[webhook]\nenabled = true\n")
    got = load_config(p, env={})                             # a sources.toml beside the process
    assert [s.name for s in got.config.sources] == ["tickets"]
    assert got.notices == (IGNORED_SOURCES_NOTICE,)


def test_kb_toml_without_sources_keeps_the_legacy_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _write(tmp_path, "[mcp]\nport = 3999\n")
    got = load_config(p, env={"KB_OBSIDIAN_VAULT": "/v"})
    assert [s.name for s in got.config.sources] == ["obsidian"] and got.notices == ()
    assert got.provenance["source.obsidian.options.vault"] == "env:KB_OBSIDIAN_VAULT"


def test_loaded_config_says_where_its_sources_came_from(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    declared = tmp_path / "kb.toml"
    declared.write_text('[database]\nschema = "public"\n[[source]]\nname = "orders"\n'
                        'connector = "kb_core.connectors:RecordDecoder"\n')
    bare = tmp_path / "bare.toml"
    bare.write_text('[database]\nschema = "public"\n')
    code = {"source": [{"name": "orders", "connector": "kb_core.connectors:RecordDecoder"}]}
    assert load_config(env={}).source_origin == "legacy"
    assert load_config(bare, env={"KB_OBSIDIAN_VAULT": "/v"}).source_origin == "legacy"
    assert load_config(declared, env={}).source_origin == "file"
    assert load_config(env={}, overrides=code).source_origin == "code"
    assert load_config(declared, env={}, overrides=code).source_origin == "code"


def test_a_source_list_passed_in_code_replaces_the_whole_list(tmp_path):
    p = _write(tmp_path, FULL)
    mine = Source(name="mine", connector="my_app.kb:Mine", every="tick")
    got = load_config(p, env={}, overrides={"source": [mine]})
    assert got.config.sources == (mine,)
    assert got.provenance["source.mine.every"] == "code"
    assert got.provenance["source.mine.enrich"] == "default"
    assert not any(leaf.startswith("source.tickets.") for leaf in got.provenance)
    # The Python spelling of the same key is the same key.
    assert load_config(p, env={}, overrides={"sources": [mine]}).config.sources == (mine,)


def test_embedding_enabled_comes_from_kb_toml_and_says_so(tmp_path):
    p = _write(tmp_path, "[embedding]\nenabled = false\n")
    got = load_config(p, env={"KB_EMBED_ENABLED": "1"})
    assert got.config.embedding.enabled is False
    assert got.provenance["embedding.enabled"] == f"file:{p.resolve()}"
    assert got.notices == (
        "KB_EMBED_ENABLED is ignored in a kb.toml boot; [embedding] enabled = false applies",)
    assert load_config(p, env={"KB_EMBED_ENABLED": "0"}).notices == ()   # they agree
    # A legacy boot still reads the variable.
    assert load_config(env={"KB_EMBED_ENABLED": "no"}).config.embedding.enabled is False


def test_embedding_is_off_in_a_kb_toml_that_leaves_it_out_and_on_in_a_boot_without_one(
        tmp_path):
    """The two defaults. A `kb.toml` that does not mention `[embedding]` has no embedder,
    and says where the value came from; a variable that says otherwise is ignored with a
    notice, as it is when the file writes the key. An install with no `kb.toml` and no
    `KB_EMBED_ENABLED` embeds, as it did before the file's default changed."""
    p = _write(tmp_path, "")
    got = load_config(p, env={})
    assert got.config.embedding.enabled is False
    assert got.provenance["embedding.enabled"] == "default" and got.notices == ()
    assert load_config(p, env={"KB_EMBED_ENABLED": "1"}).notices == (
        "KB_EMBED_ENABLED is ignored in a kb.toml boot; [embedding] enabled = false applies",)
    on = load_config(_write(tmp_path, "[embedding]\nenabled = true\n"), env={})
    assert on.config.embedding.enabled is True

    legacy = load_config(env={})
    assert legacy.legacy and legacy.config.embedding.enabled is True
    assert legacy.provenance["embedding.enabled"] == "default"


def test_migrate_comes_from_kb_toml_and_only_from_there(tmp_path):
    """`[database] migrate` is a key of the file and nothing else. No variable sets it, so
    an install with no `kb.toml` is always `auto`, with the model's default and the
    provenance every newer key gets there; and a file that leaves it out is `auto` too."""
    p = _write(tmp_path, '[database]\nmigrate = "manual"\n')
    got = load_config(p, env={})
    assert got.config.database.migrate == "manual"
    assert got.provenance["database.migrate"] == f"file:{p.resolve()}"
    assert got.notices == ()

    left_out = load_config(_write(tmp_path, "[mcp]\nport = 3999\n"), env={})
    assert left_out.config.database.migrate == "auto"
    assert left_out.provenance["database.migrate"] == "default"

    legacy = load_config(env={"KB_DATABASE_URL": "postgresql://kb@db.example.com/kb",
                              "KB_MIGRATE": "manual", "KB_DATABASE_MIGRATE": "manual"})
    assert legacy.config.database.migrate == "auto"
    assert legacy.provenance["database.migrate"] == "default"
    assert legacy.notices == ()

    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, '[database]\nmigrate = "never"\n'), env={})
    assert e.value.field == "database.migrate"
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, "[database]\nmigrate = false\n"), env={})
    assert e.value.field == "database.migrate"


ENRICHMENT_NOT_READ_NOTICE = (
    "[files] enrichment is not read: [enrichment] llm_passes = false runs no LLM pass")


def test_llm_passes_comes_from_kb_toml_and_only_from_there(tmp_path):
    """The switch is a key of the file and nothing else: no variable sets it. A file that
    leaves it out is off by default, and a legacy boot, which has no file to write it in,
    always runs the passes: on is the old readers' default there, recorded as a default."""
    p = _write(tmp_path, "[enrichment]\nllm_passes = false\n")
    got = load_config(p, env={})
    assert got.config.enrichment.llm_passes is False
    assert got.provenance["enrichment.llm_passes"] == f"file:{p.resolve()}"
    assert got.notices == ()

    p = _write(tmp_path, "[enrichment]\nllm_passes = true\n")
    on = load_config(p, env={})
    assert on.config.enrichment.llm_passes is True
    assert on.provenance["enrichment.llm_passes"] == f"file:{p.resolve()}"

    left_out = load_config(_write(tmp_path, "[mcp]\nport = 3999\n"), env={})
    assert left_out.config.enrichment.llm_passes is False
    assert left_out.provenance["enrichment.llm_passes"] == "default"

    # No variable reaches it in either boot, the ones that name other files included.
    assert load_config(_write(tmp_path, "[mcp]\nport = 3999\n"), env={
        "KB_INFERENCE_ROUTING": "/srv/kb/inference.toml"}).config.enrichment.llm_passes is False
    assert load_config(env={}).config.enrichment.llm_passes is True
    # Code can still turn a legacy boot's passes off, and the provenance says who did.
    coded = load_config(env={}, overrides={"enrichment": {"llm_passes": False}})
    assert coded.config.enrichment.llm_passes is False
    assert coded.provenance["enrichment.llm_passes"] == "code"

    legacy = load_config(env={"KB_ENRICHMENT_CONFIG": "/srv/kb/enrichment.toml"})
    assert legacy.config.enrichment.llm_passes is True
    assert legacy.provenance["enrichment.llm_passes"] == "default"
    assert legacy.notices == ()

    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, "[enrichment]\nllm_passes = \"false\"\n"), env={})
    assert e.value.field == "enrichment.llm_passes"
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, "[enrichment]\nfile = \"x.toml\"\n"), env={})
    assert e.value.field == "enrichment.file" and e.value.message == "unknown key"


@pytest.mark.parametrize("value", ["embed", "full"])
def test_agent_notes_is_refused_as_an_unknown_enrichment_key(tmp_path, value):
    """`[enrichment]` holds only the LLM-pass switch: a note an agent writes is analysed
    like any other note, so a file that names `agent_notes` is refused like any other
    unknown key, whatever value it gives, and no provenance records the leaf."""
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, f'[enrichment]\nagent_notes = "{value}"\n'), env={})
    assert e.value.field == "enrichment.agent_notes" and e.value.message == "unknown key"
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, '[enrichment]\nllm_passes = false\n'
                                     f'agent_notes = "{value}"\n'), env={})
    assert e.value.field == "enrichment.agent_notes" and e.value.message == "unknown key"
    assert "enrichment.agent_notes" not in load_config(env={}).provenance


def test_an_enrichment_file_beside_the_switch_off_is_allowed_and_said_to_be_unread(tmp_path):
    """`[files] enrichment` together with `llm_passes = false` loads: the path is carried
    and never read, and the loader says so once. Whether the file or its variable named
    the path makes no difference."""
    p = _write(tmp_path, '[enrichment]\nllm_passes = false\n[files]\n'
                         'enrichment = "missing/enrichment.toml"\n')
    got = load_config(p, env={})
    assert got.config.files.enrichment == str(tmp_path / "missing" / "enrichment.toml")
    assert got.notices == (ENRICHMENT_NOT_READ_NOTICE,)

    bare = _write(tmp_path, "[enrichment]\nllm_passes = false\n")
    by_variable = load_config(bare, env={"KB_ENRICHMENT_CONFIG": "/srv/kb/enrichment.toml"})
    assert by_variable.notices == (ENRICHMENT_NOT_READ_NOTICE,)
    # With the switch on, the same path is read as ever and nothing is said.
    on = _write(tmp_path, '[enrichment]\nllm_passes = true\n'
                          '[files]\nenrichment = "enrichment.toml"\n')
    assert load_config(on, env={}).notices == ()
    # Left out, the switch is off, so a file that names an enrichment file and nothing
    # else is told the same thing: the path is carried and not read.
    left_out = _write(tmp_path, '[files]\nenrichment = "enrichment.toml"\n')
    assert load_config(left_out, env={}).notices == (ENRICHMENT_NOT_READ_NOTICE,)


@pytest.mark.parametrize("text,field", [
    ("[database]\ncolour = 1\n", "database.colour"),
    ("[[source]]\nname = \"a\"\nconnector = \"m:C\"\nevery = \"soon\"\n", "source.0.every"),
    ("[mcp]\nport = \"3000\"\n", "mcp.port"),
    ("[tenants]\n", "tenants"),
    ("[database]\nurl = \"postgresql://kb:pw@h/db\"\n", "database.url"),
    # The Python spellings are not a file's: each is named as it was written.
    ("[[sources]]\nname = \"a\"\nconnector = \"m:C\"\n", "sources"),
    ("[database]\nschema_name = \"public\"\n", "database.schema_name")])
def test_errors_name_the_field(tmp_path, text, field):
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, text), env={})
    assert e.value.field == field


def test_a_file_is_held_to_the_file_spelling(tmp_path):
    """`[[sources]]` used to be reported as `source: unknown key`, naming the right key as
    the wrong one, and `schema_name` was accepted and then shown as a default. Both now
    say what was written and what to write. A program still uses the Python names."""
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, '[[sources]]\nname = "a"\nconnector = "m:C"\n'),
                    env={"KB_OBSIDIAN_VAULT": "/v"})
    assert str(e.value) == "sources: unknown key; write each source as a [[source]] table"
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, '[database]\nschema_name = "public"\n'), env={})
    assert e.value.field == "database.schema_name" and "schema" in e.value.message
    got = load_config(_write(tmp_path, '[database]\nschema = "public"\n'), env={},
                      overrides={"database": {"schema_name": "kb"},
                                 "sources": [{"name": "a", "connector": "m:C"}]})
    assert got.config.database.schema_name == "kb"
    assert got.provenance["database.schema"] == "code"
    assert [s.name for s in got.config.sources] == ["a"]


def test_a_mistake_in_the_file_is_reported_even_when_a_variable_covers_it(tmp_path):
    """Otherwise the file looks valid for as long as the variable happens to be set."""
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, "[mcp]\nport = \"3000\"\n"), env={"KB_MCP_PORT": "3100"})
    assert e.value.field == "mcp.port" and "KB_MCP_PORT" not in e.value.message


def test_a_bad_variable_names_the_variable(tmp_path):
    for env, field, name in (({"KB_TICK_SECONDS": "abc"}, "ingest.tick", "KB_TICK_SECONDS"),
                             ({"KB_MCP_PORT": "x"}, "mcp.port", "KB_MCP_PORT"),
                             ({"KB_MCP_PORT": "70000"}, "mcp.port", "KB_MCP_PORT"),
                             ({"KB_MCP_TRANSPORT": "websocket"}, "mcp.transport",
                              "KB_MCP_TRANSPORT")):
        for path in (None, _write(tmp_path, "[mcp]\nport = 3999\n")):   # either boot
            with pytest.raises(ConfigError) as e:
                load_config(path, env=env)
            assert e.value.field == field and name in e.value.message


def test_missing_or_broken_file(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(env={"KB_CONFIG": str(tmp_path / "none.toml")})
    assert e.value.field == "config" and "KB_CONFIG" in e.value.message
    assert "none.toml" in e.value.message
    with pytest.raises(ConfigError) as e:
        load_config(tmp_path / "none.toml", env={})
    assert e.value.field == "config" and "KB_CONFIG" not in e.value.message
    with pytest.raises(ConfigError) as e:
        load_config(_write(tmp_path, "[mcp\n"), env={})
    assert e.value.field == "config" and "TOML" in e.value.message


def test_load_config_prints_nothing(tmp_path, never_logged):
    load_config(_write(tmp_path, FULL), env={"KB_OBSIDIAN_VAULT": "/v"})
    # Nothing on either stream, and nothing logged in its place.
    assert [record for record in never_logged() if record.name.startswith("kb_core")] == []


def test_a_rejected_secret_is_never_echoed(tmp_path):
    p = _write(tmp_path, '[database]\nurl = "postgresql://kb:hunter2-hunter2@h/db"\n')
    with pytest.raises(ConfigError) as e:
        load_config(p, env={})
    assert e.value.field == "database.url"
    assert "hunter2" not in str(e.value) and "hunter2" not in repr(e.value)
    # Nothing attached either: the original validation error holds the rejected input.
    assert e.value.__cause__ is None and e.value.__context__ is None


def test_a_secret_pasted_into_a_variable_or_passed_in_code_is_never_echoed(tmp_path):
    for kwargs in ({"env": {"KB_MCP_PORT": "postgresql://kb:hunter2-hunter2@h/db"}},
                   {"env": {}, "overrides": {"mcp": {"port": "hunter2-hunter2"}}},
                   {"env": {}, "overrides": {"database": {"url": "hunter2-hunter2"}}}):
        for path in (None, _write(tmp_path, "[mcp]\nport = 3999\n")):
            with pytest.raises(ConfigError) as e:
                load_config(path, **kwargs)
            assert "hunter2" not in str(e.value) and "hunter2" not in repr(e.value)
            assert e.value.__cause__ is None and e.value.__context__ is None


def test_require_supported_refuses_only_the_schemas_postgres_reserves(tmp_path):
    for db in (Database(), Database(schema="public"), Database(schema="public", mode="integrated"),
               Database(schema="app_kb", mode="integrated")):
        require_supported(EngineConfig(database=db))
    messages = set()
    for name in ("information_schema", "pg_catalog", "pg_temp_3"):
        with pytest.raises(ConfigError) as e:
            require_supported(EngineConfig(database=Database(schema=name)))
        assert e.value.field == "database.schema" and "reserved" in e.value.message
        messages.add(e.value.message)
    assert len(messages) == 1                    # one fixed text: the rejected name is never repeated
    # Loading alone never refuses, not even a name the engine will not open with.
    load_config(_write(tmp_path, '[database]\nschema = "pg_catalog"\n'), env={})
    require_supported(load_config(env={}).config)                    # a legacy boot is always public


def test_database_target_follows_a_kb_toml_that_names_another_schema(tmp_path):
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nmode = "integrated"\n')
    assert database_target({"KB_CONFIG": str(p)}) == ("kb", "integrated")


def test_loaded_config_is_a_plain_frozen_record():
    loaded = LoadedConfig(config=EngineConfig(), provenance={}, notices=(), path=None)
    assert loaded.legacy
    with pytest.raises(AttributeError):
        loaded.path = "x"


def test_database_target_is_public_when_no_kb_toml_is_named(tmp_path):
    assert database_target({}) == ("public", "managed")
    assert database_target({"KB_DATABASE_URL": "postgresql://x", "KB_TENANT": "alice",
                            "KB_CONFIG": str(tmp_path / "absent.toml")}) == ("public", "managed")


def test_database_target_reads_the_named_kb_toml(tmp_path):
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n')
    assert database_target({"KB_CONFIG": str(p)}) == ("public", "managed")
    p.write_text("[database]\ncolour = 1\n")
    with pytest.raises(ConfigError) as e:
        database_target({"KB_CONFIG": str(p)})
    assert e.value.field == "database.colour"
