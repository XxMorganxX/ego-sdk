"""The typed config models: what a `kb.toml` (or an `EngineConfig` built in Python) may
say, what it may not, and that a secret never reaches any rendering of the config.

Pure: nothing here touches a database, the environment or the filesystem."""
from datetime import timedelta

import pytest
from pydantic import ValidationError

from kb_core.config import (
    RESERVED_SOURCE_NAMES,
    Database,
    Embedding,
    EngineConfig,
    Enrichment,
    Ingest,
    Mcp,
    Secret,
    Source,
    config_error,
    format_duration,
    parse_duration,
)


def test_secret_value_never_appears_in_any_rendering():
    s = Secret.value("hunter2-hunter2")
    cfg = EngineConfig(database=Database(url=s))
    for text in (repr(s), str(s), f"{s}", repr(cfg), str(cfg.model_dump()), cfg.model_dump_json()):
        assert "hunter2" not in text
    assert str(s) == "<secret>" and str(Secret.env("KB_DATABASE_URL")) == "<secret:env KB_DATABASE_URL>"


def test_secret_resolves_from_the_mapping_it_is_given():
    s = Secret.env("X_URL")
    assert s.resolve({"X_URL": "postgresql://a"}) == "postgresql://a" and s.resolve({}) is None
    with pytest.raises(KeyError, match="X_URL"):
        s.require({})
    assert Secret.value("v").require({}) == "v" and s.env_name == "X_URL"


def test_a_secret_in_a_file_is_an_env_reference_only():
    assert Database.model_validate({"url": {"env": "DB"}}).url == Secret.env("DB")
    for bad in ("postgresql://kb:pw@h/db", {"value": "x"}, {"env": "A", "extra": 1}, {"env": ""}):
        with pytest.raises(ValidationError):
            Database.model_validate({"url": bad})


def test_unknown_keys_are_rejected_at_every_level():
    for data, field in (({"colour": 1}, "colour"),
                        ({"database": {"colour": 1}}, "database.colour"),
                        ({"ingest": {"receiver": {"colour": 1}}}, "ingest.receiver.colour"),
                        ({"source": [{"name": "a", "connector": "m:C", "colour": 1}]}, "source.0.colour")):
        with pytest.raises(ValidationError) as e:
            EngineConfig.model_validate(data)
        err = config_error(e.value)
        assert err.field == field and "unknown key" in err.message


def test_models_are_frozen():
    cfg = EngineConfig()
    with pytest.raises(ValidationError):
        cfg.mcp.port = 1


def test_the_freeze_is_attribute_level_and_source_options_stay_a_plain_dict():
    """What the docs say "frozen" means: no field can be reassigned, but `options` is a
    plain dict whose contents a caller holding the config can still change."""
    source = Source(name="notes", connector="example_pkg.mod:Thing", options={"a": 1})
    with pytest.raises(ValidationError):
        source.options = {}
    source.options["a"] = 2
    assert type(source.options) is dict and source.options == {"a": 2}


def test_scalars_are_strict():
    for data in ({"mcp": {"port": "3000"}}, {"embedding": {"enabled": "false"}},
                 {"ingest": {"receiver": {"enabled": 1}}}, {"mcp": {"port": 70000}}):
        with pytest.raises(ValidationError):
            EngineConfig.model_validate(data)


def test_defaults():
    c = EngineConfig()
    assert (c.database.schema_name, c.database.mode) == ("kb", "managed")
    assert c.database.url == Secret.env("KB_DATABASE_URL")
    assert (c.ingest.tick, c.ingest.receiver.enabled, c.ingest.receiver.host,
            c.ingest.receiver.port) == (20.0, False, "127.0.0.1", 8030)
    assert (c.mcp.transport, c.mcp.host, c.mcp.port) == ("stdio", "127.0.0.1", 3000)
    assert c.embedding.enabled is False and c.sources == ()
    assert (c.files.policy, c.files.inference, c.files.enrichment) == (None, None, None)


def test_every_and_tick_accept_durations():
    def s(every):
        return Source(name="a", connector="m:C", every=every).every

    assert s("20s") == timedelta(seconds=20) and s("5m") == timedelta(minutes=5)
    assert s("1.5h") == timedelta(minutes=90) and s("tick") == timedelta(0) and s(45) == timedelta(seconds=45)
    assert Source(name="a", connector="m:C").every == timedelta(minutes=5)
    assert Ingest(tick="20s").tick == 20.0 and Ingest(tick=0.5).tick == 0.5
    for bad in ("5 minutes", "-5s", "5x", True, None, ""):
        with pytest.raises(ValidationError):
            Source(name="a", connector="m:C", every=bad)
    with pytest.raises(ValidationError):
        Ingest(tick=-1)


def test_format_duration_round_trips():
    for text in ("20s", "5m", "2h", "1d", "0.5s", "0s"):
        assert format_duration(parse_duration(text)) == text
    assert Source(name="a", connector="m:C", every="tick").model_dump()["every"] == "tick"


def test_reserved_and_duplicate_source_names_are_rejected():
    assert RESERVED_SOURCE_NAMES == {"enrichment", "promotion", "agent", "tree", "entity"}
    for name in (*sorted(RESERVED_SOURCE_NAMES), "Tickets", "a.b", "", "-x"):
        with pytest.raises(ValidationError):
            Source(name=name, connector="m:C")
    for name in ("obsidian", "webhook", "vault", "tickets-2", "x_1"):
        Source(name=name, connector="m:C")
    with pytest.raises(ValidationError) as e:
        EngineConfig(sources=[Source(name="dup", connector="m:C"), Source(name="dup", connector="m:D")])
    err = config_error(e.value)
    assert err.field == "source" and "dup" in err.message


def test_connector_is_an_import_path_or_a_class():
    class Tickets: ...

    assert Source(name="a", connector=Tickets).connector is Tickets
    assert Source(name="a", connector=Tickets).model_dump()["connector"].endswith(
        ":test_connector_is_an_import_path_or_a_class.<locals>.Tickets")
    for bad in ("my_app.kb.Tickets", "my_app:", ":Tickets", 5):
        with pytest.raises(ValidationError):
            Source(name="a", connector=bad)


def test_toml_and_python_spellings_build_the_same_object():
    a = EngineConfig.model_validate({"database": {"schema": "public"},
                                     "source": [{"name": "a", "connector": "m:C", "every": "5m"}]})
    b = EngineConfig(database=Database(schema="public"),
                     sources=[Source(name="a", connector="m:C", every=300)])
    assert a == b and a.database.schema_name == "public"


def test_mcp_transport_accepts_everything_that_works_today():
    for t in ("stdio", "http", "streamable-http", "sse"):
        assert Mcp(transport=t).transport == t
    with pytest.raises(ValidationError):
        Mcp(transport="websocket")


def test_a_rejected_secret_is_not_in_the_validation_error_either():
    # The raw Pydantic error, before anything converts it: its default rendering quotes the
    # input, which here is a database URL someone pasted where the reference belonged.
    with pytest.raises(ValidationError) as e:
        EngineConfig.model_validate({"database": {"url": "postgresql://kb:hunter2@db.example.com/kb"}})
    err = config_error(e.value)
    assert err.field == "database.url" and str(err) == f"{err.field}: {err.message}"
    for text in (str(e.value), repr(e.value), str(err)):
        assert "hunter2" not in text and "example.com" not in text


def test_a_secret_cannot_be_changed_dumped_or_pickled():
    import copy
    import pickle

    s = Secret.value("hunter2-hunter2")
    with pytest.raises(AttributeError):
        s._env_name = "OTHER"
    with pytest.raises(TypeError):
        vars(s)
    # A pickle is a rendering too, and the default one would write the value out.
    with pytest.raises(TypeError, match="pickle"):
        pickle.dumps(s)
    assert copy.deepcopy(s) is s
    cfg = EngineConfig(database=Database(url=s))
    assert cfg.model_copy(deep=True) == cfg and {s: 1}[Secret.value("hunter2-hunter2")] == 1


def test_a_single_source_table_is_named_as_the_mistake_it_is():
    # `[source]` where `[[source]]` was meant parses as one table, not a list of them.
    with pytest.raises(ValidationError) as e:
        EngineConfig.model_validate({"source": {"name": "a", "connector": "m:C"}})
    err = config_error(e.value)
    assert err.field == "source" and "[[source]]" in err.message


def test_the_models_produce_a_json_schema():
    # The schema is what a settings panel renders from, so every field has to have one. A
    # secret is described as the reference a file holds, never as the value.
    schema = EngineConfig.model_json_schema()
    url = schema["$defs"]["Database"]["properties"]["url"]
    assert url["type"] == "object" and url["required"] == ["env"]
    assert url["properties"]["env"]["type"] == "string"


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_the_json_schema_of_a_duration_says_what_the_loader_accepts(mode):
    # `every` and `tick` take a number of seconds or a duration string, so in the
    # validation schema, which describes what may be written, both types are allowed. Each
    # default is one the loader itself reads back, in either mode: a settings panel that
    # offers it must not offer a value the config refuses.
    schema = EngineConfig.model_json_schema(mode=mode)
    every = schema["$defs"]["Source"]["properties"]["every"]
    tick = schema["$defs"]["Ingest"]["properties"]["tick"]
    if mode == "validation":
        for field in (every, tick):
            assert {"number", "string"} <= {t["type"] for t in field["anyOf"]}
    source = Source(name="notes", connector="kb_core.connectors:RecordDecoder")
    assert Source(name="notes", connector="kb_core.connectors:RecordDecoder",
                  every=every["default"]).every == source.every
    assert Ingest(tick=tick["default"]).tick == Ingest().tick


def test_the_declared_pydantic_floor_has_what_the_models_use():
    # The models pass `json_schema_input_type` to PlainValidator and `json_schema_input_schema`
    # to the core plain-validator schema, both evaluated at import. A pydantic older than
    # 2.10.4 (pydantic-core 2.27.2) has no such arguments, so `import kb_core.config` raises
    # TypeError there. A host that embeds the engine resolves against the declared range, not
    # against this repo's lockfile, so the range itself must exclude those releases.
    import re
    from importlib.metadata import requires

    # The built metadata reorders the bounds ("pydantic<3,>=2.10.4"), so find the floor anywhere.
    specs = [r.split(";")[0] for r in requires("ego-os-core") or []
             if re.match(r"pydantic\s*[<>=!~]", r)]
    floors = [f for spec in specs for f in re.findall(r">=\s*([0-9.]+)", spec)]
    assert len(floors) == 1, "ego-os-core must declare one pydantic>= floor"
    assert tuple(int(p) for p in floors[0].split(".")) >= (2, 10, 4)


def test_embedding_is_off_unless_a_config_turns_it_on():
    """`[embedding] enabled`: off by default, so a config that never mentions it embeds
    nothing until an embedder is configured, whether it is a file or built in code; and a
    strict boolean like every other switch."""
    assert Embedding().enabled is False
    assert EngineConfig().embedding.enabled is False
    assert EngineConfig.model_validate({}).embedding == Embedding(enabled=False)
    off = EngineConfig.model_validate({"embedding": {"enabled": False}})
    assert off == EngineConfig()
    on = EngineConfig.model_validate({"embedding": {"enabled": True}})
    assert on.embedding == Embedding(enabled=True)
    assert EngineConfig(embedding=Embedding(enabled=True)) == on != off
    for bad in ("true", 1, None):
        with pytest.raises(ValidationError) as e:
            EngineConfig.model_validate({"embedding": {"enabled": bad}})
        assert config_error(e.value).field == "embedding.enabled"


def test_llm_passes_is_off_unless_a_config_turns_it_on():
    """`[enrichment] llm_passes`: off by default, so a config that never mentions it makes
    no completion call until it says what answers one; a strict boolean like every other
    switch; and a key the section does not know is refused as it is anywhere else."""
    assert EngineConfig().enrichment.llm_passes is False
    assert Enrichment().llm_passes is False
    off = EngineConfig.model_validate({"enrichment": {"llm_passes": False}})
    assert off == EngineConfig() and off.enrichment == Enrichment(llm_passes=False)
    on = EngineConfig.model_validate({"enrichment": {"llm_passes": True}})
    assert on.enrichment == Enrichment(llm_passes=True)
    assert EngineConfig(enrichment=Enrichment(llm_passes=True)) == on != off
    for bad in ("false", 0, None):
        with pytest.raises(ValidationError) as e:
            EngineConfig.model_validate({"enrichment": {"llm_passes": bad}})
        assert config_error(e.value).field == "enrichment.llm_passes"
    with pytest.raises(ValidationError) as e:
        EngineConfig.model_validate({"enrichment": {"passes": False}})
    err = config_error(e.value)
    assert err.field == "enrichment.passes" and err.message == "unknown key"


def test_migrations_are_applied_at_start_unless_a_config_says_manual():
    """`[database] migrate`: `auto` by default, so a config that never mentions it migrates
    at start as every install always did; `manual` is the only other value; and the key
    sits in the section's JSON schema with both."""
    assert Database().migrate == "auto" and EngineConfig().database.migrate == "auto"
    manual = EngineConfig.model_validate({"database": {"migrate": "manual"}})
    assert manual.database == Database(migrate="manual")
    assert EngineConfig.model_validate({"database": {"migrate": "auto"}}) == EngineConfig()
    for bad in ("off", "Manual", "", True, None):
        with pytest.raises(ValidationError) as e:
            EngineConfig.model_validate({"database": {"migrate": bad}})
        assert config_error(e.value).field == "database.migrate"
    field = EngineConfig.model_json_schema()["$defs"]["Database"]["properties"]["migrate"]
    assert field["enum"] == ["auto", "manual"] and field["default"] == "auto"


def test_the_json_schema_carries_the_llm_passes_switch():
    schema = EngineConfig.model_json_schema()
    assert "enrichment" in schema["properties"]
    field = schema["$defs"]["Enrichment"]["properties"]["llm_passes"]
    assert field["type"] == "boolean" and field["default"] is False


@pytest.mark.parametrize("value", ["embed", "full"])
def test_agent_notes_is_an_unknown_enrichment_key(value):
    """A note an agent writes is analysed like any other note, and only the LLM-pass
    switch stops that, so `[enrichment]` has no `agent_notes` key: given one, in a
    config or to the section's own model, it is refused as unknown."""
    with pytest.raises(ValidationError) as e:
        EngineConfig.model_validate({"enrichment": {"agent_notes": value}})
    err = config_error(e.value)
    assert err.field == "enrichment.agent_notes" and err.message == "unknown key"
    with pytest.raises(ValidationError):
        Enrichment(agent_notes=value)


def test_the_json_schema_names_only_the_llm_passes_switch_under_enrichment():
    props = EngineConfig.model_json_schema()["$defs"]["Enrichment"]["properties"]
    assert list(props) == ["llm_passes"]
