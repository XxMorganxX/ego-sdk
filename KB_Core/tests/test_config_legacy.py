"""The legacy translation: an install with no `kb.toml` has its `sources.toml` and its
environment variables turned into config values, and every value must come out exactly as
the code that used to read it produced it.

That includes the parts nobody would design: three boolean variables with three different
sets of "off" spellings, a `sources.toml` key that beats its environment variable, and
`bool("false")` being true. Each is pinned here because normalising any of them changes
what an existing install does.

Pure apart from one test that reads a file it wrote itself."""
from datetime import timedelta

import pytest

from kb_core.config import ConfigError, Secret
from kb_core.config.legacy import (
    LEGACY_CONNECTORS,
    LEGACY_SOURCE_VARIABLES,
    embedding_enabled,
    legacy_sources,
    legacy_values,
    load_settings,
    receiver_enabled,
    stamp_enabled,
)


def _one(env, settings):
    """The options of the single source these inputs produce."""
    (source,) = legacy_sources(env, settings=settings)
    return source.options


@pytest.mark.parametrize("raw,on", [
    ("0", False), ("", False), ("false", False), ("no", False), ("FALSE", False), ("No", False),
    ("off", True), ("1", True), ("true", True), (" 0", True), ("0 ", True)])
def test_stamp_switch_falsy_set_is_exact(raw, on):
    assert stamp_enabled({"KB_OBSIDIAN_STAMP": raw}) is on
    assert _one({"KB_OBSIDIAN_VAULT": "/v", "KB_OBSIDIAN_STAMP": raw}, {})["stamp"] is on


def test_the_stamp_switch_has_one_parser():
    """The daemon, `kb-mcp-sync` and the MCP server's `sync_source` adapter must stamp by
    one rule. A second spelling of the comparison would let them drift apart, so no module
    but this one reads the variable."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    readers = sorted(
        str(path.relative_to(repo)) for package in ("KB_Core/src", "KB_MCP/src", "KB_SDK/src")
        for path in (repo / package).rglob("*.py")
        if ".get(\"KB_OBSIDIAN_STAMP\"" in path.read_text(encoding="utf-8"))
    assert readers == ["KB_Core/src/kb_core/config/legacy.py"]


def test_stamp_defaults_on():
    assert stamp_enabled({}) is True


@pytest.mark.parametrize("raw,on", [
    ("0", False), ("false", False), (" OFF ", False), ("No", False),
    ("1", True), ("", True), ("yes", True), ("o ff", True)])
def test_receiver_switch_matches_the_daemon(raw, on):
    from kb_core.ingest import daemon
    assert receiver_enabled({"KB_INGEST_RECEIVER": raw}) is on
    assert daemon.receiver_enabled is receiver_enabled
    assert daemon.RECEIVER_OFF_VALUES == ("0", "false", "no", "off")


@pytest.mark.parametrize("raw,on", [
    ("0", False), ("false", False), ("no", False), ("", False), (" NO ", False),
    ("off", True), ("1", True), ("yes", True)])
def test_embed_switch_falsy_set_is_exact(raw, on):
    assert embedding_enabled({"KB_EMBED_ENABLED": raw}) is on


def test_embed_defaults_on():
    assert embedding_enabled({}) is True


def test_toml_layer_and_stamp_beat_the_environment():
    env = {"KB_OBSIDIAN_VAULT": "/v", "KB_OBSIDIAN_LAYER": "Env", "KB_OBSIDIAN_STAMP": "1"}
    assert _one(env, {"obsidian": {"layer": "Notes", "stamp": False}}) == {
        "vault": "/v", "layer": "Notes", "stamp": False}
    assert _one({**env, "KB_OBSIDIAN_STAMP": "0"}, {"obsidian": {"stamp": True}})["stamp"] is True
    assert _one(env, {})["layer"] == "Env"
    (v,) = legacy_sources({"KB_VAULT_LAYER": "Env"},
                          settings={"vault": {"enabled": True, "layer": "Mine"}})
    assert v.options == {"layer": "Mine"}


def test_defaults_without_a_sources_file():
    (s,) = legacy_sources({"KB_OBSIDIAN_VAULT": "/v"}, settings={})
    assert (s.name, s.connector, s.every, s.enrich, s.enabled, s.prune) == (
        "obsidian", "kb_connectors.obsidian:ObsidianAdapter",
        timedelta(seconds=300), True, True, None)
    assert s.options == {"vault": "/v", "layer": "Obsidian", "stamp": True}
    assert legacy_sources({}, settings={}) == []


def test_an_empty_vault_variable_means_no_obsidian_source():
    assert legacy_sources({"KB_OBSIDIAN_VAULT": ""}, settings={"obsidian": {"enabled": True}}) == []


def test_an_empty_layer_stays_empty():
    assert _one({"KB_OBSIDIAN_VAULT": "/v", "KB_OBSIDIAN_LAYER": ""}, {})["layer"] == ""
    (v,) = legacy_sources({}, settings={"vault": {"enabled": True, "layer": ""}})
    assert v.options == {"layer": ""}


def test_order_and_per_source_defaults():
    got = legacy_sources(
        {"KB_OBSIDIAN_VAULT": "/v"},
        settings={"vault": {"enabled": True}, "webhook": {"enabled": True}, "obsidian": {}})
    assert [(s.name, s.every.total_seconds(), s.enrich) for s in got] == [
        ("obsidian", 300.0, True), ("webhook", 60.0, True), ("vault", 20.0, True)]
    assert got[1].options == {} and got[2].options == {"layer": "Obsidian"}
    assert [s.connector for s in got] == [LEGACY_CONNECTORS[s.name] for s in got]


def test_a_disabled_source_is_left_out_altogether():
    """`enabled` is read for its truthiness, as the old loader read it, and a source that
    is off does not appear in the config at all."""
    env = {"KB_OBSIDIAN_VAULT": "/v"}
    assert legacy_sources(env, settings={"obsidian": {"enabled": False}}) == []
    assert legacy_sources(env, settings={"obsidian": {"enabled": 0}}) == []
    assert legacy_sources({}, settings={"webhook": {"enabled": 0}, "vault": {"enabled": ""}}) == []


def test_loose_toml_types_keep_their_old_meaning():
    (s,) = legacy_sources({"KB_OBSIDIAN_VAULT": "/v"}, settings={"obsidian": {
        "enabled": 1, "is_enrichable": "false", "period_seconds": "120"}})
    assert s.enrich is True and s.every == timedelta(seconds=120)      # bool("false") is True
    (s,) = legacy_sources({"KB_OBSIDIAN_VAULT": "/v"},
                          settings={"obsidian": {"period_seconds": 12.7}})
    assert s.every == timedelta(seconds=12)
    (s,) = legacy_sources({"KB_OBSIDIAN_VAULT": "/v"}, settings={"obsidian": {"period_seconds": 0}})
    assert s.every == timedelta(0)
    # A negative period always ran once per heartbeat, as zero does: the scheduler treats
    # every period that is not above zero that way. It must not stop the daemon now.
    for negative in (-1, -5, "-30", -0.5):
        (s,) = legacy_sources({}, settings={"vault": {"enabled": True,
                                                      "period_seconds": negative}})
        assert s.every == timedelta(0)
    with pytest.raises(ConfigError) as e:
        legacy_sources({"KB_OBSIDIAN_VAULT": "/v"},
                       settings={"obsidian": {"period_seconds": "soon"}})
    assert e.value.field == "source.obsidian.every"


def test_a_sources_file_that_cannot_be_used_is_a_config_error(tmp_path):
    """Each of these stopped the daemon before as well, further in and with an error that
    did not say which setting. A `ConfigError` is still a `ValueError`."""
    f = tmp_path / "sources.toml"
    f.write_text("[obsidian\n")
    with pytest.raises(ConfigError) as e:
        legacy_sources({"KB_SOURCES_CONFIG": str(f)})
    assert e.value.field == "source" and "TOML" in e.value.message and str(f) in e.value.message
    # A path that is there and cannot be read (here a directory) is reported the same way,
    # not as a bare OSError: the message says which file and why the process looked there.
    with pytest.raises(ConfigError) as e:
        legacy_sources({"KB_SOURCES_CONFIG": str(tmp_path)})
    assert e.value.field == "source" and str(tmp_path) in e.value.message
    assert "cannot be read" in e.value.message and "KB_SOURCES_CONFIG" in e.value.message
    assert e.value.__cause__ is None and e.value.__context__ is None
    f.write_bytes(b"[obsidian]\nlayer = \"\xff\xfe\"\n")
    with pytest.raises(ConfigError) as e:
        legacy_sources({"KB_SOURCES_CONFIG": str(f)})
    assert e.value.field == "source" and "UTF-8" in e.value.message
    with pytest.raises(ConfigError) as e:
        legacy_sources({}, settings={"webhook": True})
    assert e.value.field == "source.webhook"
    with pytest.raises(ConfigError) as e:
        legacy_sources({}, settings={"vault": {"enabled": True, "period_seconds": [5]}})
    assert e.value.field == "source.vault.every"
    # A source that is off is not read at all, so a bad value under it stays harmless.
    assert legacy_sources({}, settings={"vault": {"period_seconds": "soon"}}) == []


def test_a_rejected_period_is_never_echoed():
    with pytest.raises(ConfigError) as e:
        legacy_sources({}, settings={"webhook": {"enabled": True,
                                                 "period_seconds": "hunter2-hunter2"}})
    assert "hunter2" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__context__ is None


def test_source_provenance_says_which_input_each_value_came_from():
    env = {"KB_SOURCES_CONFIG": "conf/sources.toml", "KB_OBSIDIAN_VAULT": "/v",
           "KB_OBSIDIAN_STAMP": "0", "KB_VAULT_LAYER": "Env"}
    prov: dict[str, str] = {}
    legacy_sources(env, provenance=prov, settings={
        "obsidian": {"period_seconds": 30, "layer": "Notes"}, "vault": {"enabled": True}})
    file = "file:conf/sources.toml"
    assert prov == {
        "source.obsidian.connector": "default", "source.obsidian.every": file,
        "source.obsidian.enrich": "default", "source.obsidian.enabled": "default",
        "source.obsidian.prune": "default",
        "source.obsidian.options.vault": "env:KB_OBSIDIAN_VAULT",
        "source.obsidian.options.layer": file,
        "source.obsidian.options.stamp": "env:KB_OBSIDIAN_STAMP",
        "source.vault.connector": "default", "source.vault.every": "default",
        "source.vault.enrich": "default", "source.vault.enabled": file,
        "source.vault.prune": "default", "source.vault.options.layer": "env:KB_VAULT_LAYER",
    }
    assert set(LEGACY_SOURCE_VARIABLES) == {
        "KB_SOURCES_CONFIG", "KB_OBSIDIAN_VAULT", "KB_OBSIDIAN_LAYER", "KB_OBSIDIAN_STAMP",
        "KB_VAULT_LAYER"}


def test_load_settings_reads_the_named_file_and_tolerates_absence(tmp_path):
    f = tmp_path / "sources.toml"
    f.write_text("[obsidian]\nenabled = false\nperiod_seconds = 999\n")
    s = load_settings({"KB_SOURCES_CONFIG": str(f)})
    assert s["obsidian"]["enabled"] is False and s["obsidian"]["period_seconds"] == 999
    assert load_settings({"KB_SOURCES_CONFIG": str(tmp_path / "none.toml")}) == {}


def test_legacy_values_parse_each_variable_as_its_old_reader_did():
    data, prov = legacy_values({
        "KB_TICK_SECONDS": "7.5", "KB_INGEST_PORT": "9001", "KB_INGEST_HOST": "localhost",
        "KB_MCP_TRANSPORT": " HTTP ", "KB_MCP_HOST": " 127.0.0.1 ", "KB_MCP_PORT": "3100",
        "KB_POLICY_CONFIG": "", "KB_EMBED_ENABLED": "no"})
    assert data["ingest"] == {"tick": 7.5, "receiver": {
        "enabled": True, "host": "localhost", "port": 9001,
        "secret": Secret.env("KB_INGEST_SECRET")}}
    assert data["mcp"] == {"transport": "http", "host": "127.0.0.1", "port": 3100}
    assert data["embedding"] == {"enabled": False}
    assert data["files"]["policy"] == "" and data["files"]["inference"] is None
    assert data["database"] == {
        "url": Secret.env("KB_DATABASE_URL"), "schema": "public", "mode": "managed"}
    assert prov["ingest.tick"] == "env:KB_TICK_SECONDS" and prov["mcp.port"] == "env:KB_MCP_PORT"
    assert prov["database.schema"] == "default" and prov["files.policy"] == "env:KB_POLICY_CONFIG"


def test_legacy_values_with_nothing_set_are_today_s_defaults():
    """The legacy defaults are the old readers' defaults, not the models': the receiver is
    on, the schema is `public` and the LLM passes are on."""
    data, prov = legacy_values({})
    assert data == {
        "database": {"url": Secret.env("KB_DATABASE_URL"), "schema": "public", "mode": "managed"},
        "enrichment": {"llm_passes": True},
        "ingest": {"tick": 20.0, "receiver": {
            "enabled": True, "host": "127.0.0.1", "port": 8030,
            "secret": Secret.env("KB_INGEST_SECRET")}},
        "mcp": {"transport": "stdio", "host": "127.0.0.1", "port": 3000},
        "embedding": {"enabled": True},
        "files": {"policy": None, "inference": None, "enrichment": None},
    }
    assert set(prov.values()) == {"default"}


def test_a_variable_that_does_not_parse_names_itself():
    for env, field, name in (({"KB_TICK_SECONDS": "abc"}, "ingest.tick", "KB_TICK_SECONDS"),
                             ({"KB_TICK_SECONDS": ""}, "ingest.tick", "KB_TICK_SECONDS"),
                             ({"KB_INGEST_PORT": "80.5"}, "ingest.receiver.port", "KB_INGEST_PORT"),
                             ({"KB_MCP_PORT": "x"}, "mcp.port", "KB_MCP_PORT")):
        with pytest.raises(ConfigError) as e:
            legacy_values(env)
        assert e.value.field == field and name in e.value.message
