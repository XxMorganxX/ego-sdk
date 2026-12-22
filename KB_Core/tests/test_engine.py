"""`Engine`: the one entry point that opens the pool and builds the `KnowledgeBase`.

Most of this file runs against fakes patched onto `kb_core.engine`, because what is being
pinned is what the engine calls and when: nothing connects and no file is read before the
caller's own preflight, the pool is opened with exactly the sizing that was passed, a
failed migration closes a pool the engine opened and never one it was handed, and an
install that named no `kb.toml` reads nothing until its config is asked for.

The last five tests use the real test database: one pull and one pushed event, each under
the name the source was configured with, through the same `SyncService` and inbox the
daemons use."""
import os
import threading
import time
from collections import ChainMap
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import kb_core.engine as E
from kb_core.config import (
    ConfigError,
    Database,
    Embedding,
    EngineConfig,
    Files,
    LoadedConfig,
    Secret,
    Source,
)
from kb_core.domain import NodeRecord
from kb_core.engine import Engine
from kb_core.ingest.drain import InboxDrainService
from kb_core.policy import Policy, PolicyError
from tests.legacy_policy import LEGACY_POLICY

PUBLIC = Database(url=Secret.value("postgresql://cfg"), schema="public")
WEBHOOK = "kb_core.connectors:RecordDecoder"


def _fakes(monkeypatch):
    """Replace everything the engine would connect or construct with a recorder, and
    return what was recorded, keyed by the name that was patched."""
    seen = {"open_pool": [], "migrate_pool": [], "KnowledgeBase": []}

    def open_pool(dsn, **kwargs):
        seen["open_pool"].append((dsn, kwargs))
        pool = SimpleNamespace(closed=False)
        pool.close = lambda: setattr(pool, "closed", True)
        return pool

    def migrate_pool(pool):
        seen["migrate_pool"].append(pool)
        return ["0001_init"]

    def knowledge_base(*args, **kwargs):
        seen["KnowledgeBase"].append((args, kwargs))
        return SimpleNamespace(policy="the-policy")

    monkeypatch.setattr(E, "open_pool", open_pool)
    monkeypatch.setattr(E, "migrate_pool", migrate_pool)
    monkeypatch.setattr(E, "default_registry", lambda: "registry")
    monkeypatch.setattr(E, "KnowledgeBase", knowledge_base)
    return seen


def _raises(exc):
    """A stand-in for a patched function that fails with `exc` however it is called."""
    def fail(*args, **kwargs):
        raise exc
    return fail


# ---- opening ----------------------------------------------------------------------------

def test_open_forwards_only_the_sizing_it_was_given(monkeypatch):
    seen = _fakes(monkeypatch)
    Engine.open(dsn="postgresql://a")
    Engine.open(dsn="postgresql://b", max_size=7)
    Engine.open(dsn="postgresql://c", max_size=2, min_size=1)
    assert seen["open_pool"] == [("postgresql://a", {}), ("postgresql://b", {"max_size": 7}),
                                 ("postgresql://c", {"max_size": 2, "min_size": 1})]


def test_open_without_a_dsn_reads_the_variable_and_fails_like_the_daemons(monkeypatch):
    seen = _fakes(monkeypatch)
    assert Engine.open(env={"KB_DATABASE_URL": "postgresql://e"}).dsn == "postgresql://e"
    with pytest.raises(KeyError, match="KB_DATABASE_URL"):
        Engine.open(env={})
    assert len(seen["open_pool"]) == 1


def test_open_never_migrates_and_builds_the_knowledge_base_on_first_use(monkeypatch):
    seen = _fakes(monkeypatch)
    eng = Engine.open(dsn="postgresql://a", env={})
    assert seen["migrate_pool"] == [] and seen["KnowledgeBase"] == []
    assert eng.migrate() == ["0001_init"] and seen["migrate_pool"] == [eng.pool]
    assert eng.kb is eng.kb and eng.policy == "the-policy"
    assert seen["KnowledgeBase"] == [((eng.pool, "registry"), {"policy": None})]


def test_the_policy_passed_in_reaches_the_knowledge_base(monkeypatch):
    seen = _fakes(monkeypatch)
    pol = Policy()
    Engine.open(dsn="postgresql://a", policy=pol, env={}).kb
    assert seen["KnowledgeBase"][0][1] == {"policy": pol}


def test_legacy_open_reads_no_file_until_config_is_asked_for(monkeypatch):
    _fakes(monkeypatch)
    env = {"KB_DATABASE_URL": "postgresql://e"}
    monkeypatch.setattr(E, "load_config", _raises(AssertionError("config read")))
    eng = Engine.open(env=env)
    eng.migrate()
    eng.kb
    assert eng.env is env
    with pytest.raises(AssertionError, match="config read"):
        eng.config


def test_named_config_is_loaded_before_any_pool_opens(monkeypatch, tmp_path):
    seen = _fakes(monkeypatch)
    p = tmp_path / "kb.toml"
    p.write_text("[database]\ncolour = 1\n")
    with pytest.raises(ConfigError) as e:
        Engine.open(env={"KB_CONFIG": str(p), "KB_DATABASE_URL": "postgresql://e"})
    assert e.value.field == "database.colour" and seen["open_pool"] == []
    p.write_text("[database]\nschema = \"public\"\n[mcp]\nport = 3999\n")
    eng = Engine.open(env={"KB_CONFIG": str(p), "KB_DATABASE_URL": "postgresql://e"})
    assert eng.config.mcp.port == 3999 and seen["open_pool"] == [("postgresql://e", {})]


def test_a_tenant_process_never_reads_kb_toml_through_the_engine(monkeypatch, tmp_path):
    _fakes(monkeypatch)
    p = tmp_path / "kb.toml"
    p.write_text("[mcp]\nport = 3999\n")
    eng = Engine.open(env={"KB_CONFIG": str(p), "KB_TENANT": "alice",
                           "KB_DATABASE_URL": "postgresql://t"})
    assert eng.dsn == "postgresql://t" and eng.config.mcp.port == 3000


def test_a_schema_postgres_reserves_is_refused_before_anything_connects(monkeypatch):
    seen = _fakes(monkeypatch)
    for name in ("pg_catalog", "information_schema", "pg_toast"):
        with pytest.raises(ConfigError) as e:
            Engine.open(EngineConfig(database=Database(url=Secret.value("postgresql://x"), schema=name)),
                        env={})
        assert e.value.field == "database.schema"
    assert seen["open_pool"] == []


def test_schema_and_mode_reach_the_pool_the_migration_and_the_knowledge_base(monkeypatch):
    seen = _fakes(monkeypatch)

    def migrate_pool(pool, **kwargs):
        seen["migrate_pool"].append((pool, kwargs))
        return []
    monkeypatch.setattr(E, "migrate_pool", migrate_pool)
    shared = Database(url=Secret.value("postgresql://x"), schema="kb", mode="integrated")
    eng = Engine.open(EngineConfig(database=shared), max_size=3, env={})
    assert seen["open_pool"] == [("postgresql://x", {"max_size": 3, "schema": "kb", "mode": "integrated"})]
    assert (eng.schema, eng.database_mode) == ("kb", "integrated")
    eng.migrate()
    assert seen["migrate_pool"] == [(eng.pool, {"schema": "kb", "mode": "integrated"})]
    assert eng.kb and seen["KnowledgeBase"][-1][1]["schema"] == "kb"
    default = Engine.open(EngineConfig(database=Database(url=Secret.value("postgresql://y"))), env={})
    assert (default.schema, default.database_mode) == ("kb", "managed")


def test_a_public_engine_passes_nothing_new(monkeypatch):
    seen = _fakes(monkeypatch)
    eng = Engine.open(EngineConfig(database=PUBLIC), env={})
    assert seen["open_pool"] == [("postgresql://cfg", {})] and eng.schema == "public"
    assert eng.migrate() == ["0001_init"] and seen["migrate_pool"] == [eng.pool]
    assert eng.kb and "schema" not in seen["KnowledgeBase"][-1][1]


def test_an_install_with_no_kb_toml_is_public_without_resolving_its_config(monkeypatch):
    seen = _fakes(monkeypatch)

    def never(*args, **kwargs):
        raise AssertionError("the config must not be resolved to learn the schema")
    monkeypatch.setattr(E, "load_config", never)
    eng = Engine.open(env={"KB_DATABASE_URL": "postgresql://e"})
    assert (eng.schema, eng.database_mode) == ("public", "managed")
    assert seen["open_pool"] == [("postgresql://e", {})]


def test_integrated_mode_is_honoured_in_public(monkeypatch):
    """The pool of an install in `public` is never touched, but its migration must still be
    told not to create an extension."""
    seen = _fakes(monkeypatch)
    calls = []

    def migrate_pool(pool, **kwargs):
        calls.append(kwargs)
        return []
    monkeypatch.setattr(E, "migrate_pool", migrate_pool)
    db = Database(url=Secret.value("postgresql://x"), schema="public", mode="integrated")
    eng = Engine.open(EngineConfig(database=db), env={})
    assert seen["open_pool"] == [("postgresql://x", {})]
    assert (eng.schema, eng.database_mode) == ("public", "integrated")
    assert eng.migrate() == [] and calls == [{"mode": "integrated"}]
    assert eng.kb and "schema" not in seen["KnowledgeBase"][-1][1]


def test_dsn_prefers_the_argument_then_the_config_then_the_adopted_pool(monkeypatch):
    _fakes(monkeypatch)
    cfg = EngineConfig(database=PUBLIC)
    assert Engine.open(cfg, env={}).dsn == "postgresql://cfg"
    assert Engine.open(cfg, dsn="postgresql://arg", env={}).dsn == "postgresql://arg"
    adopted = SimpleNamespace(conninfo="postgresql://pool")
    assert Engine.open(pool=adopted, env={}).dsn == "postgresql://pool"
    assert Engine.open(pool=object(), dsn="postgresql://arg", env={}).dsn == "postgresql://arg"
    Engine.open(pool=object(), env={})                               # a bare object is never inspected


def test_pool_and_sizing_together_are_refused(monkeypatch):
    _fakes(monkeypatch)
    with pytest.raises(ValueError):
        Engine.open(pool=object(), max_size=4, env={})


# ---- migrating and closing --------------------------------------------------------------

def test_failed_migrate_closes_a_fresh_pool_but_not_an_adopted_one(monkeypatch):
    _fakes(monkeypatch)
    monkeypatch.setattr(E, "migrate_pool", _raises(RuntimeError("migration failed")))
    fresh = Engine.open(dsn="postgresql://a", env={})
    with pytest.raises(RuntimeError, match="migration failed"):
        fresh.migrate()
    assert fresh.pool.closed is True
    mine = SimpleNamespace(closed=False, close=lambda: pytest.fail("adopted pool closed"))
    with pytest.raises(RuntimeError, match="migration failed"):
        Engine.open(pool=mine, env={}).migrate()


def test_close_closes_only_a_pool_the_engine_opened(monkeypatch):
    _fakes(monkeypatch)
    with Engine.open(dsn="postgresql://a", env={}) as eng:
        pool = eng.pool
    assert pool.closed is True
    eng.close()                                                      # twice is fine
    Engine.open(pool=SimpleNamespace(close=lambda: pytest.fail("adopted pool closed")),
                env={}).close()


# ---- what kb.toml changes for the code behind the engine --------------------------------

def test_env_carries_kb_toml_files_and_the_embed_switch_without_writing_the_environment(monkeypatch):
    _fakes(monkeypatch)
    env = {"KB_INFERENCE_ROUTING": "/old.toml"}
    cfg = EngineConfig(database=PUBLIC,
                       files=Files(inference="/abs/i.toml", enrichment="/abs/e/enrichment.toml"),
                       embedding=Embedding(enabled=False))
    view = Engine.open(cfg, env=env).env
    assert view["KB_INFERENCE_ROUTING"] == "/abs/i.toml"
    assert view.get("KB_ENRICHMENT_CONFIG") == "/abs/e/enrichment.toml"
    assert view["KB_EMBED_ENABLED"] == "0" and "KB_POLICY_CONFIG" not in view
    assert env == {"KB_INFERENCE_ROUTING": "/old.toml"}
    assert dict(E.engine_env(cfg, env)) == dict(view)                # the function behind the property
    same = {"KB_EMBED_ENABLED": "no"}
    quiet = EngineConfig(database=PUBLIC, embedding=Embedding(enabled=False))
    assert Engine.open(quiet, env=same).env is same and E.engine_env(quiet, same) is same


def test_open_reads_no_routing_enrichment_or_policy_file(monkeypatch, tmp_path):
    seen = _fakes(monkeypatch)
    gone = str(tmp_path / "gone")                                    # none of these paths exists
    cfg = EngineConfig(database=PUBLIC, files=Files(policy=gone, inference=gone, enrichment=gone))
    eng = Engine.open(cfg, env={})
    eng.migrate()
    # Nothing is loaded until the kb is asked for.
    assert len(seen["open_pool"]) == 1 and seen["KnowledgeBase"] == []


def test_policy_and_prompts_follow_kb_toml_files(monkeypatch, tmp_path):
    seen = _fakes(monkeypatch)
    pol = tmp_path / "policy.toml"
    pol.write_text("[importance]\nrecency_floor = 0.5\n")
    cfg = EngineConfig(database=PUBLIC, files=Files(
        policy=str(pol), enrichment=str(tmp_path / "e" / "enrichment.toml")))
    Engine.open(cfg, env={}).kb
    kwargs = seen["KnowledgeBase"][0][1]
    assert kwargs["policy"].importance.recency_floor == 0.5
    assert kwargs["policy"].source_path == str(pol)
    assert kwargs["prompts_dir"] == (tmp_path / "e" / "prompts").resolve()


def test_a_policy_file_named_only_by_the_given_env_is_the_one_loaded(monkeypatch, tmp_path):
    """`env` is the environment the engine reads instead of the process's own, the policy
    file it names included, although no `[files]` key relocates it."""
    seen = _fakes(monkeypatch)
    for name in ("KB_POLICY_CONFIG", "KB_TENANT"):
        monkeypatch.delenv(name, raising=False)
    pol = tmp_path / "policy.toml"
    pol.write_text("[importance]\nrecency_floor = 0.5\n")
    Engine.open(dsn="postgresql://a", env={"KB_POLICY_CONFIG": str(pol)}).kb
    Engine.open(EngineConfig(database=PUBLIC), env={"KB_POLICY_CONFIG": str(pol)}).kb
    for _args, kwargs in seen["KnowledgeBase"]:
        assert kwargs["policy"].source_path == str(pol)
        assert "prompts_dir" not in kwargs


def test_a_prompt_directory_named_only_by_the_given_env_is_the_one_used(monkeypatch, tmp_path):
    seen = _fakes(monkeypatch)
    monkeypatch.delenv("KB_ENRICHMENT_CONFIG", raising=False)
    Engine.open(dsn="postgresql://a",
                env={"KB_ENRICHMENT_CONFIG": str(tmp_path / "e" / "enrichment.toml")}).kb
    assert seen["KnowledgeBase"][0][1] == {"policy": None,
                                           "prompts_dir": (tmp_path / "e" / "prompts").resolve()}


def test_an_env_that_agrees_with_the_process_passes_the_keywords_it_always_did(monkeypatch,
                                                                               tmp_path):
    """A view over the process environment (the daemons', the `kb` command's) leaves the
    policy and the prompts to `KnowledgeBase`, which reads the same values."""
    seen = _fakes(monkeypatch)
    monkeypatch.setenv("KB_POLICY_CONFIG", str(tmp_path / "policy.toml"))
    monkeypatch.setenv("KB_ENRICHMENT_CONFIG", str(tmp_path / "enrichment.toml"))
    Engine.open(dsn="postgresql://a", env=os.environ).kb
    Engine.open(dsn="postgresql://a", env=ChainMap({"KB_OBSIDIAN_VAULT": "/notes"}, os.environ)).kb
    assert [kwargs for _args, kwargs in seen["KnowledgeBase"]] == [{"policy": None}] * 2


def test_a_missing_policy_file_named_by_files_is_blamed_on_files_not_the_variable(
        monkeypatch, tmp_path):
    """The engine's view carries a `[files] policy` path as `KB_POLICY_CONFIG`; the error
    for a file that is not there names the setting the operator wrote instead."""
    _fakes(monkeypatch)
    monkeypatch.delenv("KB_POLICY_CONFIG", raising=False)
    cfg = EngineConfig(database=PUBLIC, files=Files(policy=str(tmp_path / "gone")))
    with pytest.raises(PolicyError) as e:
        Engine.open(cfg, env={}).kb
    assert "[files] policy in the engine config" in str(e.value)
    assert "KB_POLICY_CONFIG" not in str(e.value) and str(tmp_path / "gone") in str(e.value)
    loaded = LoadedConfig(config=cfg, provenance={}, notices=(), path=tmp_path / "kb.toml")
    with pytest.raises(PolicyError) as e:
        Engine.open(loaded, env={}).kb
    assert f"[files] policy in {tmp_path / 'kb.toml'}" in str(e.value)
    assert "KB_POLICY_CONFIG" not in str(e.value)


def _legacy_vault(monkeypatch, tmp_path, sources_toml: str):
    """An install with no kb.toml whose sources.toml switches the vault source on."""
    from kb_core.config.legacy import LEGACY_SOURCE_VARIABLES
    for name in LEGACY_SOURCE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("KB_TENANT", raising=False)
    sources = tmp_path / "sources.toml"
    sources.write_text(sources_toml)
    monkeypatch.setenv("KB_SOURCES_CONFIG", str(sources))
    return sources


def test_a_refused_source_option_names_the_variable_that_set_it(monkeypatch, tmp_path):
    """With no kb.toml the operator never wrote `source.vault.options.layer`; the error says
    which input holds the value, as the loader's own errors do."""
    _fakes(monkeypatch)
    _legacy_vault(monkeypatch, tmp_path, "[vault]\nenabled = true\n")
    monkeypatch.setenv("KB_VAULT_LAYER", "!!!")
    eng = Engine.open(dsn="postgresql://a")
    with pytest.raises(ConfigError) as e:
        eng.sources()
    assert e.value.field == "source.vault.options.layer"
    assert str(e.value).endswith("(set by KB_VAULT_LAYER)")


def test_a_refused_source_option_names_the_sources_file_that_set_it(monkeypatch, tmp_path):
    _fakes(monkeypatch)
    sources = _legacy_vault(monkeypatch, tmp_path, '[vault]\nenabled = true\nlayer = "!!!"\n')
    with pytest.raises(ConfigError) as e:
        Engine.open(dsn="postgresql://a").sources()
    assert e.value.field == "source.vault.options.layer"
    assert str(e.value).endswith(f"(set in {sources})")


def test_a_refused_source_option_the_kb_toml_sets_is_named_by_its_key_alone(monkeypatch,
                                                                            tmp_path):
    _fakes(monkeypatch)
    _legacy_vault(monkeypatch, tmp_path, "")
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[[source]]\nname = "notes"\n'
                 'connector = "kb_connectors.vault:VaultDecoder"\n'
                 '[source.options]\nlayer = "!!!"\n')
    eng = Engine.open(env={"KB_CONFIG": str(p), "KB_DATABASE_URL": "postgresql://e"})
    with pytest.raises(ConfigError) as e:
        eng.sources()
    assert e.value.field == "source.notes.options.layer" and "(set " not in str(e.value)


def test_notices_print_once_per_process(monkeypatch, engine_log):
    _fakes(monkeypatch)
    monkeypatch.setattr(E, "_REPORTED", set())
    loaded = LoadedConfig(config=EngineConfig(database=PUBLIC), provenance={},
                          notices=("something was ignored",), path=None)
    Engine.open(loaded, env={})
    Engine.open(loaded, env={})
    assert engine_log("kb_core.engine") == [("INFO", "[kb] config: something was ignored")]


def test_sources_come_from_build_sources_once(monkeypatch):
    _fakes(monkeypatch)
    calls = []
    monkeypatch.setattr(E, "build_sources", lambda specs: calls.append(tuple(specs)) or ["built"])
    spec = Source(name="a", connector="m:C")
    eng = Engine.open(EngineConfig(database=PUBLIC, sources=[spec]), env={})
    assert eng.sources() == ["built"] and eng.sources() == ["built"] and calls == [(spec,)]


# ---- the embedder -----------------------------------------------------------------------

def _embedder_recorder(monkeypatch):
    """Replace the embedder factory with one that records how it was called and returns a
    distinct object per call."""
    calls = []

    def record(env, kb, timeout=None):
        calls.append((env, kb, timeout))
        return SimpleNamespace(timeout=timeout)

    monkeypatch.setattr(E, "build_embedder", record)
    return calls


def test_engine_embedder_is_the_factory_over_its_own_view_and_knowledge_base(monkeypatch):
    seen = _fakes(monkeypatch)
    calls = _embedder_recorder(monkeypatch)
    engine = Engine.open(dsn="postgresql://a", env={"KB_INFERENCE_URL": "http://127.0.0.1:9"})
    # Opening builds no embedder, and so reads no routing file.
    assert calls == [] and seen["KnowledgeBase"] == []

    embedder = engine.embedder()
    assert len(calls) == 1
    env, kb, timeout = calls[0]
    assert env is engine.env and kb is engine.kb and timeout is None
    assert engine.embedder() is embedder and len(calls) == 1

    timed = engine.embedder(timeout=5.0)
    assert timed is not embedder and timed.timeout == 5.0
    assert calls[1][0] is engine.env and calls[1][1] is engine.kb and calls[1][2] == 5.0
    assert engine.embedder(timeout=5.0) is timed and engine.embedder() is embedder
    assert len(calls) == 2 and len(seen["KnowledgeBase"]) == 1


def test_engine_embedder_hands_out_a_reader_when_asked(monkeypatch):
    """`writes=False` reaches the factory, so a host that embeds a search query through
    its engine gets an embedder that never records the database's embedder. A reader and a
    writer are separate objects, each built once."""
    _fakes(monkeypatch)
    calls = []

    def record(env, kb, timeout=None, **kwargs):
        calls.append((timeout, kwargs))
        return SimpleNamespace()

    monkeypatch.setattr(E, "build_embedder", record)
    engine = Engine.open(dsn="postgresql://a", env={})
    writer, reader = engine.embedder(), engine.embedder(writes=False)
    assert reader is not writer
    assert engine.embedder(writes=False) is reader and engine.embedder(writes=True) is writer
    timed = engine.embedder(timeout=5.0, writes=False)
    assert timed is not reader and engine.embedder(timeout=5.0, writes=False) is timed
    assert calls == [(None, {}), (None, {"writes": False}), (5.0, {"writes": False})]


def test_engine_embedder_reads_the_routing_file_kb_toml_names(monkeypatch, routing_toml):
    _fakes(monkeypatch)
    calls = _embedder_recorder(monkeypatch)
    config = EngineConfig(database=PUBLIC, files=Files(inference=routing_toml))
    Engine.open(config, env={}).embedder()
    assert calls[0][0]["KB_INFERENCE_ROUTING"] == routing_toml


def test_engine_embedder_is_built_once_when_threads_race(monkeypatch):
    _fakes(monkeypatch)
    built = []

    def slow(env, kb, timeout=None):
        time.sleep(0.05)
        built.append(timeout)
        return SimpleNamespace()

    monkeypatch.setattr(E, "build_embedder", slow)
    engine = Engine.open(dsn="postgresql://a", env={})
    got = []
    threads = [threading.Thread(target=lambda: got.append(engine.embedder())) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert built == [None] and all(e is got[0] for e in got)


# ---- against the test database ----------------------------------------------------------
# These take the `kb` fixture only for its per-test reset; the engine builds its own
# KnowledgeBase over the same pool.

class Tickets:
    """A pull connector whose corpus is whatever the test puts in `LIVE`."""

    LIVE: list[str] = []

    class Options(BaseModel):
        ids: list[str]

    def __init__(self, options):
        self.options = options

    def fetch(self):
        for i in self.LIVE:
            yield NodeRecord(source=self.source, external_id=i, type="note",
                             content=f"ticket {i}", slug=i)


def _engine(pool, *sources):
    return Engine.open(EngineConfig(database=PUBLIC, sources=list(sources)), pool=pool,
                       policy=LEGACY_POLICY, env={})


def test_sync_runs_one_pull_under_the_configured_name(kb, pool):
    Tickets.LIVE = ["t1", "t2"]
    eng = _engine(pool, Source(name="tickets", connector=Tickets, every="tick", enrich=False,
                               options={"ids": []}))
    res = eng.sync("tickets")
    assert (res.source, res.upserted, res.changed, res.deleted, res.errors) == ("tickets", 2, 2, 0, [])
    assert eng.kb.external_ids_for_source("tickets") == {"t1", "t2"}
    Tickets.LIVE = ["t1"]
    assert eng.sync("tickets", prune=False).deleted == 0 and eng.sync("tickets", dry_run=True).deleted == 1
    assert eng.sync("tickets").deleted == 1 and eng.kb.external_ids_for_source("tickets") == {"t1"}


def test_push_stages_an_event_that_drains_under_the_configured_name(kb, pool):
    eng = _engine(pool, Source(name="orders", connector=WEBHOOK, enrich=False))
    event_id = eng.push("orders", external_id="o1", payload={"external_id": "o1", "title": "Order 1"})
    assert isinstance(event_id, int)
    (cfg,) = eng.sources()
    res = InboxDrainService(eng.kb, pool).drain("orders", cfg.decoder, pipeline=cfg.pipeline)
    assert (res.source, res.upserted) == ("orders", 1)
    assert eng.kb.external_ids_for_source("orders") == {"o1"}
    assert eng.kb.external_ids_for_source("webhook") == set()
    eng.push("orders", external_id="o1", payload={}, event_type="delete")
    InboxDrainService(eng.kb, pool).drain("orders", cfg.decoder, pipeline=cfg.pipeline)
    assert eng.kb.external_ids_for_source("orders") == set()


def test_sync_and_push_refuse_names_that_are_not_theirs(kb, pool):
    eng = _engine(pool, Source(name="orders", connector=WEBHOOK),
                  Source(name="tickets", connector=Tickets, options={"ids": []}),
                  Source(name="parked", connector=Tickets, options={"ids": []}, enabled=False))
    for name in ("nope", "parked"):
        with pytest.raises(ValueError, match="source not configured"):
            eng.sync(name)
        with pytest.raises(ValueError, match="source not configured"):
            eng.push(name, external_id="x", payload={})
    with pytest.raises(ValueError, match="push source"):
        eng.sync("orders")
    with pytest.raises(ValueError, match="source not configured"):
        eng.push("tickets", external_id="x", payload={})


def _drain(eng, pool, name):
    cfg = next(cfg for cfg in eng.sources() if cfg.source == name)
    return InboxDrainService(eng.kb, pool).drain(name, cfg.decoder, pipeline=cfg.pipeline)


def test_one_item_under_two_source_names_is_two_nodes_or_a_path_conflict(kb, pool):
    """A node's id is derived from the source's name, so one corpus registered twice (a
    pull source to reconcile it, a push source to keep it fresh) is not one set of nodes
    maintained two ways. Where both place an item at one path the second writer is
    refused; placed elsewhere it is a second node. And a prune addresses its own source's
    name, so the pull source never reconciles what the push source wrote."""
    Tickets.LIVE = ["t1"]
    eng = _engine(pool,
                  Source(name="tickets", connector=Tickets, every="tick", enrich=False,
                         options={"ids": []}),
                  Source(name="tickets-live", connector=WEBHOOK, enrich=False))
    assert eng.sync("tickets").upserted == 1
    eng.push("tickets-live", external_id="t1", payload={"external_id": "t1"})
    refused = _drain(eng, pool, "tickets-live")
    assert refused.upserted == 0 and "a node already exists at 't1'" in refused.errors[0]
    eng.push("tickets-live", external_id="t1",
             payload={"external_id": "t1", "parent_path": "Live"})
    assert _drain(eng, pool, "tickets-live").upserted == 1
    pulled, pushed = eng.kb.get_by_path("t1"), eng.kb.get_by_path("Live.t1")
    assert (pulled.source, pushed.source) == ("tickets", "tickets-live")
    assert pulled.id != pushed.id                                # the same item, twice
    Tickets.LIVE = []
    assert eng.sync("tickets").deleted == 1
    assert eng.kb.external_ids_for_source("tickets") == set()
    assert eng.kb.external_ids_for_source("tickets-live") == {"t1"}


def test_a_staged_manifest_reconciles_a_push_source_under_its_configured_name(kb, pool):
    """The push path's reconcile: a manifest staged through the engine prunes the source
    to the ids it lists. It needs no decoder of its own, and it leaves every other
    source's nodes alone."""
    Tickets.LIVE = ["o2"]
    eng = _engine(pool,
                  Source(name="orders", connector=WEBHOOK, enrich=False),
                  Source(name="tickets", connector=Tickets, every="tick", enrich=False,
                         options={"ids": []}))
    eng.sync("tickets")
    for i in ("o1", "o2"):
        eng.push("orders", external_id=i,
                 payload={"external_id": i, "parent_path": "Orders"})
    assert _drain(eng, pool, "orders").upserted == 2
    eng.push("orders", external_id=None, payload={"ids": ["o1"], "generation": 1},
             event_type="manifest")
    res = _drain(eng, pool, "orders")
    assert (res.deleted, res.errors) == (1, [])
    assert eng.kb.external_ids_for_source("orders") == {"o1"}
    assert eng.kb.external_ids_for_source("tickets") == {"o2"}


class Slow:
    """A pull connector that records how many fetches were in flight at once."""

    source = "slow-class"
    active = 0
    peak = 0

    def __init__(self):
        self.errors = []

    def fetch(self):
        Slow.active += 1
        Slow.peak = max(Slow.peak, Slow.active)
        time.sleep(0.05)
        Slow.active -= 1
        yield from ()


def test_two_syncs_of_one_source_run_one_after_the_other(kb, pool):
    Slow.active = Slow.peak = 0
    eng = _engine(pool, Source(name="slow", connector=Slow, every="tick", enrich=False))
    threads = [threading.Thread(target=eng.sync, args=("slow",), kwargs={"dry_run": True})
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert Slow.peak == 1


def test_an_adopted_pool_survives_close(kb, pool):
    _engine(pool).close()
    assert pool.closed is False


def test_an_engines_reader_never_records_the_embedder_and_its_writer_does(kb, pool):
    """The real factory behind `Engine.embedder`, against the loopback fake: a query
    embedded with the reader leaves the database's record unwritten, and the first vector
    made by the writer records it."""
    from kb_core.embedding import QUERY_INSTRUCTION, EmbeddingIdentity
    from tests.fake_embeddings import fake_embeddings

    with fake_embeddings(model="example-local-embed") as server:
        eng = Engine.open(EngineConfig(database=PUBLIC), pool=pool, policy=LEGACY_POLICY,
                          env={"KB_INFERENCE_URL": server.url})
        assert len(eng.embedder(writes=False).embed(["tide tables"])[0]) == 1024
        assert kb.embedding_identity() is None
        eng.embedder().embed(["tide tables"])
    assert kb.embedding_identity() == EmbeddingIdentity(
        "local", "example-local-embed", 1024, QUERY_INSTRUCTION)
