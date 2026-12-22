"""`[enrichment] llm_passes = false`: an install that embeds and searches and runs no LLM pass.

With the switch off the ingest daemon builds its embedder and nothing else that talks to a
model: it reads no enrichment file and no prompt, builds no completion client and gates its
enrich lane only on the embedder's provider. The three daemons that exist only to run model
calls (re-analysis, entity resolution, consolidation) refuse to start, in one line naming
the setting, before anything is written to the database.

Off is what a `kb.toml` that leaves the key out gets, and what a config built in code
gets. With the switch on, which is a file that writes `true` and every install with no
`kb.toml`, each of these is called exactly as it was before the key existed."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from kb_core import engine as E
from kb_core.config import load_config
from kb_core.ingest import daemon as D
from kb_core.ingest.embedding import EmbeddingEnricher
from tests.test_ingest_daemon_agent import _wire_ingest_main

OFF = '[database]\nschema = "public"\n[enrichment]\nllm_passes = false\n'
ON = OFF.replace("false", "true")
# A `kb.toml` that does not mention the switch: off, the model's default.
LEFT_OUT = '[database]\nschema = "public"\n'

# The daemons that only make model calls, with the label each prints its lines under.
MODEL_DAEMONS = [
    ("kb_core.analysis.daemon", "reanalyzed"),
    ("kb_core.entity_resolve_daemon", "entity-resolved"),
    ("kb_core.consolidate_daemon", "consolidated"),
]


def _unreadable_enrichment(tmp_path) -> str:
    """An enrichment file that stops anything that reads it: not TOML at all."""
    path = tmp_path / "enrichment.toml"
    path.write_text("[[pass]\nthis is not toml", encoding="utf-8")
    return str(path)


def _no_passes_loaded(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("the enrichment passes were loaded")
    monkeypatch.setattr(D, "load_passes", refuse)


# ---- the ingest daemon ------------------------------------------------------------------

def test_the_enrichers_are_the_embedder_alone_and_no_enrichment_file_is_read(
        tmp_path, monkeypatch):
    env = {"KB_ENRICHMENT_CONFIG": _unreadable_enrichment(tmp_path)}
    _no_passes_loaded(monkeypatch)
    monkeypatch.setattr(D, "InferenceRouter", lambda *_a, **_k: pytest.fail("a router was built"))
    enrichers = D._build_enrichers(env, llm_passes=False)
    assert [type(e) for e in enrichers] == [EmbeddingEnricher]
    assert D._build_enrichers({**env, "KB_EMBED_ENABLED": "0"}, llm_passes=False) == []


def test_the_enrich_lane_is_gated_on_the_embedder_alone(tmp_path, monkeypatch):
    """No pass rides a provider, so the gate is what an enrichment file without passes
    gave before: the embedder's provider when it is remote, else the fallback."""
    _no_passes_loaded(monkeypatch)
    env = {"KB_ENRICHMENT_CONFIG": _unreadable_enrichment(tmp_path)}
    assert D.enrich_gate_providers(env, None, llm_passes=False) == ("claude-cli",)


def test_promotion_builds_no_meaning_gate_and_reads_no_prompt(kb, pool, monkeypatch):
    """The meaning gate is a completion call. With the switch off it is not built, and
    its prompt is not resolved at start, whatever `KB_INSTANCE_MEANING_GATE` says."""
    handed: list = []

    class _Worker:
        def __init__(self, kb_, *, inference_client, **_kw):
            handed.append(inference_client)

        def run(self):
            return 0

    monkeypatch.setattr(D, "EntityPromotionWorker", _Worker)
    monkeypatch.setattr(D, "InferenceRouter", lambda *_a, **_k: pytest.fail("a router was built"))
    monkeypatch.setattr(kb, "prompt", lambda name: pytest.fail(f"prompt {name} was read"))
    jobs = {j.name: j for j in D.build_jobs(kb, pool, [], enrichers=[], log=lambda _: None,
                                            env={"KB_INSTANCE_MEANING_GATE": "on"},
                                            llm_passes=False)}
    jobs["promotion"].run()
    assert handed == [None]


def _wire_with_switch(monkeypatch, tmp_path, config: str | None):
    """`_wire_ingest_main`, with fakes that take the switch, and `KB_CONFIG` naming a file
    holding `config` (no file at all when None)."""
    seen, pool = _wire_ingest_main(monkeypatch, receiver="0")
    monkeypatch.delenv("KB_TENANT", raising=False)
    if config is None:
        monkeypatch.delenv("KB_CONFIG", raising=False)
    else:
        path = tmp_path / "kb.toml"
        path.write_text(config, encoding="utf-8")
        monkeypatch.setenv("KB_CONFIG", str(path))

    def build_enrichers(env, *, phase, policy, pool=None, kb=None, **switch):
        seen["enrichers_switch"] = switch
        return ["embedder"]

    def gate(env, policy, **switch):
        seen["gate_switch"] = switch
        return ("claude-cli",)

    def build_jobs(kb_, pool_, sources, *, enrichers, kick_enrich, gate_providers, env,
                   **switch):
        seen["jobs_switch"] = switch
        return []

    monkeypatch.setattr(D, "_build_enrichers", build_enrichers)
    monkeypatch.setattr(D, "enrich_gate_providers", gate)
    monkeypatch.setattr(D, "build_jobs", build_jobs)
    return seen


@pytest.mark.parametrize("config", [OFF, LEFT_OUT], ids=["written-false", "left-out"])
def test_ingest_main_hands_the_switch_to_every_piece_that_would_call_a_model(
        monkeypatch, tmp_path, config):
    seen = _wire_with_switch(monkeypatch, tmp_path, config)
    D.main()
    off = {"llm_passes": False}
    assert seen["enrichers_switch"] == seen["gate_switch"] == seen["jobs_switch"] == off


@pytest.mark.parametrize("config", [None, ON], ids=["no-kb-toml", "written-true"])
def test_ingest_main_with_the_switch_on_calls_everything_as_before(monkeypatch, tmp_path,
                                                                   config):
    seen = _wire_with_switch(monkeypatch, tmp_path, config)
    D.main()
    assert seen["enrichers_switch"] == seen["gate_switch"] == seen["jobs_switch"] == {}


# ---- the daemons that only call models --------------------------------------------------

@pytest.mark.parametrize("module,label", MODEL_DAEMONS, ids=[m[1] for m in MODEL_DAEMONS])
def test_a_model_daemon_refuses_the_switch_off_before_it_migrates(module, label, tmp_path,
                                                                  monkeypatch, never_written):
    path = tmp_path / "kb.toml"
    path.write_text(OFF, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KB_TENANT", raising=False)
    monkeypatch.setenv("KB_CONFIG", str(path))
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://u:p@localhost:1/unused")
    monkeypatch.setattr("sys.argv", [label])
    closed: list[bool] = []
    monkeypatch.setattr(E, "open_pool",
                        lambda *a, **k: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("migrated"))
    monkeypatch.setattr(E, "KnowledgeBase", lambda *a, **k: pytest.fail("built a KnowledgeBase"))
    with pytest.raises(SystemExit) as exc:
        importlib.import_module(module).main()
    assert exc.value.code == 1
    assert closed == [True]
    captured = never_written("postgresql")
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"[{label}] config: enrichment.llm_passes: ")
    assert str(path.resolve()) in lines[0]


@pytest.mark.parametrize("config", [None, ON], ids=["no-kb-toml", "written-true"])
def test_with_the_switch_on_the_engine_says_so_without_resolving_a_legacy_config(
        config, tmp_path, monkeypatch):
    """The daemons ask the engine; an install with no kb.toml has no way to turn the
    switch off, so its config is not resolved to find out."""
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: object())
    env = {"KB_DATABASE_URL": "postgresql://u:p@localhost:1/unused"}
    if config is not None:
        path = tmp_path / "kb.toml"
        path.write_text(config, encoding="utf-8")
        env["KB_CONFIG"] = str(path)
    else:
        monkeypatch.setattr(E, "load_config", lambda **_k: pytest.fail("a config was resolved"))
    engine = E.Engine.open(env=env)
    assert engine.llm_passes is True
    E.require_llm_passes(engine, "reanalyzed")             # returns: nothing to refuse


def test_the_switch_reaches_an_engine_built_from_a_config_in_code(monkeypatch):
    from kb_core.config import Database, EngineConfig, Enrichment, Secret
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: SimpleNamespace(close=lambda: None))
    config = EngineConfig(database=Database(url=Secret.value("postgresql://unused"),
                                            schema="public"),
                          enrichment=Enrichment(llm_passes=False))
    engine = E.Engine.open(config)
    assert engine.llm_passes is False
    with pytest.raises(SystemExit):
        E.require_llm_passes(engine, "reanalyzed")
    assert load_config(env={}).config.enrichment.llm_passes is True


def test_the_passes_are_off_until_a_config_turns_them_on_and_on_with_no_config(
        tmp_path, monkeypatch, capsys, entry_point_logging):
    """Who gets which default. A config built in code and a `kb.toml` that leaves the key
    out make no completion call until they say what answers one, so both are off, and a
    daemon that only calls models refuses such a file by name. An engine opened with no
    config at all is an install from before the key existed, whose passes always ran: on,
    known without resolving anything."""
    from kb_core.config import Database, EngineConfig, Enrichment, Secret
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: SimpleNamespace(close=lambda: None))
    database = Database(url=Secret.value("postgresql://unused"), schema="public")

    assert EngineConfig().enrichment.llm_passes is False
    assert E.Engine.open(EngineConfig(database=database)).llm_passes is False
    stated = EngineConfig(database=database, enrichment=Enrichment(llm_passes=True))
    assert E.Engine.open(stated).llm_passes is True

    path = tmp_path / "kb.toml"
    path.write_text(LEFT_OUT, encoding="utf-8")
    env = {"KB_DATABASE_URL": "postgresql://u:p@localhost:1/unused", "KB_CONFIG": str(path)}
    left_out = E.Engine.open(env=env)
    assert left_out.llm_passes is False
    with pytest.raises(SystemExit) as stopped:
        E.require_llm_passes(left_out, "reanalyzed")
    assert stopped.value.code == 1
    assert f"enrichment.llm_passes: is false in {path}" in capsys.readouterr().err

    monkeypatch.setattr(E, "load_config", lambda **_k: pytest.fail("a config was resolved"))
    bare = E.Engine.open(env={"KB_DATABASE_URL": "postgresql://u:p@localhost:1/unused"})
    assert bare.llm_passes is True
    E.require_llm_passes(bare, "reanalyzed")                # returns: nothing to refuse
