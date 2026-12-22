# tests/test_entity_resolve.py
from kb_core.entity_resolve import run_once

class FullStub:
    def __init__(self, replies):
        self._r = list(replies); self.embed_calls = 0
    def embed(self, texts):
        self.embed_calls += 1
        # 'acme' family near each other; everything else far. Crude deterministic map.
        return [[1.0, 0.0] + [0.0] * 1022 if "Acme" in t else [0.0, 1.0] + [0.0] * 1022
                for t in texts]
    def complete(self, system, user, *, schema=None):
        reply = self._r.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

def test_run_once_describes_reembeds_scans_judges_and_stages(kb):
    kb.upsert_entity("Acme"); kb.upsert_entity("Acme University")
    # describe runs first (one complete per blank entity), then the merge judge
    client = FullStub(['{"description": "Acme the university"}',
                       '{"description": "Acme the university"}',
                       '{"same": true, "reason": "same uni"}'])
    res = run_once(kb, client, max_distance=0.2, top_k=5, batch=32)
    assert res["described"] == 2
    assert res["reembedded"] >= 2
    assert res["staged"] == 1
    assert len(kb.list_merge_suggestions()) == 1

def test_run_once_describes_before_reembed(kb):
    """A freshly described entity is embedded the same pass — describe precedes re-embed."""
    e = kb.upsert_entity("Acme")
    client = FullStub(['{"description": "Acme the university"}'])
    run_once(kb, client, max_distance=0.2, top_k=5, batch=32)
    assert kb.get_entity(e.node.id).description == "Acme the university"
    assert not kb.is_embed_dirty(e.node.id)

def test_run_once_routes_each_role_to_its_own_client():
    calls = {}

    class KB:
        def describe_missing_entities(self, client, limit):
            calls["describe"] = client
            return 0
        def reembed_dirty_entities(self, client, batch):
            calls["reembed"] = client
            return 0
        def find_merge_candidates(self, max_distance, top_k):
            return []
        def judge_and_stage_candidates(self, client, candidates):
            calls["judge"] = client
            return {"staged": 0, "blocked": 0}

    d, j, e = object(), object(), object()
    run_once(KB(), describe_client=d, judge_client=j, embed_client=e)
    assert calls == {"describe": d, "reembed": e, "judge": j}


# ---- provider outages: gated per role; the local steps always run --------------------

class _Remote:
    """A remote-provider completion client (describe or judge) for the outage tests."""
    def __init__(self, provider="claude-cli", replies=(), outage=False):
        self.provider = provider
        self._r = list(replies)
        self._outage = outage
        self.calls = 0

    def complete(self, system, user, *, schema=None):
        from kb_core.ingest.inference import ProviderUnavailable
        self.calls += 1
        if self._outage:
            raise ProviderUnavailable("session limit", provider=self.provider)
        return self._r.pop(0)


def _pause(kb, provider):
    from datetime import datetime, timedelta, timezone
    kb.pause_provider(provider, until=datetime.now(timezone.utc) + timedelta(hours=3),
                      reason="session limit")


def _acme_pair(kb):
    kb.upsert_entity("Acme"); kb.upsert_entity("Acme University")


def test_a_paused_describe_provider_still_reembeds_and_stages(kb):
    """Shipped routing: describe -> claude-cli, judge + embed -> local. A claude-cli pause
    must cost only the descriptions, never the embeddings or the merge suggestions."""
    _acme_pair(kb)
    _pause(kb, "claude-cli")
    describe = _Remote()
    local = FullStub(['{"same": true, "reason": "same uni"}'])
    res = run_once(kb, describe_client=describe, judge_client=local, embed_client=local,
                   max_distance=0.2, top_k=5, batch=32)
    assert describe.calls == 0
    assert res["described"] == 0 and res["reembedded"] >= 2
    assert res["staged"] == 1 and len(kb.list_merge_suggestions()) == 1
    assert res["paused"] == {"describe": "claude-cli"}


def test_a_describe_outage_pauses_its_provider_and_the_local_steps_carry_on(kb):
    _acme_pair(kb)
    describe = _Remote(outage=True)
    local = FullStub(['{"same": true, "reason": "same uni"}'])
    res = run_once(kb, describe_client=describe, judge_client=local, embed_client=local,
                   max_distance=0.2, top_k=5, batch=32)
    assert describe.calls == 1                         # the sweep stopped at the outage
    assert kb.provider_paused("claude-cli") is not None
    assert res["reembedded"] >= 2 and res["staged"] == 1
    assert res["paused"] == {"describe": "claude-cli"}


def test_a_paused_judge_provider_finds_candidates_but_judges_none(kb):
    _acme_pair(kb)
    _pause(kb, "agent")
    judge = _Remote(provider="agent")
    local = FullStub(['{"description": "Acme the university"}',
                      '{"description": "Acme the university"}'])
    res = run_once(kb, describe_client=local, judge_client=judge, embed_client=local,
                   max_distance=0.2, top_k=5, batch=32)
    assert judge.calls == 0
    assert res["candidates"] >= 1 and res["staged"] == 0 and res["blocked"] == 0
    assert kb.list_merge_suggestions() == []
    assert res["paused"] == {"judge": "agent"}


def test_a_judge_outage_pauses_its_provider_and_stages_nothing(kb):
    _acme_pair(kb)
    judge = _Remote(provider="agent", outage=True)
    local = FullStub(['{"description": "Acme the university"}',
                      '{"description": "Acme the university"}'])
    res = run_once(kb, describe_client=local, judge_client=judge, embed_client=local,
                   max_distance=0.2, top_k=5, batch=32)
    assert judge.calls == 1
    assert kb.provider_paused("agent") is not None
    assert res["candidates"] >= 1 and res["staged"] == 0
    assert kb.list_merge_suggestions() == []
    assert res["paused"] == {"judge": "agent"}


# ---- no embedder: embedding off ---------------------------------------------------------

class _CompletesOnly:
    """A completion client with no `embed` at all: what describes and judges in an install
    that has no embedder."""
    def __init__(self, replies):
        self._r = list(replies)

    def complete(self, system, user, *, schema=None):
        return self._r.pop(0)


def test_with_no_embedder_a_pass_describes_scans_and_judges_and_embeds_nothing(kb):
    """Embedding off is an install with no embedder. The re-embed step is left out, and
    it is not an outage: nothing is paused, the entities stay unembedded, and the pair
    is still found (by name) and judged."""
    a = kb.upsert_entity("Acme")
    kb.upsert_entity("Acme University")
    client = _CompletesOnly(['{"description": "Acme the university"}',
                             '{"description": "Acme the university"}',
                             '{"same": true, "reason": "same uni"}'])
    res = run_once(kb, describe_client=client, judge_client=client, embed_client=None,
                   max_distance=0.2, top_k=5, batch=32)
    assert res["described"] == 2 and res["reembedded"] == 0
    assert res["candidates"] >= 1 and res["staged"] == 1
    assert res["paused"] == {}
    assert kb.is_embed_dirty(a.node.id)                # nothing embedded it
    assert len(kb.list_merge_suggestions()) == 1


def test_with_no_embedder_the_reembed_step_is_never_called():
    calls = []

    class KB:
        def describe_missing_entities(self, client, limit):
            calls.append("describe")
            return 1
        def reembed_dirty_entities(self, client, batch):
            raise AssertionError("the re-embed ran with no embedder")
        def find_merge_candidates(self, max_distance, top_k):
            calls.append("scan")
            return []
        def judge_and_stage_candidates(self, client, candidates):
            calls.append("judge")
            return {"staged": 0, "blocked": 0}

    res = run_once(KB(), describe_client=object(), judge_client=object(), embed_client=None)
    assert calls == ["describe", "scan", "judge"]
    assert res == {"described": 1, "reembedded": 0, "candidates": 0, "staged": 0,
                   "blocked": 0, "paused": {}}


def _run_the_daemon_once(monkeypatch, tmp_path, *, config=None, **env):
    """`kb-mcp-entity-resolved` for one pass over stubs, with `KB_CONFIG` naming a file
    holding `config` when one is given. Returns (the embed client `run_once` was handed,
    how many times the engine was asked for its embedder)."""
    from types import SimpleNamespace

    import kb_core.engine as E
    import kb_core.entity_resolve_daemon as daemon

    seen = {"asked": 0}
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    monkeypatch.delenv("KB_EMBED_ENABLED", raising=False)
    monkeypatch.delenv("KB_TENANT", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if config is not None:
        path = tmp_path / "kb.toml"
        path.write_text(config, encoding="utf-8")
        monkeypatch.setenv("KB_CONFIG", str(path))
    monkeypatch.setattr(E, "open_pool", lambda dsn, **_kw: object())
    monkeypatch.setattr(E, "migrate_pool", lambda p, **_kw: None)
    monkeypatch.setattr(E, "KnowledgeBase", lambda p, r, **_kw: object())
    monkeypatch.setattr(E, "default_registry", lambda: object())
    monkeypatch.setattr(daemon, "InferenceRouter", lambda env, *, pool=None: SimpleNamespace(
        describe=lambda: "test", client_for=lambda task: object()))

    embedder = object()

    def asked(self, **_kw):
        seen["asked"] += 1
        return embedder

    monkeypatch.setattr(E.Engine, "embedder", asked)

    def one_pass(kb, **clients):
        seen["embed_client"] = clients["embed_client"]
        return {"described": 0, "reembedded": 0, "candidates": 0, "staged": 0,
                "blocked": 0, "paused": {}}

    monkeypatch.setattr(daemon, "run_once", one_pass)

    def stop(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(daemon.time, "sleep", stop)
    daemon.main()
    assert seen["embed_client"] is None or seen["embed_client"] is embedder
    return seen["embed_client"], seen["asked"]


_PASSES_ON = '[database]\nschema = "public"\n[enrichment]\nllm_passes = true\n'


def test_the_daemon_builds_no_embedder_with_embedding_off(monkeypatch, tmp_path, capsys):
    """Off in a `kb.toml`, left out of one (which is off), and off by the variable in an
    install with no `kb.toml`: the engine is never asked for its embedder, so nothing
    reads a remote embedder's key, and the pass gets no embed client."""
    for config, env in ((_PASSES_ON + "[embedding]\nenabled = false\n", {}),
                        (_PASSES_ON, {}),
                        (None, {"KB_EMBED_ENABLED": "0"})):
        monkeypatch.delenv("KB_CONFIG", raising=False)
        assert _run_the_daemon_once(monkeypatch, tmp_path, config=config, **env) == (None, 0)
        out = capsys.readouterr().out
        assert "[entity-resolved] embedding is off" in out
        assert "described=0 reembedded=0 candidates=0" in out


def test_the_daemon_builds_its_embedder_with_embedding_on(monkeypatch, tmp_path,
                                                         never_written):
    """An install with no `kb.toml` that says nothing still embeds, as it always has, and
    so does a `kb.toml` that turns embedding on."""
    for config in (None, _PASSES_ON + "[embedding]\nenabled = true\n"):
        monkeypatch.delenv("KB_CONFIG", raising=False)
        client, asked = _run_the_daemon_once(monkeypatch, tmp_path, config=config)
        assert client is not None and asked == 1
        assert "[entity-resolved] up" in never_written("embedding is off").out
