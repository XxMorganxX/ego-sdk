"""The five enrichment passes check their reply before they write.

A reply that cannot be used (not JSON, a key the code reads missing, a value of the wrong
JSON type) raises MalformedReply from `LLMEnricher.enrich` before its pass writes anything,
and is recorded as one `reply_malformed` row. A note's earlier class votes and links are
cleared only beside the valid reply that replaces them, so a bad reply leaves them in
place, and the class list each prompt sees is what it was when they were cleared first.
"""
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb_core.domain import NodePatch, NodeRecord
from kb_core.entities import BELONGS_TO, ENTITY_CLASS
from kb_core.ingest.anthropic_client import AnthropicInferenceClient
from kb_core.ingest.embedding import EmbeddingEnricher
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.inference import HTTPInferenceClient
from kb_core.ingest.llm import LLMEnricher, LLMPass
from kb_core.reply import MalformedReply

SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"


class Scripted:
    """Records (system, user, schema) and returns scripted replies in order."""

    def __init__(self, replies):
        self.calls = []
        self._replies = list(replies)

    def complete(self, system_prompt, user_prompt, *, schema=None):
        self.calls.append((system_prompt, user_prompt, schema))
        return self._replies.pop(0)


class Identified(Scripted):
    provider = "claude-cli"
    model = "m1"


class FakeEmbeddingClient:
    def __init__(self, dim=1024):
        self.calls = []
        self._dim = dim

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[0.0] * self._dim for _ in texts]


def _shipped(name):
    return json.loads((SCHEMAS / f"{name}.json").read_text(encoding="utf-8"))


def _passes():
    return {
        "entity_gate": LLMPass("entity_gate", "gate", "GATE {content}",
                               target="entity_gate", schema=_shipped("entity_gate")),
        "discover_classes": LLMPass("discover_classes", "discover", "DISCOVER {entity_classes}",
                                    target="entity_classes",
                                    schema=_shipped("entity_classes")),
        "classify_memory": LLMPass("classify_memory", "classify", "CLASSIFY {entity_classes}",
                                   target="classify", schema=_shipped("classify")),
        "extract_entities": LLMPass("extract_entities", "extract", "EXTRACT {content}",
                                    target="entities", schema=_shipped("entities")),
        "doc_kind": LLMPass("doc_kind", "kind", "KIND {content}",
                            target="doc_kind", schema=_shipped("doc_kind")),
    }


ORDER = ["entity_gate", "discover_classes", "classify_memory", "extract_entities", "doc_kind"]

GOOD = {
    "entity_gate": '{"noise": false, "stale": false, "reason": "a real note"}',
    "discover_classes": '{"classes": [{"name": "aaa topic", "status": "existing"}]}',
    "classify_memory": '{"classes": ["alpha"]}',
    "extract_entities": ('{"entities": [{"name": "Acme", "types": ["company"], '
                         '"confidence": 0.9}]}'),
    "doc_kind": '{"kind": "memo"}',
}


def _note(kb, ext="n1", content="Acme shipped the Orchard release"):
    return kb.upsert(NodeRecord(source="notes", external_id=ext, type="note",
                                content=content, slug=ext, title="T"))


def _seed(kb, pool, node, *, noise=False):
    """One promoted and one unpromoted instance candidate, one unpromoted class vote
    (`aaa topic`), one belongs_to link (to the active class `alpha`), doc_kind `memo`,
    and, when asked, a noise flag with its reason. Returns the reloaded node."""
    alpha = kb.upsert_entity_class("alpha", active=True)
    kb.upsert_entity_class("aaa topic", active=False)
    kb.stage_entity_candidate(node.id, "company", "Acme", confidence=0.9)
    kb.stage_entity_candidate(node.id, "company", "Orchard", confidence=0.6)
    with pool.connection() as conn:
        conn.execute("UPDATE entity_candidates SET promoted = true "
                     "WHERE memory_id = %s AND normalized_name = 'acme'", (node.id,))
    kb.stage_entity_candidate(node.id, ENTITY_CLASS, "aaa topic")
    kb.link_entity(node.id, alpha.node.id, BELONGS_TO)
    kb.update(node.id, NodePatch(doc_kind="memo"))
    if noise:
        kb.set_entity_eligible(node.id, False, reason="mashed keys")
    return kb.get(node.id)


def _snapshot(pool, node_id):
    with pool.connection() as conn:
        cands = conn.execute(
            "SELECT entity_type, normalized_name, promoted FROM entity_candidates "
            "WHERE memory_id = %s ORDER BY entity_type, normalized_name", (node_id,)).fetchall()
        links = conn.execute(
            "SELECT entity_id, link_type FROM entity_links WHERE memory_id = %s "
            "ORDER BY entity_id, link_type", (node_id,)).fetchall()
        row = conn.execute(
            "SELECT doc_kind, entity_eligible, entity_skip_reason, dead_at FROM nodes "
            "WHERE id = %s", (node_id,)).fetchone()
    return ([tuple(r.values()) for r in cands], [tuple(r.values()) for r in links],
            tuple(row.values()))


def _class_votes(pool, node_id):
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT normalized_name FROM entity_candidates WHERE memory_id = %s "
            "AND entity_type = %s AND promoted = false ORDER BY normalized_name",
            (node_id, ENTITY_CLASS)).fetchall()
    return [r["normalized_name"] for r in rows]


def _instances(pool, node_id):
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT normalized_name, promoted FROM entity_candidates WHERE memory_id = %s "
            "AND entity_type <> %s ORDER BY normalized_name", (node_id, ENTITY_CLASS)).fetchall()
    return [(r["normalized_name"], r["promoted"]) for r in rows]


def _linked(pool, node_id):
    """The classes the note belongs_to, by name."""
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT e.canonical_name FROM entity_links l JOIN entities e "
            "ON e.node_id = l.entity_id WHERE l.memory_id = %s AND l.link_type = %s "
            "ORDER BY e.canonical_name", (node_id, BELONGS_TO)).fetchall()
    return [r["canonical_name"] for r in rows]


BAD = {
    "entity_gate": ["not json at all", "{}", '{"noise": "true", "stale": false}'],
    "discover_classes": ["not json at all", "{}", '{"classes": "people"}',
                         '{"classes": [{"label": "x"}]}'],
    "classify_memory": ["not json at all", "{}", '{"classes": "people"}'],
    "extract_entities": ["not json at all", "{}", '{"entities": {"name": "Acme"}}',
                         '{"entities": [{"entity": "Acme", "types": ["company"]}]}',
                         '{"entities": [{}]}'],
    "doc_kind": ["not json at all", "{}", '{"kind": 7}'],
}


@pytest.mark.parametrize("name,bad", [(n, b) for n in ORDER for b in BAD[n]])
def test_a_bad_reply_from_any_pass_writes_nothing_and_records_one_row(kb, pool, name, bad):
    node = _seed(kb, pool, _note(kb), noise=(name == "entity_gate"))
    before = _snapshot(pool, node.id)
    client = Scripted([bad])

    with pytest.raises(MalformedReply) as caught:
        LLMEnricher(client, [_passes()[name]]).enrich(node, kb)

    assert caught.value.call == name
    assert _snapshot(pool, node.id) == before
    rows = kb.ingest_log(event="reply_malformed")
    assert len(rows) == 1
    assert rows[0]["detail"]["call"] == name
    assert rows[0]["detail"]["subject"] == str(node.id)
    assert len(client.calls) == 1


def test_an_extraction_reply_without_entities_keeps_every_instance_candidate(kb, pool):
    node = _seed(kb, pool, _note(kb))
    before = _instances(pool, node.id)
    assert before == [("acme", True), ("orchard", False)]
    for bad in ("{}", '{"entities": null}', "[]", '{"entitys": []}'):
        with pytest.raises(MalformedReply):
            LLMEnricher(Scripted([bad]),
                        [_passes()["extract_entities"]]).enrich(node, kb)
        assert _instances(pool, node.id) == before


def test_an_empty_entities_list_is_valid_and_prunes(kb, pool):
    node = _seed(kb, pool, _note(kb))
    LLMEnricher(Scripted(['{"entities": []}']),
                [_passes()["extract_entities"]]).enrich(node, kb)
    assert _instances(pool, node.id) == []


def test_a_bad_discovery_reply_keeps_the_votes_and_links(kb, pool):
    node = _seed(kb, pool, _note(kb))
    p = _passes()
    client = Scripted(['{"classes": "people"}', GOOD["classify_memory"]])
    with pytest.raises(MalformedReply):
        LLMEnricher(client, [p["discover_classes"], p["classify_memory"]]).enrich(node, kb)
    assert len(client.calls) == 1
    assert _class_votes(pool, node.id) == ["aaa topic"]
    assert _linked(pool, node.id) == ["alpha"]


def test_a_bad_classification_reply_keeps_the_links_and_the_new_votes(kb, pool):
    node = _seed(kb, pool, _note(kb))
    p = _passes()
    client = Scripted(['{"classes": [{"name": "zzz topic", "status": "new"}]}',
                       '{"classes": "alpha"}'])
    with pytest.raises(MalformedReply) as caught:
        LLMEnricher(client, [p["discover_classes"], p["classify_memory"]]).enrich(node, kb)
    assert caught.value.call == "classify_memory"
    assert _class_votes(pool, node.id) == ["zzz topic"]      # the old vote went with discovery
    assert _linked(pool, node.id) == ["alpha"]               # the link it would replace stays


def test_the_class_list_is_what_it_was_before_the_deletes_moved(kb, pool):
    node = _note(kb)
    other = _note(kb, ext="n2", content="another note")
    alpha = kb.upsert_entity_class("alpha", active=True)
    beta = kb.upsert_entity_class("beta", active=True)
    kb.upsert_entity_class("aaa topic", active=False)
    kb.upsert_entity_class("zzz topic", active=False)
    kb.link_entity(node.id, alpha.node.id, BELONGS_TO)
    kb.link_entity(other.id, beta.node.id, BELONGS_TO)
    kb.stage_entity_candidate(node.id, ENTITY_CLASS, "aaa topic")
    kb.stage_entity_candidate(other.id, ENTITY_CLASS, "zzz topic")
    node = kb.get(node.id)
    client = Scripted([GOOD[n] for n in ORDER])

    LLMEnricher(client, [_passes()[n] for n in ORDER]).enrich(node, kb)

    discover = client.calls[1][1]
    classify = client.calls[2][1]
    assert discover.startswith("DISCOVER") and classify.startswith("CLASSIFY")
    # The note's own link and vote are left out until they are replaced...
    assert discover.index("- beta") < discover.index("- alpha")
    assert discover.index("- zzz topic") < discover.index("- aaa topic")
    # ...and the vote discovery just staged is counted, the link not yet replaced is not.
    assert classify.index("- beta") < classify.index("- alpha")
    assert classify.index("- aaa topic") < classify.index("- zzz topic")


def test_the_texts_true_and_false_are_refused_as_gate_flags(kb, pool):
    node = kb.get(_note(kb).id)
    kb.set_entity_eligible(node.id, False, reason="mashed keys")
    node = kb.get(node.id)
    gate = _passes()["entity_gate"]
    for reply, where in (('{"noise": "false", "stale": "false"}', "noise"),
                         ('{"noise": false}', "stale"),
                         ('{"stale": false}', "noise")):
        with pytest.raises(MalformedReply) as caught:
            LLMEnricher(Scripted([reply]), [gate]).enrich(node, kb)
        assert caught.value.where == where
        assert kb.get(node.id).entity_eligible is False
    LLMEnricher(Scripted(['{"noise": false, "stale": false}']), [gate]).enrich(node, kb)
    assert kb.get(node.id).entity_eligible is True


def test_a_fenced_reply_is_accepted_by_every_pass(kb, pool):
    kb.upsert_entity_class("alpha", active=True)
    bare = kb.get(_note(kb, ext="bare").id)
    fenced = kb.get(_note(kb, ext="fenced").id)
    passes = [_passes()[n] for n in ORDER]

    LLMEnricher(Scripted([GOOD[n] for n in ORDER]), passes).enrich(bare, kb)
    LLMEnricher(Scripted([f"```json\n{GOOD[n]}\n```" for n in ORDER]),
                passes).enrich(fenced, kb)

    a, b = _snapshot(pool, bare.id), _snapshot(pool, fenced.id)
    assert a[0] == b[0] and a[0]                   # candidate rows
    assert a[1] == b[1] and a[1]                   # links
    assert a[2][0] == b[2][0] == "memo"            # doc_kind


def test_an_extraction_pass_before_the_discovery_pass_keeps_the_votes_it_staged(kb, pool):
    # A host may order extraction before discovery. The votes go with the first valid
    # reply of a pass that stages votes (here extraction, which votes for each type it
    # names), so the later discovery reply does not delete what extraction just staged.
    # No pass of this run links, so that first valid reply clears the old link too.
    node = _seed(kb, pool, _note(kb))
    p = _passes()
    client = Scripted([
        '{"entities": [{"name": "Acme", "types": ["company"], "confidence": 0.9}]}',
        '{"classes": [{"name": "zzz topic", "status": "new"}]}',
    ])
    LLMEnricher(client, [p["extract_entities"], p["discover_classes"]]).enrich(node, kb)
    assert _class_votes(pool, node.id) == ["company", "zzz topic"]
    assert _linked(pool, node.id) == []


def test_a_pass_without_a_shape_is_not_checked(kb):
    node = _note(kb)
    passes = [LLMPass("summary", "s", "{content}", target="summary"),
              LLMPass("tags", "s", "{summary}", target="tags")]
    LLMEnricher(Scripted(["a short summary", "alpha, beta"]), passes).enrich(node, kb)
    got = kb.get(node.id)
    assert got.summary == "a short summary"
    assert got.tags == ["alpha", "beta"]


def test_a_pass_without_a_shape_does_not_reset_the_count_of_bad_replies(kb):
    passes = [LLMPass("summary", "s", "{content}", target="summary"),
              _passes()["doc_kind"]]
    client = Identified(["a summary", "not json"] * 10)
    enricher = LLMEnricher(client, passes)
    brakes = []
    for i in range(10):
        node = _note(kb, ext=f"b{i}")
        with pytest.raises(MalformedReply) as caught:
            enricher.enrich(node, kb)
        brakes.append(caught.value.brake)
    assert brakes == [False] * 9 + [True]
    assert kb.provider_paused("claude-cli") is not None


def test_what_earlier_passes_wrote_stays_after_a_later_bad_reply(kb):
    node = _note(kb)
    passes = [LLMPass("summary", "s", "{content}", target="summary"), _passes()["doc_kind"]]
    with pytest.raises(MalformedReply) as caught:
        LLMEnricher(Scripted(["a short summary", "not json"]), passes).enrich(node, kb)
    assert kb.get(node.id).summary == "a short summary"
    assert caught.value.report["passes"] == ["summary"]


def test_the_failure_names_the_place_and_never_the_value(kb, capsys):
    node = _note(kb)
    reply = '{"entities": [{"name": "SECRET-WORD", "types": "SECRET-WORD"}]}'
    with pytest.raises(MalformedReply) as caught:
        LLMEnricher(Identified([reply]), [_passes()["extract_entities"]]).enrich(node, kb)
    assert str(caught.value) == (
        "extract_entities on claude-cli:m1: entities[0].types: expected a list")
    rows = kb.ingest_log(event="reply_malformed")
    assert len(rows) == 1
    assert "SECRET-WORD" not in json.dumps(rows[0]["detail"])
    out = capsys.readouterr()
    assert "SECRET-WORD" not in out.out + out.err


def test_a_note_whose_pass_keeps_failing_has_a_vector_from_the_first_try_and_ends_done(
        kb, pool):
    node = _note(kb)
    kb.stage_entity_candidate(node.id, "company", "Acme", confidence=0.9)
    with pool.connection() as conn:
        conn.execute("UPDATE entity_candidates SET promoted = true "
                     "WHERE memory_id = %s AND normalized_name = 'acme'", (node.id,))
    kb.flag_stale_enrichment()
    p = _passes()
    client = Identified([GOOD["entity_gate"], "{}"] * 3)
    worker = EnrichmentWorker(kb, [
        LLMEnricher(client, [p["entity_gate"], p["extract_entities"], p["doc_kind"]]),
        EmbeddingEnricher(FakeEmbeddingClient())])

    def _state():
        with pool.connection() as conn:
            return conn.execute(
                "SELECT enrichment_status, embedding IS NOT NULL AS embedded, "
                "attempted_class_hash FROM nodes WHERE id = %s", (node.id,)).fetchone()

    assert worker.run() == 1
    first = _state()
    assert first["enrichment_status"] == "failed" and first["embedded"] is True
    assert len(kb.ingest_log(event="reply_malformed")) == 1

    for _ in range(2):
        assert kb.requeue_transient_failures(base_backoff=timedelta(0)) == 1
        assert worker.run() == 1

    last = _state()
    assert last["enrichment_status"] == "done"
    assert len(kb.ingest_log(event="reply_malformed")) == 3
    assert len(client.calls) == 6                  # the document-kind pass was never asked
    assert last["attempted_class_hash"] is not None
    assert ("acme", True) in _instances(pool, node.id)


# --- the clients report a reply cut off at the token limit ----------------------------

def _fake_chat(monkeypatch, body):
    payload = json.dumps(body).encode()

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return payload

        def close(self):
            pass

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: _Resp())


def test_the_local_client_refuses_a_reply_the_server_says_was_cut_off(monkeypatch):
    _fake_chat(monkeypatch, {"reply": '{"a"', "truncated": True})
    client = HTTPInferenceClient("http://inference.example.com")
    with pytest.raises(MalformedReply) as caught:
        client.complete("s", "u", schema={"type": "object"})
    assert caught.value.cut_off is True
    assert client.complete("s", "u") == '{"a"'

    _fake_chat(monkeypatch, {"reply": '{"a"', "truncated": False})
    assert client.complete("s", "u", schema={"type": "object"}) == '{"a"'


def _anthropic(stop_reason):
    resp = SimpleNamespace(content=[SimpleNamespace(type="text", text='{"a"')],
                           stop_reason=stop_reason)
    fake = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: resp))
    return AnthropicInferenceClient(client=fake)


def test_the_anthropic_client_refuses_a_reply_stopped_at_the_token_limit():
    with pytest.raises(MalformedReply) as caught:
        _anthropic("max_tokens").complete("s", "u", schema={"type": "object"})
    assert caught.value.cut_off is True
    assert _anthropic("max_tokens").complete("s", "u") == '{"a"'
    assert _anthropic("end_turn").complete("s", "u", schema={"type": "object"}) == '{"a"'
