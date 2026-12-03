"""A bad reply to the concept labeller, the area labeller or the curation parser.

The two labellers fall back as they always have (a carried concept keeps its label, a new
one gets a placeholder; an area gets a placeholder name), count the failure per run, and
an applied pass now records each bad reply as one `reply_malformed` row; a preview still
writes nothing. The curation parser reads `ops` through the same check, so a reply without
it is a bad reply, not "no ops".

Every client here is scripted: no test asks a model. Names and notes are invented."""
import pytest

from kb_core.concept_curation import parse_curation
from kb_core.concept_judge import parse_concept
from kb_core.consolidate import _label, _name_lobe, _record_bad_replies, run_once
from kb_core.domain import NodeRecord
from kb_core.entities import MENTIONS
from kb_core.reply import MalformedReply, watch


class NotJson:
    """Every completion is text that is not JSON; embeddings work."""

    def complete(self, system, user, *, schema=None):
        return "not json"

    def embed(self, texts):
        return [[1.0] + [0.0] * 1023 for _ in texts]


def _seed_one_cluster(kb):
    """One cluster of three notes around two entities (as test_consolidate_label_failures
    seeds it)."""
    ents = [kb.upsert_entity(e, categories=["tool"]) for e in ("AlphaRepo", "AlphaPerson")]
    for i in range(3):
        m = kb.upsert(NodeRecord(source="agent", external_id=f"a{i}", type="note",
                                 content="note about AlphaRepo", slug=f"a{i}",
                                 title=f"a{i}"))
        vec = [0.0] * 1024
        vec[0] = 1.0
        kb.set_embedding(m.id, vec, embedded_hash=f"ha{i}")
        for ent in ents:
            kb.link_entity(m.id, ent.node.id, MENTIONS, weight=0.9)


def _bad_rows(kb, call):
    return [r for r in kb.ingest_log(event="reply_malformed", limit=500)
            if r["detail"]["call"] == call]


def test_coherent_given_as_text_is_not_a_verdict():
    with pytest.raises(MalformedReply) as e:
        parse_concept('{"coherent": "false", "name": "x", "kind": "topic", '
                      '"description": ""}')
    assert e.value.where == "coherent"
    assert e.value.expected == "true or false"


def test_a_null_name_is_refused_and_a_null_description_is_empty():
    with pytest.raises(MalformedReply) as e:
        parse_concept('{"coherent": true, "name": null}')
    assert e.value.where == "name"
    assert parse_concept('{"coherent": true, "name": " Acme ", "kind": null, '
                         '"description": null}') == {
        "coherent": True, "name": "Acme", "kind": "other", "description": ""}


def test_an_incoherent_verdict_needs_no_name():
    # A mixed bag has nothing to be named by; the verdict is still a verdict.
    for reply in ('{"coherent": false, "name": null, "kind": "other", "description": ""}',
                  '{"coherent": false}'):
        assert parse_concept(reply) == {
            "coherent": False, "name": "", "kind": "other", "description": ""}
    # A name of the wrong type is still refused, whatever the verdict.
    with pytest.raises(MalformedReply) as e:
        parse_concept('{"coherent": false, "name": 7}')
    assert (e.value.where, e.value.expected) == ("name", "text")
    with pytest.raises(MalformedReply) as e:
        parse_concept('{"coherent": true}')
    assert (e.value.where, e.value.expected) == ("name", "text")


def test_an_incoherent_verdict_with_a_null_name_discards_and_holds_the_cluster(kb):
    # Through a whole applied pass: the cluster is discarded and held with one strike, as
    # before replies were checked, no bad reply is recorded, and the reply, which has the
    # shape asked for, clears the route's count of bad replies like any usable one.
    _seed_one_cluster(kb)
    for _ in range(9):
        _bad_on_the_route()
    client = _Routed('{"coherent": false, "name": null, "kind": "other", '
                     '"description": ""}')
    r = run_once(kb, client, min_memories=3)
    assert client.calls == 1
    assert r["label_failures"] == 0
    assert r["kept"] == 0 and r["discarded"] == 1
    with kb._pool.connection() as conn:
        rows = conn.execute("SELECT status, incoherent_strikes FROM concepts").fetchall()
    assert [(row["status"], row["incoherent_strikes"]) for row in rows] == [("retired", 1)]
    assert kb.ingest_log(event="reply_malformed") == []
    assert _bad_on_the_route().brake is False
    assert kb.provider_paused("claude-cli") is None


def test_a_bad_label_reply_keeps_the_previous_label_and_is_not_a_verdict():
    errs: list = []
    label = _label(NotJson(), {"entities": [("A", None)], "memories": []},
                   {"name": "Alpha project", "kind": "project", "description": "d"},
                   errors=errs)
    assert label == {"coherent": True, "name": "Alpha project", "kind": "project",
                     "description": "d"}
    assert len(errs) == 1
    assert isinstance(errs[0], MalformedReply)
    assert errs[0].call == "concept_label"


def test_an_applied_pass_records_each_bad_label_reply_and_a_preview_records_none(kb):
    _seed_one_cluster(kb)
    r = run_once(kb, NotJson(), min_memories=3)
    assert r["label_failures"] >= 1
    with kb._pool.connection() as conn:
        stored = conn.execute("SELECT stats FROM concept_runs WHERE id = %s",
                              (r["run_id"],)).fetchone()["stats"]
    assert stored["label_failures"] == r["label_failures"]
    rows = _bad_rows(kb, "concept_label")
    assert len(rows) == r["label_failures"]
    assert all(row["detail"]["reason"] == "reply: expected JSON" for row in rows)

    with kb._pool.connection() as conn:
        conn.execute("TRUNCATE ingest_log")
    preview = run_once(kb, NotJson(), min_memories=3, apply=False)
    assert preview["label_failures"] >= 1          # the preview did ask, and failed
    assert kb.ingest_log(event="reply_malformed") == []


def test_a_bad_area_reply_is_a_failed_call():
    errs: list = []
    assert _name_lobe(NotJson(), [{"name": "Garden plans", "kind": "project",
                                   "description": "", "members": []}],
                      system="S", errors=errs) is None
    assert isinstance(errs[0], MalformedReply)
    assert errs[0].call == "lobe_label"


def test_an_unknown_op_is_refused_without_quoting_it():
    with pytest.raises(ValueError) as e:
        parse_curation('{"ops": [{"op": "SECRET-WORD"}]}')
    assert not isinstance(e.value, MalformedReply)
    assert "SECRET-WORD" not in str(e.value)
    with pytest.raises(MalformedReply) as bad:
        parse_curation('{"ops": ["rename"]}')
    assert bad.value.where == "ops[0]"
    assert bad.value.expected == "an object"


def test_a_curation_reply_without_ops_is_refused_and_null_warnings_are_none():
    with pytest.raises(MalformedReply) as e:
        parse_curation('{"warnings": []}')
    assert e.value.reason == "ops: expected a list"
    assert parse_curation('```json\n{"ops": [], "warnings": null}\n```') == {
        "ops": [], "warnings": []}


def test_recording_never_fails_a_pass(kb, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("database gone")

    monkeypatch.setattr(kb, "record_bad_reply", boom)
    assert _record_bad_replies(kb, [MalformedReply("name", "text")], 0, subject="") is None


# ---- a preview and the route's streak ----------------------------------------------

class _Routed:
    """A labeller on the route `claude-cli:m1` that answers every call with `reply`."""
    provider = "claude-cli"
    model = "m1"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def complete(self, system, user, *, schema=None):
        self.calls += 1
        return self.reply

    def embed(self, texts):
        return [[1.0] + [0.0] * 1023 for _ in texts]


def _bad_on_the_route() -> MalformedReply:
    """One bad reply of another call on the same route, as a daemon would get it."""
    client = _Routed("not json")
    with pytest.raises(MalformedReply) as info:
        with watch(client, "describe_entity"):
            parse_concept(client.complete("s", "u"))
    return info.value


def test_a_preview_neither_counts_toward_nor_resets_the_routes_streak(kb):
    # A preview records nothing, so a brake it set would be dropped: the streak would
    # start again with no pause. It is kept off the streak instead, both ways.
    _seed_one_cluster(kb)
    for _ in range(9):
        _bad_on_the_route()
    bad = _Routed("not json")
    preview = run_once(kb, bad, min_memories=3, apply=False)
    assert bad.calls >= 1 and preview["label_failures"] >= 1
    assert _bad_on_the_route().brake is True       # the preview's failures were not counted

    for _ in range(9):
        _bad_on_the_route()
    good = _Routed('{"coherent": true, "name": "Alpha work", "kind": "project", '
                   '"description": "d"}')
    preview = run_once(kb, good, min_memories=3, apply=False)
    assert good.calls >= 1 and preview["label_failures"] == 0
    assert _bad_on_the_route().brake is True       # nor were its good replies a reset
    assert kb.provider_paused("claude-cli") is None


def test_an_applied_pass_counts_toward_the_routes_streak(kb):
    _seed_one_cluster(kb)
    for _ in range(9):
        _bad_on_the_route()
    run_once(kb, _Routed("not json"), min_memories=3)
    assert kb.provider_paused("claude-cli") is not None
