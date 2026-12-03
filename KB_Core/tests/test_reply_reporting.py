"""What kb-healthcheck and the dashboard's status report about bad model replies.

The counts are information; notes that ended with a failed pass and subjects held at their
limit are warnings under keys that never change with the counts, so each notifies once; a
route that tripped the brake is a problem that names it. No message holds a subject, and
every reason here is built the way the check builds one, never from a reply."""
import os

from fastapi.testclient import TestClient

from dashboard.api.app import create_app
from kb_core import healthcheck
from kb_core.domain import NodeRecord
from kb_core.entities import normalize_entity_name
from kb_core.reply import BRAKE_STREAK, MalformedReply

EMPTY = {"last_24h": [], "last_24h_total": 0, "notes_with_failed_pass": 0,
         "subjects_at_limit": {}, "brakes": []}


def _test_dsn() -> str:
    return os.environ.get("KB_TEST_DATABASE_URL",
                          "postgresql://kb_test:kb_test@localhost:5433/kb_mcp_test")


def _signals():
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    return problems, warnings, info


def _bad(call="extract_entities", route="claude-cli:m1", where="entities[1].types",
         expected="a list"):
    """A MalformedReply stamped as `watch` stamps one."""
    exc = MalformedReply(where, expected)
    exc.call = call
    exc.route = route
    exc.provider = route.split(":", 1)[0]
    return exc


def _note(kb, eid):
    return kb.upsert(NodeRecord(source="agent", external_id=eid, type="note",
                                content=f"An invented note about Orchard ({eid}).",
                                slug=eid, title=eid))


def _ended_with_a_failed_pass(kb, node):
    """End `node` as done with its document kind pass failed. The attempted hash is what
    says the failure stands: re-analysis clears it once the pass has run again."""
    kb.mark_enriched(node.id, attempted_kind_hash="h",
                     detail={"failed_pass": "doc_kind", "reason": "kind: expected text",
                             "tries": 3})


def _bad_reply_warnings(warnings):
    return [(k, m) for k, m in warnings if k.startswith("bad_reply")]


def test_a_clean_database_reports_no_bad_replies(kb):
    problems, warnings, info = _signals()
    assert info["bad_replies"] == EMPTY
    assert _bad_reply_warnings(warnings) == []
    assert not [p for p in problems if "bad replies" in p]


def test_bad_replies_are_counted_per_call_and_route_and_are_not_a_problem(kb):
    kb.record_bad_reply(_bad(), subject="s1")
    kb.record_bad_reply(_bad(), subject="s2")
    kb.record_bad_reply(_bad(call="merge_judge", route="local:g", where="same",
                             expected="true or false"), subject="a:b")
    problems, warnings, info = _signals()
    assert info["bad_replies"]["last_24h"] == [
        {"call": "extract_entities", "route": "claude-cli:m1", "count": 2},
        {"call": "merge_judge", "route": "local:g", "count": 1},
    ]
    assert info["bad_replies"]["last_24h_total"] == 3
    assert problems == []
    assert _bad_reply_warnings(warnings) == []


def test_notes_that_ended_with_a_failed_pass_are_a_warning_with_their_count(kb):
    a, b = _note(kb, "a1"), _note(kb, "b1")
    _ended_with_a_failed_pass(kb, a)
    _ended_with_a_failed_pass(kb, b)
    problems, warnings, info = _signals()
    found = _bad_reply_warnings(warnings)
    assert [k for k, _ in found] == ["bad_reply_notes"]
    assert "2" in found[0][1] and found[0][1].startswith("2 ")
    assert not [p for p in problems if "enrichment_status='failed'" in p]

    kb.mark_analyzed(a.id, kind_hash="h2")              # the pass ran again and succeeded
    found = _bad_reply_warnings(_signals()[1])
    assert [k for k, _ in found] == ["bad_reply_notes"]
    assert "1" in found[0][1] and found[0][1].startswith("1 ")

    kb.mark_analyzed(b.id, kind_hash="h2")
    assert _bad_reply_warnings(_signals()[1]) == []


def test_subjects_at_their_limit_are_a_warning_with_their_count(kb):
    # Subjects that still need their call (a subject settled another way is not counted):
    # two blank entities and a name with an unpromoted candidate.
    e1 = str(kb.upsert_entity_class("alpha", active=True).node.id)
    e2 = str(kb.upsert_entity_class("beta", active=True).node.id)
    kb.stage_entity_candidate(_note(kb, "s1").id, "company", "SECRET-WORD", confidence=0.9)
    secret = normalize_entity_name("SECRET-WORD")
    for call, subject in (("describe_entity", e1), ("describe_entity", e2),
                          ("meaning_gate", secret)):
        for _ in range(3):
            kb.note_call_failure(call, subject, route="claude-cli:m1",
                                 reason="description: expected text")
    problems, warnings, info = _signals()
    found = _bad_reply_warnings(warnings)
    assert [k for k, _ in found] == ["bad_reply_subjects"]
    message = found[0][1]
    assert "3" in message and message.startswith("3 ")
    assert "describe_entity" in message and "meaning_gate" in message
    assert "SECRET-WORD" not in message and secret not in message
    assert info["bad_replies"]["subjects_at_limit"] == {"describe_entity": 2, "meaning_gate": 1}
    for text in (*problems, *(m for _, m in warnings)):
        assert "SECRET-WORD" not in text and secret not in text


def test_a_route_paused_for_bad_replies_is_a_problem_that_names_it(kb):
    exc = _bad()
    exc.brake = True
    assert kb.record_bad_reply(exc, subject="") is True
    problems, warnings, info = _signals()
    braked = [p for p in problems if "claude-cli:m1" in p]
    assert len(braked) == 1 and str(BRAKE_STREAK) in braked[0] and "10" in braked[0]
    assert "provider_paused_claude-cli" in [k for k, _ in warnings]

    again = _bad()
    again.brake = True
    kb.record_bad_reply(again, subject="")
    problems = _signals()[0]
    assert len([p for p in problems if "claude-cli:m1" in p]) == 1


def test_the_warning_keys_do_not_change_with_the_counts(kb):
    _ended_with_a_failed_pass(kb, _note(kb, "k1"))
    first = [k for k, _ in _bad_reply_warnings(_signals()[1])]
    _ended_with_a_failed_pass(kb, _note(kb, "k2"))
    second = [k for k, _ in _bad_reply_warnings(_signals()[1])]
    assert first == second == ["bad_reply_notes"]


def test_ingest_status_carries_the_bad_reply_summary(kb):
    kb.record_bad_reply(_bad(), subject="s1")
    body = TestClient(create_app(kb)).get("/api/ingest/status").json()
    assert set(body["bad_replies"]) == set(EMPTY)
    assert body["bad_replies"]["last_24h_total"] == 1
