"""A bad reply to one of the per-tick judges: the meaning judge holds a name (neither
promoted nor blocked), the merge judge skips the pair and goes on, the describer leaves
the entity blank, and the instance backfill skips the instance. Each subject gets three
tries, 10 and 40 minutes apart, then waits 30 days or a change of route.

Every client here is scripted: no test asks a model. Names and notes are invented."""
import json

import pytest

from kb_core.denoise_instances import select_noise
from kb_core.domain import NodeRecord
from kb_core.entities import MAX_CLASS_DESCRIPTION_LEN
from kb_core.ingest.inference import InferenceError
from kb_core.ingest.promotion import EntityPromotionWorker
from kb_core.meaning_judge import parse_meaning
from kb_core.merge_judge import parse_judge
from kb_core.reply import MalformedReply


class Judge:
    """Returns its scripted replies in order (the last one again once they run out); an
    Exception instance is raised instead. Counts its calls."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0

    def embed(self, texts):
        raise AssertionError("not used")

    def complete(self, system, user, *, schema=None):
        self.calls += 1
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


class IdentifiedJudge(Judge):
    """A judge with a route: `claude-cli:<model>`."""
    provider = "claude-cli"

    def __init__(self, replies, model="m1"):
        super().__init__(replies)
        self.model = model


class CutOff(Judge):
    """Every reply is cut off at the token limit, as the local and the Anthropic clients
    report one."""

    def complete(self, system, user, *, schema=None):
        self.calls += 1
        raise MalformedReply.cut()


def _stage(kb, eid, category, name):
    m = kb.upsert(NodeRecord(source="agent", external_id=eid, type="note",
                             content=f"{name} appears here", slug=eid)).id
    kb.stage_entity_candidate(m, category, name)


def _stage_twice(kb, prefix, name, category="tool"):
    for i in range(2):
        _stage(kb, f"{prefix}{i}", category, name)


def _age(pool, *, minutes=0, days=0):
    """Put every counter row's last failure `days` and `minutes` in the past."""
    with pool.connection() as conn:
        conn.execute("UPDATE llm_call_attempts "
                     "SET last_at = now() - make_interval(days => %s, mins => %s)",
                     (days, minutes))


def _blocks(pool) -> int:
    with pool.connection() as conn:
        a = conn.execute("SELECT count(*) AS n FROM entity_instance_blocks").fetchone()["n"]
        b = conn.execute("SELECT count(*) AS n FROM entity_merge_blocks").fetchone()["n"]
    return a + b


def _attempts(pool) -> list:
    with pool.connection() as conn:
        return conn.execute("SELECT call, subject, route, attempts, last_reason "
                            "FROM llm_call_attempts ORDER BY call, subject").fetchall()


def _bad_rows(kb) -> list:
    return kb.ingest_log(event="reply_malformed")


def _promote(kb, judge):
    return EntityPromotionWorker(kb, threshold=2, inference_client=judge).run()


def _pair(kb, left, right):
    a = kb.upsert_entity(left)
    b = kb.upsert_entity(right)
    return {"left_id": a.node.id, "right_id": b.node.id, "kind": "instance",
            "distance": 0.1}


# ---- the parsers ------------------------------------------------------------------

def test_the_text_false_is_not_a_verdict():
    for parse, reply, where in ((parse_meaning, '{"keep": "false", "reason": "r"}', "keep"),
                                (parse_meaning, '{"keep": null}', "keep"),
                                (parse_judge, '{"same": "false"}', "same"),
                                (parse_judge, '{"same": 0}', "same")):
        with pytest.raises(MalformedReply) as e:
            parse(reply)
        assert e.value.where == where


def test_a_verdict_without_a_reason_and_a_fenced_one_are_read():
    assert parse_meaning('```json\n{"keep": true}\n```') == (True, "")
    assert parse_judge('{"same": false, "reason": null}') == (False, "")


# ---- the meaning judge --------------------------------------------------------------

def test_a_bad_meaning_reply_holds_the_name(kb, pool):
    _stage_twice(kb, "a", "Acme Tool")
    judge = Judge(["this is not json"])
    _promote(kb, judge)
    assert kb.instances_of("tool") == []
    assert _blocks(pool) == 0
    rows = _bad_rows(kb)
    assert len(rows) == 1
    assert rows[0]["detail"]["call"] == "meaning_gate"
    assert rows[0]["detail"]["subject"] == "acme tool"
    attempts = _attempts(pool)
    assert [(r["call"], r["subject"], r["attempts"]) for r in attempts] == [
        ("meaning_gate", "acme tool", 1)]
    assert len(kb.promotable_entities(threshold=2)) == 1
    _promote(kb, judge)
    assert judge.calls == 1


def test_a_keep_given_as_text_blocks_nothing(kb, pool):
    _stage_twice(kb, "b", "Acme Tool")
    _promote(kb, Judge(['{"keep": "false", "reason": "r"}']))
    assert _blocks(pool) == 0
    assert kb.instances_of("tool") == []


def test_a_timeout_holds_the_name_like_a_bad_reply(kb, pool):
    _stage_twice(kb, "c", "Acme Tool")
    _promote(kb, Judge([InferenceError("SECRET-WORD timed out")]))
    assert kb.instances_of("tool") == []
    assert _blocks(pool) == 0
    assert _bad_rows(kb) == []
    assert [r["last_reason"] for r in _attempts(pool)] == ["InferenceError"]


def test_a_name_is_left_out_after_three_tries_and_asked_again_after_thirty_days_or_a_route_change(
        kb, pool):
    _stage_twice(kb, "d", "Acme Tool")
    judge = IdentifiedJudge(["not json"])
    _promote(kb, judge)
    assert judge.calls == 1
    _age(pool, minutes=11)
    _promote(kb, judge)
    assert judge.calls == 2
    _age(pool, minutes=41)
    _promote(kb, judge)
    assert judge.calls == 3
    _age(pool, days=2)
    _promote(kb, judge)
    assert judge.calls == 3                       # at its limit: left alone
    _age(pool, days=31)                           # 29 days more
    _promote(kb, judge)
    assert judge.calls == 4
    assert [r["attempts"] for r in _attempts(pool)] == [1]

    # A fresh name at its limit on m1 is asked at once by a judge on m2.
    _stage_twice(kb, "e", "Orchard Crate")
    for _ in range(3):
        kb.note_call_failure("meaning_gate", "orchard crate", route="claude-cli:m1",
                             reason="keep: expected true or false")
    assert "orchard crate" in kb.held_subjects("meaning_gate", route="claude-cli:m1")
    other = IdentifiedJudge(["not json"], model="m2")
    _promote(kb, other)
    row = [r for r in _attempts(pool) if r["subject"] == "orchard crate"][0]
    assert (row["route"], row["attempts"]) == ("claude-cli:m2", 1)


def test_a_cut_off_judge_reply_is_not_asked_again(kb, pool):
    _stage_twice(kb, "f", "Acme Tool")
    judge = CutOff([])
    _promote(kb, judge)
    assert kb.instances_of("tool") == []
    assert _blocks(pool) == 0
    rows = _bad_rows(kb)
    assert len(rows) == 1 and rows[0]["detail"]["cut_off"] is True
    assert [r["attempts"] for r in _attempts(pool)] == [3]
    _age(pool, minutes=41)
    _promote(kb, judge)
    assert judge.calls == 1

    cand = _pair(kb, "Acme", "Acme Labs")
    assert kb.judge_and_stage_candidates(CutOff([]), [cand]) == {"staged": 0, "blocked": 0}
    pair = f"{cand['left_id']}:{cand['right_id']}"
    assert [r["attempts"] for r in _attempts(pool) if r["subject"] == pair] == [3]


def test_a_usable_verdict_clears_the_count(kb, pool):
    _stage_twice(kb, "g", "Acme Tool")
    _promote(kb, Judge(["not json"]))
    assert len(_attempts(pool)) == 1
    _age(pool, minutes=11)
    _promote(kb, Judge(['{"keep": true, "reason": "a tool"}']))
    assert [e.canonical_name for e in kb.instances_of("tool")] == ["Acme Tool"]
    assert _attempts(pool) == []


def test_a_held_name_is_not_asked_again_under_a_sibling_category_in_the_same_sweep(kb):
    _stage_twice(kb, "h", "Acme Tool", category="tool")
    _stage_twice(kb, "i", "Acme Tool", category="system component")
    judge = Judge(["not json"])
    _promote(kb, judge)
    assert judge.calls == 1


def test_ten_bad_judge_replies_in_a_row_pause_the_route_and_end_the_step(kb):
    for n in range(12):
        _stage_twice(kb, f"j{n}-", f"Acme Widget {n}")
    judge = IdentifiedJudge(["not json"])
    _promote(kb, judge)
    assert judge.calls == 10
    assert kb.provider_paused("claude-cli") is not None
    _promote(kb, judge)
    assert judge.calls == 10


# ---- the merge judge ------------------------------------------------------------------

def _in_merge_tables(pool, cand) -> bool:
    with pool.connection() as conn:
        for table in ("entity_merge_candidates", "entity_merge_blocks"):
            row = conn.execute(
                f"SELECT 1 FROM {table} WHERE (left_id = %(a)s AND right_id = %(b)s) "
                "OR (left_id = %(b)s AND right_id = %(a)s)",
                {"a": cand["left_id"], "b": cand["right_id"]}).fetchone()
            if row is not None:
                return True
    return False


def test_a_bad_reply_for_one_pair_does_not_end_the_pass(kb, pool):
    first = _pair(kb, "Acme", "Acme Labs")
    second = _pair(kb, "Orchard", "Orchard Co")
    judge = Judge(["not json", '{"same": true, "reason": "r"}'])
    assert kb.judge_and_stage_candidates(judge, [first, second]) == {"staged": 1, "blocked": 0}
    assert _blocks(pool) == 0
    assert not _in_merge_tables(pool, first)
    assert _in_merge_tables(pool, second)
    rows = _bad_rows(kb)
    assert len(rows) == 1
    assert rows[0]["node_id"] == first["left_id"]
    assert rows[0]["detail"]["subject"] == f"{first['left_id']}:{first['right_id']}"
    assert rows[0]["detail"]["call"] == "merge_judge"


def test_the_text_false_blocks_no_pair(kb, pool):
    cand = _pair(kb, "Acme", "Acme Labs")
    res = kb.judge_and_stage_candidates(Judge(['{"same": "false", "reason": "r"}']), [cand])
    assert res == {"staged": 0, "blocked": 0}
    assert _blocks(pool) == 0
    assert not _in_merge_tables(pool, cand)


def test_a_timeout_skips_the_pair_and_the_pass_goes_on(kb, pool):
    first = _pair(kb, "Acme", "Acme Labs")
    second = _pair(kb, "Orchard", "Orchard Co")
    judge = Judge([InferenceError("timed out"), '{"same": false, "reason": "r"}'])
    assert kb.judge_and_stage_candidates(judge, [first, second]) == {"staged": 0, "blocked": 1}
    assert [r["last_reason"] for r in _attempts(pool)] == ["InferenceError"]


def test_an_error_building_a_pairs_views_leaves_the_pass_and_counts_nothing(
        kb, pool, monkeypatch):
    # Only the model's try counts against a pair: a fault in reading the entities is the
    # engine's, raises as it always did, and holds no pair back.
    cand = _pair(kb, "Acme", "Acme Labs")

    def broken(entity_id):
        raise KeyError("mentions")

    monkeypatch.setattr(kb, "_entity_judge_view", broken)
    judge = Judge(['{"same": true, "reason": "r"}'])
    with pytest.raises(KeyError):
        kb.judge_and_stage_candidates(judge, [cand])
    assert judge.calls == 0
    assert _attempts(pool) == []


def _skipped(records) -> list:
    """What the engine logged about pairs skipped on a failed call: (logger, level,
    message) of every record that mentions the merge judge."""
    return [(r.name, r.levelname, r.getMessage()) for r in records
            if "merge judge" in r.getMessage()]


def test_a_sweep_with_two_timeouts_prints_one_line_with_the_count_and_the_type(
        kb, pool, never_logged):
    first = _pair(kb, "Acme", "Acme Labs")
    second = _pair(kb, "Orchard", "Orchard Co")
    judge = Judge([InferenceError("SECRET-WORD timed out")])
    assert kb.judge_and_stage_candidates(judge, [first, second]) == {"staged": 0, "blocked": 0}
    assert [r["last_reason"] for r in _attempts(pool)] == ["InferenceError"] * 2
    records = never_logged("SECRET-WORD", "Acme", "Orchard", str(first["left_id"]),
                           str(second["right_id"]))
    assert _skipped(records) == [
        ("kb_core.knowledge_base", "WARNING",
         "[kb] merge judge: skipped 2 pair(s) on a failed call (InferenceError); each "
         "counts as one of the pair's tries")]


def test_pairs_skipped_before_an_engine_error_ends_the_pass_are_still_printed(
        kb, pool, monkeypatch, never_logged):
    # The first pair's call times out; building the second pair's view then fails, which
    # ends the pass. The first pair's skip has a counter row and is still in the line.
    first = _pair(kb, "Acme", "Acme Labs")
    second = _pair(kb, "Orchard", "Orchard Co")
    real = kb._entity_judge_view

    def view(node_id):
        if node_id == second["left_id"]:
            raise KeyError("mentions")
        return real(node_id)

    monkeypatch.setattr(kb, "_entity_judge_view", view)
    judge = Judge([InferenceError("SECRET-WORD timed out")])
    with pytest.raises(KeyError):
        kb.judge_and_stage_candidates(judge, [first, second])
    assert judge.calls == 1
    assert [r["last_reason"] for r in _attempts(pool)] == ["InferenceError"]
    records = never_logged("SECRET-WORD", "Acme")
    assert _skipped(records) == [
        ("kb_core.knowledge_base", "WARNING",
         "[kb] merge judge: skipped 1 pair(s) on a failed call (InferenceError); each "
         "counts as one of the pair's tries")]


def test_a_sweep_whose_calls_all_answer_prints_nothing(kb, never_logged):
    cand = _pair(kb, "Acme", "Acme Labs")
    kb.judge_and_stage_candidates(Judge(['{"same": false, "reason": "r"}']), [cand])
    never_logged("merge judge")


def test_a_pair_at_its_limit_is_skipped_and_the_pair_behind_it_is_judged(kb, pool):
    first = _pair(kb, "Acme", "Acme Labs")
    second = _pair(kb, "Orchard", "Orchard Co")
    for _ in range(3):
        kb.note_call_failure("merge_judge", f"{first['left_id']}:{first['right_id']}",
                             route="", reason="same: expected true or false")
    judge = Judge(['{"same": true, "reason": "r"}'])
    assert kb.judge_and_stage_candidates(judge, [first, second]) == {"staged": 1, "blocked": 0}
    assert judge.calls == 1
    assert _in_merge_tables(pool, second)


def test_a_merge_verdict_clears_the_pairs_count(kb, pool):
    cand = _pair(kb, "Acme", "Acme Labs")
    kb.judge_and_stage_candidates(Judge(["not json"]), [cand])
    assert len(_attempts(pool)) == 1
    _age(pool, minutes=11)
    kb.judge_and_stage_candidates(Judge(['{"same": false, "reason": "r"}']), [cand])
    assert _attempts(pool) == []


# ---- the describer --------------------------------------------------------------------

def test_an_unusable_draft_counts_as_a_try(kb, pool):
    e = kb.upsert_entity("Acme")
    runaway = json.dumps({"description": "a" * (MAX_CLASS_DESCRIPTION_LEN + 1)})
    assert kb.describe_missing_entities(Judge([runaway]), limit=16) == 0
    assert [r["last_reason"] for r in _attempts(pool)] == [
        "description: expected one usable line"]
    rows = _bad_rows(kb)
    assert len(rows) == 1
    assert rows[0]["detail"]["call"] == "describe_entity"
    assert rows[0]["node_id"] == e.node.id


def test_ten_rejected_drafts_in_a_row_hold_ten_entities_and_pause_nothing(kb, pool):
    # A draft the cleaner rejects is a judgement on one entity's text: the route answered
    # with the JSON it was asked for, so it is no evidence that the route fails.
    for n in range(12):
        kb.upsert_entity(f"Acme Part {n}")
    blank = len(kb.entities_missing_description(limit=16))
    assert blank >= 12
    runaway = json.dumps({"description": "a" * (MAX_CLASS_DESCRIPTION_LEN + 1)})
    judge = IdentifiedJudge([runaway])
    assert kb.describe_missing_entities(judge, limit=16) == 0
    assert judge.calls == blank                       # the sweep was never ended
    assert kb.provider_paused("claude-cli") is None
    attempts = _attempts(pool)
    assert len(attempts) == blank
    assert {(r["route"], r["attempts"], r["last_reason"]) for r in attempts} == {
        ("claude-cli:m1", 1, "description: expected one usable line")}
    rows = _bad_rows(kb)
    assert len(rows) == blank
    assert all(r["detail"]["call"] == "describe_entity" and r["detail"]["route"] ==
               "claude-cli:m1" and not r["detail"].get("brake") for r in rows)


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_ten_blank_drafts_in_a_row_hold_ten_entities_and_pause_nothing(kb, pool, blank):
    # A blank description is the same judgement on one entity's text as an over-long
    # one: the reply has the shape asked for, so it does not count toward the pause.
    for n in range(12):
        kb.upsert_entity(f"Acme Part {n}")
    count = len(kb.entities_missing_description(limit=16))
    assert count >= 12
    judge = IdentifiedJudge([json.dumps({"description": blank})])
    assert kb.describe_missing_entities(judge, limit=16) == 0
    assert judge.calls == count                       # the sweep was never ended
    assert kb.provider_paused("claude-cli") is None
    attempts = _attempts(pool)
    assert len(attempts) == count
    assert {(r["route"], r["attempts"], r["last_reason"]) for r in attempts} == {
        ("claude-cli:m1", 1, "description: expected one usable line")}
    rows = _bad_rows(kb)
    assert len(rows) == count
    assert all(r["detail"]["call"] == "describe_entity" and r["detail"]["route"] ==
               "claude-cli:m1" and not r["detail"].get("brake") for r in rows)


def test_a_rejected_draft_resets_the_streak_and_a_reply_that_is_not_json_counts(kb):
    from kb_core.reply import parse_reply, reset_streaks, watch

    def bad_elsewhere() -> MalformedReply:
        with pytest.raises(MalformedReply) as info:
            with watch(IdentifiedJudge(["x"]), "merge_judge"):
                parse_reply("not json", {"type": "object"})
        return info.value

    kb.upsert_entity("Acme")
    for _ in range(9):
        bad_elsewhere()
    runaway = json.dumps({"description": "a" * (MAX_CLASS_DESCRIPTION_LEN + 1)})
    kb.describe_missing_entities(IdentifiedJudge([runaway]), limit=16)
    assert kb.provider_paused("claude-cli") is None    # not the tenth bad reply
    assert bad_elsewhere().brake is False              # the well-formed reply reset it

    reset_streaks()
    for n in range(12):
        kb.upsert_entity(f"Orchard Part {n}")
    judge = IdentifiedJudge(["not json"])
    kb.describe_missing_entities(judge, limit=16)
    assert judge.calls == 10                          # the tenth tripped the brake
    assert kb.provider_paused("claude-cli") is not None


def test_sixteen_entities_at_their_limit_do_not_crowd_out_the_seventeenth(kb, pool):
    ids = [kb.upsert_entity(f"Acme Part {n}").node.id for n in range(17)]
    # The first is the least recently updated; the other sixteen fill a selection of 16.
    with pool.connection() as conn:
        for n, nid in enumerate(ids):
            conn.execute("UPDATE nodes SET updated_at = now() - make_interval(mins => %s) "
                         "WHERE id = %s", (100 - n, nid))
    for nid in ids[1:]:
        for _ in range(3):
            kb.note_call_failure("describe_entity", str(nid), route="",
                                 reason="description: expected one usable line")
    client = Judge(['{"description": "a part of a crate"}'])
    assert kb.describe_missing_entities(client, limit=16) == 1
    assert client.calls == 1
    assert kb.get_entity(ids[0]).description == "a part of a crate"


def test_a_selection_that_names_no_route_applies_no_limit(kb):
    e = kb.upsert_entity("Acme")
    for _ in range(3):
        kb.note_call_failure("describe_entity", str(e.node.id), route="",
                             reason="description: expected one usable line")
    assert len(kb.entities_missing_description(limit=10)) == 1
    assert kb.entities_missing_description(limit=10, route="") == []
    assert len(kb.entities_missing_description(limit=10, route="claude-cli:m1")) == 1


def test_a_description_clears_the_count(kb, pool):
    e = kb.upsert_entity("Acme")
    kb.describe_missing_entities(Judge(["not json"]), limit=16)
    assert len(_attempts(pool)) == 1
    _age(pool, minutes=11)
    assert kb.describe_missing_entities(
        Judge(['{"description": "a maker of crates"}']), limit=16) == 1
    assert kb.get_entity(e.node.id).description == "a maker of crates"
    assert _attempts(pool) == []


# ---- the instance backfill ------------------------------------------------------------

def test_a_bad_backfill_reply_never_demotes_and_is_recorded(kb):
    kb.upsert_entity("Acme Crate", categories=["tool"])
    assert select_noise(kb, Judge(["not json"])) == []
    rows = _bad_rows(kb)
    assert len(rows) == 1
    assert rows[0]["detail"]["call"] == "denoise_instances"


def test_the_backfill_stops_asking_once_the_brake_trips(kb):
    for n in range(12):
        kb.upsert_entity(f"Acme Crate {n}", categories=["tool"])
    kb.upsert_entity("SKU_FIELD_MAP", categories=["tool"])        # the name gate's
    judge = IdentifiedJudge(["not json"])
    rows = select_noise(kb, judge)
    assert judge.calls == 10
    assert [r["name"] for r in rows] == ["SKU_FIELD_MAP"]
    assert kb.provider_paused("claude-cli") is not None


# ---- when the route is read --------------------------------------------------------------

class LocalJudge(Judge):
    """A judge on the local route whose model name, as on the local HTTP client, is a
    read that asks the server; it counts those reads, and while `down` the read finds no
    model, as a probe that failed does."""
    provider = "local"

    def __init__(self, replies):
        super().__init__(replies)
        self.model_reads = 0
        self.reads_before_a_call = None
        self.down = False

    @property
    def model(self):
        self.model_reads += 1
        return None if self.down else "m1"

    def complete(self, system, user, *, schema=None):
        if self.reads_before_a_call is None:
            self.reads_before_a_call = self.model_reads
        return super().complete(system, user, schema=schema)


def test_an_idle_tick_never_reads_the_route(kb):
    judge = LocalJudge(['{"keep": true}'])
    worker = EntityPromotionWorker(kb, threshold=2, inference_client=judge)
    assert judge.model_reads == 0                     # building the worker reads nothing
    worker.run()                                      # nothing to promote
    kb.upsert_entity("Acme Tool", categories=["tool"])
    _stage_twice(kb, "idle", "Acme Tool")             # a name that exists needs no judge
    worker.run()
    assert kb.judge_and_stage_candidates(judge, []) == {"staged": 0, "blocked": 0}
    with kb._pool.connection() as conn:               # every entity described: none blank
        conn.execute("UPDATE entities SET description = 'a tool'")
    assert kb.describe_missing_entities(judge, limit=16) == 0
    assert judge.model_reads == 0 and judge.calls == 0


def test_a_sweep_with_subjects_reads_the_route_once(kb):
    for n in range(3):
        _stage_twice(kb, f"once{n}-", f"Orchard Crate {n}")
    # One read before the sweep's first call (for the held subjects), then the one `watch`
    # makes after each call, as provenance always was read.
    judge = LocalJudge(['{"keep": true}'])
    _promote(kb, judge)
    assert judge.calls == 3
    assert judge.reads_before_a_call == 1 and judge.model_reads == 1 + judge.calls

    describer = LocalJudge(['{"description": "a crate"}'])
    blank = len(kb.entities_missing_description(limit=16))
    assert blank >= 3                                 # the three instances, at least
    assert kb.describe_missing_entities(describer, limit=16) == blank
    assert describer.reads_before_a_call == 1
    assert describer.model_reads == 1 + describer.calls

    pair = LocalJudge(['{"same": false, "reason": "r"}'])
    kb.judge_and_stage_candidates(pair, [_pair(kb, "Acme", "Acme Labs"),
                                         _pair(kb, "Orchard", "Orchard Co")])
    assert pair.reads_before_a_call == 1 and pair.model_reads == 1 + pair.calls


def test_a_failure_stamped_with_an_unknown_model_counts_toward_its_providers_limit(
        kb, pool):
    _stage_twice(kb, "unk", "Acme Tool")
    judge = LocalJudge(["not json"])
    judge.down = True                                 # the probe fails: `local:?`
    _promote(kb, judge)
    assert [(r["route"], r["attempts"]) for r in _attempts(pool)] == [("local:?", 1)]
    _age(pool, minutes=11)
    judge.down = False
    _promote(kb, judge)
    # The second try counts on the first, and the row keeps the model now known.
    assert [(r["route"], r["attempts"]) for r in _attempts(pool)] == [("local:m1", 2)]
    _age(pool, minutes=41)
    judge.down = True
    _promote(kb, judge)
    assert [(r["route"], r["attempts"]) for r in _attempts(pool)] == [("local:m1", 3)]
    _age(pool, days=2)
    for down in (True, False):                        # at its limit, read either way
        judge.down = down
        _promote(kb, judge)
    assert judge.calls == 3
    assert "acme tool" in kb.held_subjects("meaning_gate", route="local:?")
    assert "acme tool" in kb.held_subjects("meaning_gate", route="local:m1")
    assert "acme tool" not in kb.held_subjects("meaning_gate", route="local:m2")
    assert "acme tool" not in kb.held_subjects("meaning_gate", route="claude-cli:?")


# ---- nothing of the reply escapes ------------------------------------------------------

def test_no_judge_failure_prints_or_stores_the_reply(kb, pool, never_logged):
    secret = 'SECRET-WORD {"keep": maybe}'
    _stage_twice(kb, "s", "Acme Tool")
    _promote(kb, Judge([secret]))
    # One sweep with both kinds of failure: the first pair's reply cannot be read, and the
    # second pair's call times out, which is what makes the engine log its one line about
    # skipped pairs. That line is written after the bad reply was received.
    kb.judge_and_stage_candidates(
        Judge([secret, TimeoutError("SECRET-WORD timed out")]),
        [_pair(kb, "Acme", "Acme Labs"), _pair(kb, "Pear", "Pear Co")])
    kb.upsert_entity("Orchard")
    kb.describe_missing_entities(Judge([secret]), limit=16)
    records = never_logged("SECRET-WORD")
    assert _skipped(records) == [
        ("kb_core.knowledge_base", "WARNING",
         "[kb] merge judge: skipped 1 pair(s) on a failed call (TimeoutError); each "
         "counts as one of the pair's tries")]
    with pool.connection() as conn:
        details = conn.execute("SELECT detail::text AS d FROM ingest_log").fetchall()
        reasons = conn.execute("SELECT last_reason FROM llm_call_attempts").fetchall()
    assert len(_bad_rows(kb)) >= 3
    assert not any("SECRET-WORD" in (r["d"] or "") for r in details)
    assert reasons and not any("SECRET-WORD" in r["last_reason"] for r in reasons)
