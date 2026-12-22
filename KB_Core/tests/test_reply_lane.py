"""The enrichment lane and re-analysis give a bad model reply bounded tries and still embed.

Driven by stub enrichers that raise a MalformedReply stamped as `watch` would stamp it:
the lane must run the enrichers after the failed one (the embedding step among them),
count tries per route, end the note as done with the failed pass recorded as attempted on
the last try (at once for a reply cut off at the token limit), and hand the rest of the
batch back when the reply tripped the brake.
"""
import json
import os
from datetime import timedelta
from pathlib import Path

from kb_core import healthcheck
from kb_core.analysis.reanalysis import ReanalysisWorker
from kb_core.domain import NodeRecord
from kb_core.ingest.enrichment import EnrichmentWorker
from kb_core.ingest.inference import InferenceError, ProviderUnavailable
from kb_core.ingest.llm import LLMEnricher, LLMPass
from kb_core.reply import MalformedReply

ROUTE = "claude-cli:m1"
SCHEMAS = Path(__file__).resolve().parent.parent / "schemas"


def _test_dsn() -> str:
    # Read as tests/test_healthcheck.py reads it: the probe opens its own connection.
    return os.environ.get("KB_TEST_DATABASE_URL",
                          "postgresql://kb_test:kb_test@localhost:5433/kb_mcp_test")


class _BadReply:
    """Raises one bad reply per call, stamped by hand as `watch` and the enricher would
    stamp it. Records nothing itself: writing the reply_malformed row is the enricher's
    job, not the lane's."""
    name = "bad-reply"

    def __init__(self, call="extract_entities", route=ROUTE, passes=(), cut_off=False,
                 brake=False):
        self.call = call
        self.route = route
        self.passes = list(passes)
        self.cut_off = cut_off
        self.brake = brake

    def enrich(self, node, kb, *, only=None):
        exc = MalformedReply.cut() if self.cut_off else MalformedReply("entities", "a list")
        exc.call = self.call
        exc.route = self.route
        exc.provider = self.route.split(":", 1)[0]
        exc.brake = self.brake
        exc.report = {"passes": list(self.passes), "providers": [self.route]}
        raise exc


class _Counts:
    """Stands for the embedding step: it must run after a bad reply."""
    name = "counts"

    def __init__(self):
        self.calls = 0

    def enrich(self, node, kb, *, only=None):
        self.calls += 1
        return None


class _Timeout:
    name = "timeout"

    def enrich(self, node, kb, *, only=None):
        raise InferenceError("inference call failed: timed out")


class _ProviderDown:
    name = "provider-down"

    def enrich(self, node, kb, *, only=None):
        raise ProviderUnavailable("session limit reached", provider="claude-cli")


def _rec(ext):
    return NodeRecord(source="notes", external_id=ext, type="note", content=f"body {ext}",
                      slug=ext)


def _pending(kb, ext="r1"):
    n = kb.upsert(_rec(ext))
    kb.flag_stale_enrichment()
    return n


def _row(pool, id):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT enrichment_status, enriched_hash, content_hash, analyzed_class_hash, "
            "attempted_class_hash, analyzed_kind_hash, attempted_kind_hash, "
            "last_gate_analyzed_at FROM nodes WHERE id = %s", (id,)).fetchone()


def _events(kb, event, node_id):
    return [r for r in kb.ingest_log(event=event) if r["node_id"] == node_id]


def _requeue(kb):
    return kb.requeue_transient_failures(base_backoff=timedelta(0))


def _three_runs(kb, enrichers):
    """Two failed tries, each re-queued, then the third."""
    worker = EnrichmentWorker(kb, enrichers)
    assert worker.run() == 1
    assert _requeue(kb) == 1
    assert worker.run() == 1
    assert _requeue(kb) == 1
    assert worker.run() == 1


def test_a_bad_reply_is_retried_twice_then_the_note_is_done_with_the_pass_attempted(kb, pool):
    class_hash = kb.active_class_hash()
    n = _pending(kb)
    counts = _Counts()
    worker = EnrichmentWorker(kb, [_BadReply(passes=["entity_gate"]), counts])

    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "failed"
    failed = _events(kb, "enrichment_failed", n.id)
    assert [r["detail"] for r in failed] == [{
        "error": "MalformedReply: extract_entities on claude-cli:m1: entities: expected a list",
        "route": ROUTE}]

    assert _requeue(kb) == 1
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "failed"
    assert _requeue(kb) == 1
    assert worker.run() == 1

    row = _row(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["enriched_hash"] == row["content_hash"]
    assert row["attempted_class_hash"] == class_hash
    assert row["analyzed_class_hash"] is None
    assert row["last_gate_analyzed_at"] is not None
    done = _events(kb, "enrichment_done", n.id)
    assert [r["detail"] for r in done] == [{
        "providers": [ROUTE], "failed_pass": "extract_entities", "route": ROUTE,
        "reason": "entities: expected a list", "tries": 3}]
    assert _requeue(kb) == 0
    assert counts.calls == 3                 # the step after the bad reply ran every time
    assert kb.bad_reply_summary()["notes_with_failed_pass"] == 1


def test_the_wait_before_a_bad_reply_is_retried_is_the_lanes(kb, pool):
    _pending(kb)
    assert EnrichmentWorker(kb, [_BadReply()]).run() == 1
    assert kb.requeue_transient_failures() == 0          # inside the first 10 minutes
    with pool.connection() as conn:
        conn.execute("UPDATE ingest_log SET at = at - interval '11 minutes' "
                     "WHERE event = 'enrichment_failed'")
    assert kb.requeue_transient_failures() == 1


def test_a_failed_doc_kind_pass_is_recorded_against_the_kind_vocabulary(kb, pool):
    class_hash = kb.active_class_hash()
    kind_hash = kb.doc_kind_vocab_hash()
    n = _pending(kb)
    _three_runs(kb, [_BadReply(call="doc_kind", passes=["entity_gate", "extract_entities"])])
    row = _row(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["attempted_kind_hash"] == kind_hash
    assert row["analyzed_class_hash"] == class_hash
    assert row["attempted_class_hash"] is None
    assert kb.bad_reply_summary()["notes_with_failed_pass"] == 1


def test_a_failed_gate_pass_leaves_the_gate_clock(kb, pool):
    n = _pending(kb)
    _three_runs(kb, [_BadReply(call="entity_gate")])
    row = _row(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["last_gate_analyzed_at"] is None
    assert row["attempted_class_hash"] is None and row["attempted_kind_hash"] is None
    assert kb.bad_reply_summary()["notes_with_failed_pass"] == 1


def test_failures_on_another_route_do_not_count(kb, pool):
    n = _pending(kb)
    stub = _BadReply()
    worker = EnrichmentWorker(kb, [stub])
    for _ in range(2):
        assert worker.run() == 1
        assert _requeue(kb) == 1
    stub.route = "claude-cli:m2"
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "failed"
    assert _requeue(kb) == 1
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "failed"
    assert _requeue(kb) == 1
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "done"
    assert _events(kb, "enrichment_done", n.id)[0]["detail"]["tries"] == 3


class _TwoRoutes:
    """The gate rides one model and extraction another, as the shipped routing has it,
    and their bad replies alternate: gate, extraction, gate, ..."""
    name = "two-routes"
    GATE, EXTRACT = "claude-cli:m-gate", "claude-cli:m-extract"

    def __init__(self):
        self.runs = 0

    def routes(self):
        return {self.GATE, self.EXTRACT}

    def enrich(self, node, kb, *, only=None):
        gate = self.runs % 2 == 0
        self.runs += 1
        exc = MalformedReply("noise" if gate else "entities", "a value")
        exc.call = "entity_gate" if gate else "extract_entities"
        exc.route = self.GATE if gate else self.EXTRACT
        exc.provider = "claude-cli"
        exc.report = {"passes": [] if gate else ["entity_gate"], "providers": [exc.route]}
        raise exc


def test_the_passes_of_one_run_share_one_budget_across_their_routes(kb, pool):
    n = _pending(kb)
    stub = _TwoRoutes()
    _three_runs(kb, [stub])
    assert stub.runs == 3
    assert _row(pool, n.id)["enrichment_status"] == "done"
    assert _events(kb, "enrichment_done", n.id)[0]["detail"]["tries"] == 3
    assert _requeue(kb) == 0


def _age_failures(pool, *, minutes):
    """Move every enrichment_failed row `minutes` further into the past."""
    with pool.connection() as conn:
        conn.execute("UPDATE ingest_log SET at = at - make_interval(mins => %s) "
                     "WHERE event = 'enrichment_failed'", (minutes,))


def _requeued_attempts(kb, node_id) -> list:
    return sorted(r["detail"]["attempt"] for r in _events(kb, "enrichment_requeued", node_id))


def test_the_sweep_counts_the_tries_on_every_route_the_passes_ride(kb, pool):
    # Try 1 fails on the gate's model and try 2 on extraction's: the second wait is the
    # one after two failures (40 minutes), and the next run is try 3.
    n = _pending(kb)
    stub = _TwoRoutes()
    worker = EnrichmentWorker(kb, [stub])
    assert worker.run() == 1
    _age_failures(pool, minutes=11)
    assert kb.requeue_transient_failures(routes=stub.routes) == 1
    assert worker.run() == 1
    _age_failures(pool, minutes=11)
    assert kb.requeue_transient_failures(routes=stub.routes) == 0
    _age_failures(pool, minutes=30)
    assert kb.requeue_transient_failures(routes=stub.routes) == 1
    assert _requeued_attempts(kb, n.id) == [2, 3]
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "done"
    assert _events(kb, "enrichment_done", n.id)[0]["detail"]["tries"] == 3


def test_a_route_no_pass_rides_any_more_is_not_counted_by_the_sweep(kb, pool):
    # The host changed the gate's model after the first failure: that failure no longer
    # counts, as the worker does not count it, so the next wait is the first one again.
    n = _pending(kb)
    kb.mark_enrichment_failed(n.id, error="MalformedReply: entity_gate", route="claude-cli:old")
    kb.mark_enrichment_failed(n.id, error="MalformedReply: extract_entities",
                              route=_TwoRoutes.EXTRACT)
    _age_failures(pool, minutes=11)
    assert kb.requeue_transient_failures(routes=_TwoRoutes().routes) == 1
    assert _requeued_attempts(kb, n.id) == [2]


def test_the_daemons_sweep_counts_over_the_routes_of_its_enrichers(kb, pool):
    from kb_core.ingest.daemon import build_jobs

    n = _pending(kb)
    lines: list = []
    jobs = build_jobs(kb, pool, [], enrichers=[_TwoRoutes()], log=lines.append,
                      gate_providers=(), env={"KB_INSTANCE_MEANING_GATE": "off"})
    enrich = next(j for j in jobs if j.name == "enrichment")
    enrich.run()                                          # try 1 fails
    _age_failures(pool, minutes=11)
    enrich.run()                                          # re-queued, try 2 fails
    _age_failures(pool, minutes=11)
    enrich.run()                                          # 22 minutes: not yet
    assert _row(pool, n.id)["enrichment_status"] == "failed"
    _age_failures(pool, minutes=30)
    enrich.run()                                          # re-queued, try 3
    assert _requeued_attempts(kb, n.id) == [2, 3]
    assert _row(pool, n.id)["enrichment_status"] == "done"
    assert sum("auto-retrying 1" in line for line in lines) == 2


def test_a_failure_stamped_with_an_unknown_model_counts_among_its_providers_tries(kb):
    # A local client whose /health probe failed once stamps `local:?`. That try is one of
    # the note's three on the local model, not a try on a route of its own.
    n = _pending(kb)
    kb.mark_enrichment_failed(n.id, error="MalformedReply", route="local:?")
    kb.mark_enrichment_failed(n.id, error="MalformedReply", route="local:m1")
    assert kb.enrichment_tries(n.id, route="local:m1") == 2
    assert kb.enrichment_tries(n.id, route="local:?") == 2
    assert kb.enrichment_tries(n.id, route="claude-cli:m1", routes={"local:m1"}) == 2
    assert kb.enrichment_tries(n.id, route="claude-cli:m1") == 0
    assert kb.enrichment_tries(n.id, route="local:m2") == 1      # the unknown one only
    assert kb.enrichment_tries(n.id, route="claude-cli:?") == 0


def test_the_enricher_reports_the_route_of_every_configured_pass():
    class _Client:
        def __init__(self, model):
            self.provider, self.model = "claude-cli", model

    passes = [LLMPass("entity_gate", "s", "u"), LLMPass("extract_entities", "s", "u"),
              LLMPass("doc_kind", "s", "u")]
    enricher = LLMEnricher(_Client("m-default"), passes,
                           clients_by_pass={"extract_entities": _Client("m-extract")})
    assert enricher.routes() == {"claude-cli:m-default", "claude-cli:m-extract"}
    assert LLMEnricher(object(), passes).routes() == set()


class _Identified:
    """A scripted client with a route: returns its replies in order, round and round."""
    provider = "claude-cli"
    model = "m1"

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0

    def complete(self, system_prompt, user_prompt, *, schema=None):
        reply = self._replies[self.calls % len(self._replies)]
        self.calls += 1
        return reply


def _shape(name):
    return json.loads((SCHEMAS / f"{name}.json").read_text(encoding="utf-8"))


def _shipped_passes():
    return [LLMPass("entity_gate", "gate", "GATE {content}", target="entity_gate",
                    schema=_shape("entity_gate")),
            LLMPass("extract_entities", "extract", "EXTRACT {content}", target="entities",
                    schema=_shape("entities")),
            LLMPass("doc_kind", "kind", "KIND {content}", target="doc_kind",
                    schema=_shape("doc_kind"))]


def _enriched_then_edited(kb, pool, ext):
    """A note enriched before (every cursor stamped at the current vocabularies), whose
    text has since changed: pending again, with the old cursors."""
    n = _pending(kb, ext)
    kb.mark_enriched(n.id, class_hash=kb.active_class_hash(),
                     kind_hash=kb.doc_kind_vocab_hash(), gate=True)
    kb.upsert(NodeRecord(source="notes", external_id=ext, type="note",
                         content=f"edited body {ext}", slug=ext))
    kb.flag_stale_enrichment()
    assert _row(pool, n.id)["enrichment_status"] == "pending"
    return n


def _due_reasons(kb, node_id):
    due = kb.due_for_reanalysis(["notes"], class_hash=kb.active_class_hash(),
                                kind_hash=kb.doc_kind_vocab_hash(), limit=50)
    return next(((r.due_class, r.due_kind, r.due_gate) for n, r in due if n.id == node_id),
                None)


def test_a_failed_gate_on_an_edited_note_leaves_every_later_pass_due(kb, pool):
    n = _enriched_then_edited(kb, pool, "e1")
    enricher = LLMEnricher(_Identified(["not json"]), _shipped_passes())
    _three_runs(kb, [enricher])
    row = _row(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["last_gate_analyzed_at"] is None
    assert row["analyzed_class_hash"] is None and row["analyzed_kind_hash"] is None
    # Re-analysis asks the gate once, and extraction and the kind on the new text.
    assert _due_reasons(kb, n.id) == (True, True, True)


def test_a_failed_extraction_on_an_edited_note_leaves_the_kind_due(kb, pool):
    class_hash = kb.active_class_hash()
    n = _enriched_then_edited(kb, pool, "e2")
    client = _Identified(['{"noise": false, "stale": false}', "not json"])
    _three_runs(kb, [LLMEnricher(client, _shipped_passes())])
    assert client.calls == 6                 # the kind was never asked
    row = _row(pool, n.id)
    assert row["enrichment_status"] == "done"
    assert row["attempted_class_hash"] == class_hash
    assert row["analyzed_kind_hash"] is None
    assert row["last_gate_analyzed_at"] is not None
    # The gate ran on the new text and extraction is recorded as attempted at this
    # vocabulary; the kind never ran, so re-analysis asks it.
    assert _due_reasons(kb, n.id) == (False, True, False)


def test_a_timeout_counts_on_every_route(kb, pool):
    n = _pending(kb)
    assert EnrichmentWorker(kb, [_Timeout()]).run() == 1
    assert _requeue(kb) == 1
    worker = EnrichmentWorker(kb, [_BadReply()])
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "failed"
    assert _requeue(kb) == 1
    assert worker.run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "done"


def test_a_cut_off_reply_is_done_at_once(kb, pool):
    n = _pending(kb)
    assert EnrichmentWorker(kb, [_BadReply(cut_off=True)]).run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "done"
    detail = _events(kb, "enrichment_done", n.id)[0]["detail"]
    assert detail["reason"] == "reply: expected a complete reply (cut off at the token limit)"
    assert detail["tries"] == 1
    assert _requeue(kb) == 0


def test_max_attempts_one_settles_a_bad_reply_on_the_first_try(kb, pool, monkeypatch):
    monkeypatch.setenv("KB_ENRICH_MAX_ATTEMPTS", "1")
    n = _pending(kb)
    assert EnrichmentWorker(kb, [_BadReply()]).run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "done"
    assert _events(kb, "enrichment_done", n.id)[0]["detail"]["tries"] == 1
    assert _events(kb, "enrichment_failed", n.id) == []


def test_a_provider_outage_after_a_bad_reply_defers_the_note(kb, pool):
    n = _pending(kb)
    assert EnrichmentWorker(kb, [_BadReply(), _ProviderDown()]).run() == 1
    assert _row(pool, n.id)["enrichment_status"] == "pending"
    assert _events(kb, "enrichment_failed", n.id) == []
    assert _events(kb, "enrichment_done", n.id) == []


def test_a_bad_reply_that_tripped_the_brake_hands_the_rest_of_the_batch_back(kb, pool):
    ids = [_pending(kb, f"b{i}").id for i in range(3)]
    assert EnrichmentWorker(kb, [_BadReply(brake=True)]).run() == 1
    statuses = [_row(pool, i)["enrichment_status"] for i in ids]
    assert statuses.count("pending") == 2


def _due(kb, pool, ext):
    """A first-pass-enriched note with every recrawl cursor unset: due for all three."""
    n = kb.upsert(_rec(ext))
    with pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'done' WHERE id = %s", (n.id,))
    return n


def test_reanalysis_runs_the_other_enrichers_and_records_the_attempt(kb, pool, never_logged):
    class_hash = kb.active_class_hash()
    n = _due(kb, pool, "ra1")
    counts = _Counts()
    assert ReanalysisWorker(kb, [_BadReply(), counts], ["notes"]).run() == 1
    assert counts.calls == 1
    row = _row(pool, n.id)
    assert row["attempted_class_hash"] == class_hash
    assert row["last_gate_analyzed_at"] is not None
    assert row["enrichment_status"] == "done"
    # A bad reply is one line with no traceback: no record carries one, in its message or
    # as its exception.
    records = never_logged("Traceback")
    assert [(r.levelname, r.getMessage()) for r in records
            if r.name == "kb_core.analysis.reanalysis"] == [
        ("WARNING", f"[reanalyzed] bad reply for {n.id}: extract_entities on claude-cli:m1: "
                    "entities: expected a list")]


def test_reanalysis_stops_its_batch_when_the_brake_trips(kb, pool):
    _due(kb, pool, "rb1")
    _due(kb, pool, "rb2")
    worker = ReanalysisWorker(kb, [_BadReply(brake=True)], ["notes"])
    assert worker.run() == 1                 # the second note was not started
    # The stub records nothing, so the pause the enricher would have written is set here:
    # the worker now gates on the provider it had not been given.
    kb.pause_provider("claude-cli")
    assert worker.run() == 0


def test_bad_replies_in_the_last_hour_are_not_a_provider_alarm(kb):
    for i in range(11):
        n = kb.upsert(_rec(f"h{i}"))
        kb.mark_enrichment_failed(
            n.id, error="MalformedReply: doc_kind on claude-cli:m1: kind: expected text",
            route=ROUTE)
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert not any("in the last hour" in p for p in problems)
    assert info["enrichment_failed_bad_reply_last_1h"] == 11
    assert info["enrichment_failed_transient_last_1h"] == 0
    assert info["enrichment_retry_pending"] == 11
    assert not any("enrichment_status='failed'" in p for p in problems)


def test_the_healthcheck_allows_the_wait_of_failures_on_two_models(kb, pool):
    # The healthcheck cannot know the routes the sweep counts over: at 41 minutes after a
    # second failure on another model the sweep may still be due, so the note is not stuck.
    n = kb.upsert(_rec("two"))
    kb.mark_enrichment_failed(n.id, error="MalformedReply: entity_gate", route=_TwoRoutes.GATE)
    kb.mark_enrichment_failed(n.id, error="MalformedReply: extract_entities",
                              route=_TwoRoutes.EXTRACT)
    _age_failures(pool, minutes=41)
    problems, warnings, info = [], [], {}
    healthcheck._db_signals(problems, warnings, info, dsn=_test_dsn())
    assert info["enrichment_failed"] == 1
    assert info["enrichment_retry_pending"] == 1
    assert not any("enrichment_status='failed'" in p for p in problems)


def test_a_sweep_with_no_failed_note_never_reads_the_routes(kb):
    # Reading a local client's route can ask the server its model: an idle tick must not.
    def routes():
        raise AssertionError("read on an idle tick")

    _pending(kb)
    assert kb.requeue_transient_failures(routes=routes) == 0


def test_a_sweep_with_no_note_due_never_reads_the_routes(kb, pool):
    # A note failed for good (an error no retry fixes) stays failed for as long as the
    # install keeps it, and a bad reply waits ten minutes: neither is a reason to ask a
    # local server its model on every tick.
    reads = []

    def routes():
        reads.append(1)
        return {ROUTE}

    stuck = _pending(kb, "stuck")
    kb.mark_enrichment_failed(stuck.id, error="ValueError: no such kind")
    waiting = _pending(kb, "waiting")
    kb.mark_enrichment_failed(waiting.id, error="MalformedReply: extract_entities",
                              route=ROUTE)
    assert kb.requeue_transient_failures(routes=routes) == 0
    assert reads == []
    _age_failures(pool, minutes=11)
    assert kb.requeue_transient_failures(routes=routes) == 1
    assert reads == [1]
    assert _row(pool, stuck.id)["enrichment_status"] == "failed"


def test_the_sweep_counts_a_failure_with_an_unknown_model_on_its_providers_model(kb, pool):
    # The first try failed while the local server's model name could not be read
    # (`local:?`), the second on `local:m1`: two tries of the one model, so the second
    # wait is 40 minutes and the next run is try 3, as the worker counts them.
    n = _pending(kb)
    kb.mark_enrichment_failed(n.id, error="MalformedReply: entity_gate", route="local:?")
    kb.mark_enrichment_failed(n.id, error="MalformedReply: extract_entities",
                              route="local:m1")
    _age_failures(pool, minutes=11)
    assert kb.requeue_transient_failures(routes={"local:m1"}) == 0
    _age_failures(pool, minutes=30)
    assert kb.requeue_transient_failures(routes={"local:m1"}) == 1
    assert _requeued_attempts(kb, n.id) == [3]
