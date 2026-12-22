"""Two-phase enrichment: a scheduled worker that drains 'pending' nodes off the hot path."""

import contextvars
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Protocol, runtime_checkable

from kb_core import enrich_retry, telemetry
from kb_core.domain import AGENT_SOURCE, Node
from kb_core.ingest.inference import ProviderUnavailable
from kb_core.knowledge_base import KnowledgeBase
from kb_core.reply import MalformedReply

_log = logging.getLogger(__name__)


@runtime_checkable
class Enricher(Protocol):
    name: str

    def enrich(self, node: Node, kb: KnowledgeBase, *,
               only: "set[str] | None" = None) -> "dict | None":
        """Expensive analysis -> derived fields (summary, embedding, …) in place.

        MUST NOT change identity or placement — only enrich an existing node.
        `only` restricts the run to the named passes (recrawl's dependency gate uses
        it to run just the pass whose dependency moved); None runs every configured
        pass.
        May return a report dict — `providers` names the model backends that served this
        node, `passes` names the LLM passes that actually executed and `not_reached` the
        configured ones this run did not ask; None = nothing to report. The worker merges
        providers (and, for a note an agent wrote, the executed passes) into the
        enrichment_done log detail, uses executed passes to stamp only
        the dependency cursors the node actually saw, and clears the cursors of a pass
        not reached (for a note an agent wrote that completes with no pass at all, only
        when its text moved since its last completion).
        """
        ...


def _done_detail(node: Node, providers: "set[str]", passes: "set[str]") -> dict:
    """The detail of a note's `enrichment_done` row: the model backends that served it
    (`providers`), named only when there is one, so a run that asked no model logs the
    row's usual `{}` shape; and, for a note an agent wrote (source `AGENT_SOURCE`) only,
    the LLM passes that ran on it (`passes`), likewise only when there is one.

    `passes` is the lane's own record that a model was asked about the text this row
    completes. `KnowledgeBase.queue_agent_notes` reads it rather than the class and kind
    cursors, which re-analysis stamps as well: re-analysis runs only extraction and the
    document kind, so a cursor it stamped on a note the lane settled with no pass does not
    mean the note had class discovery or classification. Nothing reads it for any other
    source, so a note of another source keeps exactly the row it always had."""
    detail: dict = {}
    if providers:
        detail["providers"] = sorted(providers)
    if passes and getattr(node, "source", None) == AGENT_SOURCE:
        detail["passes"] = sorted(passes)
    return detail


def enricher_routes(enrichers: "list[Enricher]") -> "set[str]":
    """The routes (`provider:model`) of every model call `enrichers` are configured with:
    what a note's tries are counted over, by the worker (EnrichmentWorker._routes) and by
    the retry sweep the ingest daemon runs beside it, so the two count the same tries. An
    enricher with no `routes` contributes none. A local route learns its model name from
    the server only once it has answered, so a reader takes it as late as it can."""
    routes: "set[str]" = set()
    for enricher in enrichers:
        read = getattr(enricher, "routes", None)
        if callable(read):
            try:
                routes.update(r for r in read() if isinstance(r, str))
            except Exception:
                # Advisory: without it the count falls back to the failing route alone.
                pass
    return routes


class EnrichmentWorker:
    """Drains claimed nodes through every enricher.

    `concurrency` > 1 processes the claimed batch on a thread pool. Nodes are independent —
    `claim_enrichment` hands out disjoint sets via `FOR UPDATE SKIP LOCKED` and flips them to
    'processing' before releasing the lock — so the only shared state is the KnowledgeBase's
    connection pool (psycopg_pool is thread-safe) and the enrichers, which hold no per-node
    state. Passes WITHIN a node stay ordered: they form a dependency chain (entity_gate must
    suppress the entity passes before they run; later user templates interpolate earlier pass
    outputs), so only the across-node loop is widened.

    Concurrency is bounded by the pool, not by this number: `open_pool` defaults to
    `max_size=4` and `pool.connection()` BLOCKS ~30s before raising `PoolTimeout`, so a caller
    raising concurrency must raise the pool with it (the ingest daemon does). It is also
    bounded by routing — a pass routed `local` goes to the single-flight inference server, so
    workers serialise there no matter how wide this is (see `inference.toml`).

    A provider outage ends the batch: after the first ProviderUnavailable (or once a provider
    in `gate_providers` is paused), every claimed node not yet started goes back to
    'pending' untouched. Otherwise an offline tenant agent would cost one full agent
    timeout per claimed node, and leave one expired llm_jobs row for each.

    A bad model reply (MalformedReply) fails its pass, not the note: the enrichers after it
    still run, so the note is embedded whatever its model answered. The note is then marked
    failed for the retry sweep until its last try on the configured routes
    (kb_core.enrich_retry), and
    done on the last one, or at once for a reply cut off at the token limit, with the failed
    pass recorded on the completion row and, for a vocabulary pass, as attempted. A reply
    that tripped the brake (too many bad replies in a row on its route) ends the batch as an
    outage does.

    A note can be edited while its run is in flight: an agent that writes a note and
    corrects it a moment later is the ordinary case. Every settle therefore hands the store
    the content hash the note was claimed with (`claimed_hash`). When the stored hash has
    moved since, the note goes back to 'pending' with nothing recorded, so the run on the
    old text is neither the new text's completion nor one of its tries, and the next batch
    processes the new text. An edit that leaves the title and text as claimed (a summary
    alone, or an edit undone before the settle) does not move the hash and settles as
    usual.
    """

    def __init__(self, kb: KnowledgeBase, enrichers: "list[Enricher]", *,
                 concurrency: int = 1, gate_providers: "tuple[str, ...]" = ()) -> None:
        self._kb = kb
        self._enrichers = enrichers
        self._concurrency = max(1, int(concurrency))
        self._gate = tuple(gate_providers)
        self._warned = False

    def _warn_once(self, what: str, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            _log.warning(f"[enrichment] {what} failed, proceeding as not paused: "
                         f"{type(exc).__name__}: {exc}")

    def _held(self, outage: threading.Event) -> bool:
        """True once this batch hit an outage, or while a gated provider is paused. Fails
        OPEN: the pause read is advisory, and a transient DB error here must not strand
        the claimed batch at 'processing' (only a daemon boot requeues those)."""
        if outage.is_set():
            return True
        try:
            return any(self._kb.provider_paused(p) is not None for p in self._gate)
        except Exception as exc:
            self._warn_once("pause check", exc)
            return False

    def _process(self, node: Node, *, class_hash: str, kind_hash: str,
                 outage: "threading.Event | None" = None) -> bool:
        """One node through every enricher. Never raises: a failure is recorded against that
        node alone so one bad memory can't abort the batch (or, in the pool, its siblings).
        Returns True if the node was tried, False if it was handed back untouched."""
        return self._settle(node, class_hash=class_hash, kind_hash=kind_hash,
                            outage=outage) != telemetry.HANDED_BACK

    @telemetry.enrichment_note
    def _settle(self, node: Node, *, class_hash: str, kind_hash: str,
                outage: "threading.Event | None" = None) -> str:
        """`_process`, returning how the note ended: `done`, `bad_reply` (its run is
        recorded as a try, or as done on the last one), `deferred` (its provider is down),
        `failed`, or `handed_back` untouched. The value of the span and metric attribute
        `kb.outcome`."""
        outage = outage if outage is not None else threading.Event()
        if self._held(outage):
            try:
                self._kb.release_enrichment_claim(node.id)
                return telemetry.HANDED_BACK
            except Exception as exc:
                # Fail open: run the node as before rather than leave it at 'processing'.
                self._warn_once("pause check (hand-back)", exc)
        try:
            providers: "set[str]" = set()
            passes: "set[str]" = set()
            not_reached: "set[str]" = set()
            bad: "MalformedReply | None" = None

            def merge(report) -> None:
                if isinstance(report, dict) and isinstance(report.get("providers"), list):
                    providers.update(p for p in report["providers"]
                                     if isinstance(p, str))
                if isinstance(report, dict) and isinstance(report.get("passes"), list):
                    passes.update(p for p in report["passes"] if isinstance(p, str))
                if isinstance(report, dict) and isinstance(report.get("not_reached"), list):
                    not_reached.update(p for p in report["not_reached"]
                                       if isinstance(p, str))

            for enricher in self._enrichers:
                try:
                    report = enricher.enrich(node, self._kb)
                except MalformedReply as exc:
                    if bad is not None:
                        raise               # a second one: the handler below, as any error
                    # A reply that could not be used fails that pass, not the note: the
                    # enrichers after it (the embedding step among them) still run, so a
                    # note is searchable whatever its model answered.
                    bad = exc
                    if exc.brake:
                        outage.set()        # the rest of this batch goes back untouched
                    report = exc.report
                merge(report)
            if bad is None:
                # A note an agent wrote, completed with no LLM pass at all (the LLM passes
                # off, an enrichment file with no pass, no enricher): when its text moved
                # since its last completion, the class and kind cursors of that earlier
                # text are cleared in the settle, so re-analysis finds extraction and the
                # document kind due once the passes are back. A note completed again on
                # the same text keeps them: its cursors already answer for that text.
                # Otherwise a pass an enricher reports as not reached never saw this text,
                # and its cursors are cleared. Named only when set, so a run that reports
                # none settles with the keywords it always used, as a note of any other
                # source does.
                resets = {}
                if not passes and getattr(node, "source", None) == AGENT_SOURCE:
                    resets["reset_if_text_moved"] = True
                else:
                    if "extract_entities" in not_reached and "extract_entities" not in passes:
                        resets["reset_class"] = True
                    if "doc_kind" in not_reached and "doc_kind" not in passes:
                        resets["reset_kind"] = True
                # also logs enrichment_done (ingest_log), carrying who served it and,
                # for an agent's note, which passes ran
                self._kb.mark_enriched(
                    node.id,
                    class_hash=class_hash if "extract_entities" in passes else None,
                    kind_hash=kind_hash if "doc_kind" in passes else None,
                    gate="entity_gate" in passes,
                    detail=_done_detail(node, providers, passes) or None,
                    claimed_hash=node.content_hash, **resets)
                return telemetry.DONE
            self._settle_bad_reply(node, bad, providers=providers, passes=passes,
                                   class_hash=class_hash, kind_hash=kind_hash)
            return telemetry.BAD_REPLY
        except ProviderUnavailable as exc:
            # The PROVIDER is down (quota window, auth outage), not the document.
            # mark_enrichment_failed would pin this node terminal; instead hand it
            # back to the queue and pause the lane so the rest of the backlog isn't
            # burned through a dead provider (over a hundred nodes in minutes, once).
            self._kb.defer_enrichment(node.id, provider=exc.provider,
                                      until=exc.until, reason=f"{type(exc).__name__}: {exc}")
            outage.set()                    # the rest of this batch goes back untouched
            return telemetry.DEFERRED
        except Exception as exc:
            # Capture the reason so the failure is explainable in the ingest log,
            # not just a bare 'failed' status (also logs enrichment_failed).
            self._kb.mark_enrichment_failed(node.id, error=f"{type(exc).__name__}: {exc}",
                                            claimed_hash=node.content_hash)
            return telemetry.FAILED

    def _settle_bad_reply(self, node: Node, exc: MalformedReply, *, providers: "set[str]",
                          passes: "set[str]", class_hash: str, kind_hash: str) -> None:
        """Record one bad reply as this try of the note, once every enricher has run.

        Before the last try the note is marked failed with the route, and the retry sweep
        picks it up after its wait. Tries are counted over every route the enrichers are
        configured with now (`_routes`): the passes of one run can ride different models,
        and a bad reply from each must share the note's one budget rather than get a
        budget per model. A failure on a route no pass uses any more (the host changed its
        model) does not count, so a changed model starts again.

        On the last try, or at once for a reply cut off at the token limit (the same input
        is cut the same way), the note is marked done: the passes that did run stamp their
        cursors as on any run, and the failed pass is recorded as attempted, so re-analysis
        asks it again only once its vocabulary moves. A failed gate clears the gate clock,
        so re-analysis asks the gate once. The passes after the failed one never ran on
        this version of the note: those with a re-analysis cursor (extraction, the document
        kind, the gate) have it cleared, so re-analysis runs them, which matters for a note
        enriched before, whose cursors still hold the answers about its old text. A pass
        with no cursor runs again when the note changes. The failure row's error is the
        reply's place and expectation, never text from the reply."""
        tries = self._kb.enrichment_tries(node.id, route=exc.route,
                                          routes=self._routes()) + 1
        if exc.retryable and tries < enrich_retry.max_attempts():
            # The leading type name is the one the retry sweep and the healthcheck read.
            self._kb.mark_enrichment_failed(
                node.id, error=f"{enrich_retry.BAD_REPLY_ERROR_TYPE}: {exc}", route=exc.route,
                claimed_hash=node.content_hash)
            return
        detail = _done_detail(node, providers, passes)
        detail["failed_pass"] = exc.call
        if exc.route is not None:
            detail["route"] = exc.route
        detail["reason"] = exc.reason
        detail["tries"] = tries
        not_reached = set((exc.report or {}).get("not_reached") or ())
        self._kb.mark_enriched(
            node.id,
            class_hash=class_hash if "extract_entities" in passes else None,
            kind_hash=kind_hash if "doc_kind" in passes else None,
            gate="entity_gate" in passes,
            attempted_class_hash=class_hash if exc.call == "extract_entities" else None,
            attempted_kind_hash=kind_hash if exc.call == "doc_kind" else None,
            reset_class="extract_entities" in not_reached,
            reset_kind="doc_kind" in not_reached,
            reset_gate=exc.call == "entity_gate" or "entity_gate" in not_reached,
            detail=detail,
            claimed_hash=node.content_hash)

    def _routes(self) -> "set[str]":
        """The routes (`provider:model`) of every model call the enrichers are configured
        with, read after the calls of this run (a local route learns its model name from
        the server only once it has answered). An enricher with no `routes` contributes
        none."""
        return enricher_routes(self._enrichers)

    @telemetry.enrichment_batch
    def run(self, *, limit: int = 10) -> int:
        # Capture the vocabularies BEFORE the passes run: those are the inputs the resulting
        # answers actually saw. Stamping a post-run vocabulary could swallow a vocabulary
        # change caused by the run itself (for example a doc-kind crossing support threshold).
        class_hash = self._kb.active_class_hash()
        kind_hash = self._kb.doc_kind_vocab_hash()
        nodes = self._kb.claim_enrichment(limit)
        process = partial(self._process, class_hash=class_hash, kind_hash=kind_hash,
                          outage=threading.Event())
        # Returns the nodes actually TRIED: ones handed back after an outage don't count.
        if self._concurrency == 1 or len(nodes) < 2:
            # Serial path kept exact: the default must not change behaviour or ordering.
            return sum(1 for node in nodes if process(node))
        with ThreadPoolExecutor(max_workers=min(self._concurrency, len(nodes)),
                                thread_name_prefix="enrich") as pool:
            if telemetry.enabled():
                # A pool thread does not inherit this thread's context, so each note runs
                # in a copy of it, and its span is a child of the batch's. One copy per
                # note: a context cannot be entered by two threads at once.
                contexts = [contextvars.copy_context() for _ in nodes]
                tried_each = pool.map(lambda ctx, node: ctx.run(process, node), contexts, nodes)
            else:
                tried_each = pool.map(process, nodes)
            # sum() forces completion before returning, so the caller's count is honest and
            # the next scheduler tick can't overlap this batch with its own claim.
            return sum(1 for tried in tried_each if tried)
