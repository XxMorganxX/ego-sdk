-- Bring back, once, the notes an agent wrote that the triage gate retired.
--
-- The gate is no longer asked about a note with source 'agent': such a note holds what its
-- writer chose to keep, and a model's verdict that it is stale is not one it should carry.
-- This statement takes back the verdicts the gate gave before that, and nothing else.
--
-- The row does not say who retired a note. Two callers write dead_at and a free-text
-- dead_reason: the gate, inside a run that asked it, and a person, through the dashboard
-- API's retire route. Neither writes a log row. What tells them apart is the order of the
-- stamps inside the run that asked the gate:
--
--   * In the enrichment lane the note is claimed (the enrichment row of node_processing
--     gets its started_at), the gate's verdict sets dead_at, and the run's settle sets
--     enriched_at and last_gate_analyzed_at to the same instant in one statement. So
--     started_at <= dead_at <= enriched_at = last_gate_analyzed_at. A later claim of the
--     same note moves started_at past the death.
--   * In re-analysis only live notes are selected, so a gate clock stamped at or after the
--     death means the note died inside the batch that selected it. Re-analysis stamps the
--     gate clock and the recrawl row's last_done_at in one transaction, with the same
--     instant, and the note's first enrichment ended earlier. So
--     enriched_at < dead_at <= last_gate_analyzed_at = recrawl last_done_at.
--
-- A note retired by hand outside its own run carries neither order: its gate clock is
-- older than its death or, when a later lane run stamped the clock again, that run's
-- claim is later than its death. The exception is a note the gate had already retired:
-- KnowledgeBase.mark_dead keeps an existing dead_at and only replaces dead_reason, so a
-- person who retires such a note again through the dashboard API's retire route leaves
-- the gate's stamps in place, and the note is revived. The guide's first query lists it.
--
-- The one case the stamps cannot tell from a verdict is a note retired by hand (the
-- dashboard API's retire route, which no shipped client calls) while its own run was
-- open, and that window is longer than the gate's call. KnowledgeBase.claim_enrichment
-- moves a whole batch to 'processing' in one statement, so every note of the batch gets
-- the same started_at, and EnrichmentWorker.run then processes them one after another
-- (minutes each on a command-line model). In the code that wrote these rows a dead note's
-- lane run still asked the gate and its settle stamped the gate clock. So a note retired at
-- any moment from the claim of its batch to its own settle, also while it was only
-- waiting behind the notes before it, carries the lane order and is revived. Re-analysis
-- has the same shape: ReanalysisWorker.run (and the re-analysis backfill) selects its batch
-- of live notes once, and a note retired by hand while earlier notes of that batch run is
-- then processed and stamped after its death. An operator who retired agent notes through
-- that route should run the first query of the operator guide (docs/operations.md, "Agent
-- notes an earlier version retired"), which lists what this statement revives, before
-- updating.
--
-- The re-analysis order also asks for a note at 'done'. Two earlier migrations filled
-- these stamps from the general analysis clock, which a failed lane run also writes:
-- 0022_node_processing.sql seeded each recrawl row's last_done_at from it, and
-- 0046_recrawl_cursor_lifecycle.sql seeded last_gate_analyzed_at from it. A note retired
-- by hand and then failed by a later lane run before those were applied carries the
-- re-analysis order without any verdict, but it is at 'failed' or back at 'pending', never
-- at 'done': only a completed lane run writes 'done', and it sets enriched_at past the
-- death. A note the gate retired during re-analysis is at 'done', because re-analysis
-- selects only such notes and never writes the status. The lane order needs no such
-- guard: a seeded enrichment row has no started_at.
--
-- Three kinds of gate-retired agent note carry neither order and stay retired: one whose
-- killing run in the enrichment lane ended as a failure or a deferral, or whose killing
-- re-analysis run was stopped by a provider outage (ProviderUnavailable leaves the node
-- unstamped), one claimed again since (every note retired before a kb-reset-entities run
-- that re-queued the notes is one), and one retired in the enrichment lane before
-- 0022_node_processing.sql existed, whose enrichment row was seeded without a started_at
-- (0015_memory_dead.sql added dead_at earlier). The last kind
-- exists only on a database older than 0022; an install that started from a published
-- release has none. A re-analysis run that failed after the verdict (an exception, or a
-- reply that could not be used on a later pass) is not one of them: its failure is
-- recorded by mark_analysis_failed, which stamps the gate clock and the recrawl row's
-- last_done_at together as a completion does, so that note carries the re-analysis order
-- and is revived.
--
-- A revived row is left as KnowledgeBase.revive leaves it: dead_at and dead_reason are
-- cleared and nothing else is written, so the note keeps its status, cursors and
-- timestamps and is not queued. Re-analysis looks at it next. Running the statement again
-- changes nothing, because a revived row has no dead_at.
UPDATE nodes AS n
SET dead_at = NULL, dead_reason = NULL
WHERE n.source = 'agent'
  AND n.type = 'note'
  AND n.dead_at IS NOT NULL
  AND n.last_gate_analyzed_at >= n.dead_at
  AND (
        (n.enriched_at = n.last_gate_analyzed_at
         AND EXISTS (SELECT 1 FROM node_processing p
                     WHERE p.node_id = n.id AND p.task = 'enrichment'
                       AND p.started_at <= n.dead_at))
     OR (n.enrichment_status = 'done'
         AND n.enriched_at < n.dead_at
         AND EXISTS (SELECT 1 FROM node_processing p
                     WHERE p.node_id = n.id AND p.task = 'recrawl'
                       AND p.last_done_at = n.last_gate_analyzed_at))
      );
