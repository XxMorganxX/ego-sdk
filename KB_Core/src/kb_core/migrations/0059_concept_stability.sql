-- Concept stability (kb_core.consolidate / kb_core.concepts.find_communities): the state a
-- pass needs to carry concepts across runs instead of rebuilding them from scratch.
--
-- concepts.label_basis — the memory members a concept's label (or, for a held cluster, its
-- incoherent verdict) was last judged on. A pass reuses the stored label without asking
-- the labeller again while the cluster's memories stay within the relabel overlap of this
-- set. NULL (every row written before this migration) means "unknown": the pass compares
-- against the stored members instead and records them as the basis on first reuse. No
-- foreign key: it is history, and a deleted memory only lowers the overlap.
--
-- concepts.incoherent_strikes — consecutive incoherent verdicts. On an ACTIVE concept, 1
-- means the labeller called it incoherent once and the concept was kept with its stored
-- label (the two-strike rule). On a RETIRED concept, > 0 marks a HELD cluster: the
-- labeller judged it incoherent, the row keeps its members, and a pass that finds the same
-- cluster again discards it without a new judgment. A held row is never shown (every
-- read path filters status = 'active'); 0 on a retired row is an ordinary retired concept,
-- which a pass may revive.
--
-- concept_partition — every vertex of the consolidation graph (memories and entities) with
-- its level-0 cell and, inside a re-clustered cell, its level-1 cell, as the last applying
-- pass found them before curation constraints. The warm start of the next pass. Replaced
-- whole by apply_concept_run in the same transaction as the concepts. No foreign key to
-- nodes on purpose: a deleted node simply drops out of the next restriction.

ALTER TABLE concepts ADD COLUMN label_basis uuid[],
    ADD COLUMN incoherent_strikes int NOT NULL DEFAULT 0;

-- The revival / hold pool: retired rows by recency.
CREATE INDEX concepts_retired_recent ON concepts (retired_at DESC)
    WHERE status = 'retired';

CREATE TABLE concept_partition (
    node_id uuid PRIMARY KEY,
    cell    int  NOT NULL,
    subcell int
);
