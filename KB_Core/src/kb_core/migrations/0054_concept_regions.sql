-- Concept regions: clusters of top-level concepts, found by running Leiden a second time
-- over a graph whose vertices are concepts (kb_core.regions). Like concepts, regions are
-- DERIVED and DISPOSABLE: every consolidation pass recomputes them, carries ids for
-- regions whose memory members overlap a previous region, and RETIRES (never deletes) the
-- rest. Written in the same transaction as the concepts (apply_concept_run).
--
-- `position` is the ring order the graph lays regions out in (0-based, dense among active
-- regions). `color_index` is a palette slot fixed when the region is created and never
-- changed afterwards, so a carried region keeps its colour. `name_source` says whether
-- the name came from the labeller ('llm') or is a placeholder ('fallback'); only new
-- regions and 'fallback' ones are sent to the labeller again.

CREATE TABLE concept_regions (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name          text NOT NULL,
    description   text,
    name_source   text NOT NULL DEFAULT 'fallback'
                  CHECK (name_source IN ('llm', 'fallback')),
    status        text NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'retired')),
    position      int  NOT NULL DEFAULT 0,   -- ring order, 0-based, dense among active
    color_index   int  NOT NULL DEFAULT 0,   -- palette slot, fixed at creation
    concept_count int  NOT NULL DEFAULT 0,   -- top-level concepts
    member_count  int  NOT NULL DEFAULT 0,   -- distinct memory members
    last_run_id   bigint REFERENCES concept_runs(id),
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    retired_at    timestamptz
);
CREATE INDEX concept_regions_active ON concept_regions (status) WHERE status = 'active';

-- Sub-concepts take their parent's region; a concept no region claims keeps NULL.
ALTER TABLE concepts ADD COLUMN region_id uuid REFERENCES concept_regions(id) ON DELETE SET NULL;
CREATE INDEX concepts_region ON concepts (region_id) WHERE region_id IS NOT NULL;
