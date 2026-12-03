-- Lobe affinity: the continuous picture behind each concept's one lobe (kb_core.lobes).
--
-- concepts.lobe_affinity — {lobe id: share}: the share of the concept's blended link
-- weight that goes to the concepts of each lobe, its own lobe included
-- (lobes.lobe_affinity). Shares sum to 1 over lobes; weight to lobe-less concepts is left
-- out; a lobe the concept has no link into is absent. A sub-concept carries its parent's.
-- NULL: no link into any lobe, or no pass has written it yet.
--
-- concept_lobes.links — {other lobe id: weight}: the blended link weight between this
-- lobe's concepts and the other lobe's (lobes.lobe_links). Symmetric between two rows, own
-- id absent. '{}': no link to another lobe, or no pass has written it yet.
--
-- Both are derived and rewritten by apply_concept_run every pass, in the same transaction
-- (and savepoint) as lobe_id and the lobes themselves. No foreign keys inside the JSON:
-- the read path (concepts_view) drops any id that is not an active lobe.

ALTER TABLE concepts ADD COLUMN lobe_affinity jsonb;
ALTER TABLE concept_lobes ADD COLUMN links jsonb NOT NULL DEFAULT '{}'::jsonb;
