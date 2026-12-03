-- The memory set of each concept lobe as it was last written, so a RETIRED lobe keeps its
-- last membership. Lobe identity carries by memory overlap (consolidate._plan_lobes); an
-- active lobe's set can be read from its concepts, but once a lobe retires its concepts
-- move on and the set is lost. With it stored, a lobe whose cluster re-forms within the
-- revive window comes back as itself (same id, name, colour and first_seen_at).
--
-- Written by apply_concept_run in the same transaction as the lobes: every kept lobe's
-- rows are replaced; a lobe retired in that pass keeps the rows of the pass it was last
-- kept in. node_id has no foreign key to nodes on purpose: the snapshot is history, and a
-- deleted memory only lowers the overlap a revival needs.

CREATE TABLE concept_lobe_members (
    lobe_id uuid NOT NULL REFERENCES concept_lobes(id) ON DELETE CASCADE,
    node_id uuid NOT NULL,
    PRIMARY KEY (lobe_id, node_id)
);

-- Backfill the active lobes, so one retired by the first pass after this migration is
-- revivable too. Lobes retired before it have no stored membership and cannot be revived.
INSERT INTO concept_lobe_members (lobe_id, node_id)
SELECT DISTINCT c.lobe_id, cm.node_id
FROM concepts c
JOIN concept_members cm ON cm.concept_id = c.id
JOIN concept_lobes l ON l.id = c.lobe_id AND l.status = 'active'
WHERE c.status = 'active' AND cm.member_kind = 'memory';
