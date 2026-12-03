-- Concept regions are renamed to concept LOBES (kb_core.lobes). A pure rename in place:
-- no column, type, default, constraint body or row changes, so every existing lobe keeps
-- its id, name, ring position and colour, and every concept keeps the lobe it points at.
-- 0054 created these objects under their old names and is never edited (its stem is the
-- version key every existing database has already recorded); this file renames them.
--
-- The primary key, check and foreign-key constraints were auto-named by Postgres from the
-- old table and column names; they are renamed too, so no object keeps the old name.
-- Renaming the primary-key constraint also renames its backing index.

ALTER TABLE concept_regions RENAME TO concept_lobes;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_regions_pkey TO concept_lobes_pkey;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_regions_name_source_check
    TO concept_lobes_name_source_check;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_regions_status_check
    TO concept_lobes_status_check;
ALTER TABLE concept_lobes RENAME CONSTRAINT concept_regions_last_run_id_fkey
    TO concept_lobes_last_run_id_fkey;
ALTER INDEX concept_regions_active RENAME TO concept_lobes_active;

ALTER TABLE concepts RENAME COLUMN region_id TO lobe_id;
ALTER TABLE concepts RENAME CONSTRAINT concepts_region_id_fkey TO concepts_lobe_id_fkey;
ALTER INDEX concepts_region RENAME TO concepts_lobe;
