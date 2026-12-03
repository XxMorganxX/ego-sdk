-- Each concept's place on the concept map, two views of one spectral layout of the
-- top-level concepts (kb_core.lobes): layout_x/layout_y, a point in the unit box
-- (spectral_layout), and layout_angle/layout_radius, a point on the wheel (radial_layout:
-- angle in radians from +x toward +y, radius in the unit disc, 1 = tied only to its own
-- lobe). Both aligned pass to pass. Written by apply_concept_run in the same transaction
-- as the concepts and lobes, every pass; a sub-concept carries its parent's point. NULL:
-- no place (no link to any other concept, the layout is off, or no pass has written one).
ALTER TABLE concepts ADD COLUMN layout_x real, ADD COLUMN layout_y real,
    ADD COLUMN layout_angle real, ADD COLUMN layout_radius real;
