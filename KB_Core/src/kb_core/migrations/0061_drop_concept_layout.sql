-- The concept map coordinates of 0058 (layout_x, layout_y, layout_angle, layout_radius) are
-- no longer computed, written or served: the dashboard places concepts from the lobes
-- instead. They were derived on every consolidation pass, so nothing is lost with them.
ALTER TABLE concepts DROP COLUMN IF EXISTS layout_x, DROP COLUMN IF EXISTS layout_y,
    DROP COLUMN IF EXISTS layout_angle, DROP COLUMN IF EXISTS layout_radius;
