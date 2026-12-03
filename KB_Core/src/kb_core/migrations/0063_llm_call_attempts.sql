-- Bad model replies per subject, for the calls that run on every tick of a daemon rather
-- than once per note: the meaning judge (subject: a candidate's normalized name), the merge
-- judge (a pair of entity ids) and the describer (an entity's node id). A note's own
-- enrichment counts its tries from ingest_log instead and has no row here.
--
-- One row per (call, subject) that drew a bad reply and has not had a usable one since:
-- `attempts` bad replies in a row on `route` (provider:model), the last at `last_at`, for
-- `last_reason` (the place in the reply and what was expected there, never reply text).
-- The subject is held back between tries (10 and 40 minutes by default, the enrichment
-- lane's own spacing) and, at the limit, for 30 days or until the route changes. A usable
-- reply deletes the row; kb-reset-entities empties the table, since every subject it names
-- is gone.
CREATE TABLE llm_call_attempts (
    call        text        NOT NULL,
    subject     text        NOT NULL,
    route       text        NOT NULL DEFAULT '',
    attempts    integer     NOT NULL CHECK (attempts > 0),
    last_reason text        NOT NULL,
    last_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (call, subject)
);
