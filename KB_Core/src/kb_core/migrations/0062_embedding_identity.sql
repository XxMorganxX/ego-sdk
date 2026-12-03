-- Which embedder made this database's vectors: the provider, the model it served, the
-- width of a vector and the instruction a query is wrapped in. Vectors from two embedders
-- that differ in any of these cannot be compared with each other, so a database holds the
-- vectors of one, and this table says which.
--
-- It holds at most one row: the primary key is a boolean that the check allows only one
-- value of. The row is created by the first write path that embeds (ingestion, the entity
-- re-embed, concept labelling, the embedding backfill), after a reply of the right width.
-- A read path only compares against it and never creates it, so a search can never decide
-- what a database's vectors are. The engine never updates or deletes the row: an embedder
-- other than the recorded one is refused, not recorded over.
--
-- `adopted` is true when the database already held vectors at the moment the row was
-- written, that is, a database from before embedders were recorded, whose vectors the
-- local embedder made.
CREATE TABLE embedding_identity (
    singleton         boolean     PRIMARY KEY DEFAULT true CHECK (singleton),
    provider          text        NOT NULL,
    model             text        NOT NULL,
    dimensions        integer     NOT NULL,
    query_instruction text        NOT NULL,
    adopted           boolean     NOT NULL DEFAULT false,
    recorded_at       timestamptz NOT NULL DEFAULT now()
);
