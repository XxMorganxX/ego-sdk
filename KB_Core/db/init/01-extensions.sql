-- Runs once, on first cluster initialization (empty kb_pgdata volume).
-- Enables the three extensions kb-mcp relies on: ltree, pgvector and pg_trgm. The
-- app's own SQL migrations also `CREATE EXTENSION IF NOT EXISTS` each of them, but
-- doing it here makes the cluster ready immediately, pre-creates pgvector for the
-- embedding columns (the app role may not create it: it is not a trusted
-- extension), and leaves no extension for a migration to install.
CREATE EXTENSION IF NOT EXISTS ltree;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
