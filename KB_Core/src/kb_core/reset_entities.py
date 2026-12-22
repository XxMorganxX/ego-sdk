"""`kb-reset-entities` — wipe the derived entity layer and prep memories for requeue.

Packages the two KnowledgeBase admin operations into one guarded command:
  1. (default) a pg_dump backup of the whole DB — the wipe is irreversible, so back up first;
  2. reset_entities()    — delete every entity node and its entities/links/candidates rows;
  3. requeue_enrichment() — flag memory notes 'pending' (clearing enriched_hash) so the
                            taxonomy rebuilds on the next enrichment run.

Memories themselves are never touched — only the derived entity layer. This does NOT run
enrichment; start the ingest daemon afterwards (e.g. `kb-dev`) to actually rebuild. Operates
on an already-migrated database (data-only — it does not run migrations).

Deleting entity nodes also cascades away every concept's entity members (and any
entity-anchored concept constraints/overrides); rosters re-attach automatically once
enrichment drains and the consolidate daemon's churn trigger fires.
"""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime

from psycopg.conninfo import conninfo_to_dict
from psycopg_pool import ConnectionPool

from kb_core import logs
from kb_core.backup import pg_child
from kb_core.config import database_url
from kb_core.db import PUBLIC_SCHEMA, MigrationsPending
from kb_core.engine import require_migrated, open_or_exit
from kb_core.entities import ENTITY_SOURCE

# The entity layer (removed) vs. memories (preserved) — shown before any change.
# concept_entity_members rides along: concept_members.node_id cascades on the entity-node
# delete, so every concept's entity roster empties too (rebuilt by the consolidate daemon
# once enrichment drains — see consolidate_daemon.py).
_REMOVED = ("entity_nodes", "entities", "entity_candidates", "entity_links",
            "concept_entity_members")


def _counts(pool: ConnectionPool) -> dict:
    """Read-only snapshot of the entity layer + the preserved memory count."""
    queries = {
        "entity_nodes": ("SELECT count(*) AS n FROM nodes WHERE source = %s", (ENTITY_SOURCE,)),
        "entities": ("SELECT count(*) AS n FROM entities", ()),
        "entity_candidates": ("SELECT count(*) AS n FROM entity_candidates", ()),
        "entity_links": ("SELECT count(*) AS n FROM entity_links", ()),
        "concept_entity_members": (
            "SELECT count(*) AS n FROM concept_members WHERE member_kind = 'entity'", ()),
        "notes": ("SELECT count(*) AS n FROM nodes WHERE type = 'note'", ()),
    }
    with pool.connection() as conn:
        return {k: conn.execute(q, p).fetchone()["n"] for k, (q, p) in queries.items()}


def _backup(dsn: str, *, out_dir: str, container: str, schema: str = PUBLIC_SCHEMA) -> str:
    """pg_dump the engine's data to `<out_dir>/<db>_pre_entity_reset_<ts>.sql`.

    `schema` is the schema the engine keeps its tables in. For `public` that is the whole
    database, as ever. For any other schema only that schema is dumped: the rest of the
    database belongs to a host application, which the wipe does not touch and whose tables
    the engine's role cannot read.

    Prefers a host `pg_dump`; falls back to `docker exec <container> pg_dump` when the client
    isn't on PATH (the DB commonly runs only in the container). Returns the file path.

    The password travels as PGPASSWORD in the child's environment, never in argv (which any
    user can read with `ps`); `docker exec -e PGPASSWORD` forwards it by name. The dump holds
    everything the engine stores, so it is created 0600 inside a 0700 directory.
    """
    info = conninfo_to_dict(dsn)
    dbname = info.get("dbname", "kb")
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(out_dir, f"{dbname}_pre_entity_reset_{ts}.sql")
    argv_dsn, env = pg_child(dsn)
    scope = [] if schema == PUBLIC_SCHEMA else ["--schema", schema]
    old_umask = os.umask(0o077)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    finally:
        os.umask(old_umask)
    with os.fdopen(fd, "wb") as out:
        if shutil.which("pg_dump"):
            # The connection string stays the last argument, where it always was.
            subprocess.run(["pg_dump", *scope, argv_dsn], check=True, stdout=out, env=env)
        else:
            subprocess.run(
                ["docker", "exec", "-e", "PGPASSWORD", container,
                 "pg_dump", "-U", info.get("user", "kb"), "-d", dbname, *scope],
                check=True, stdout=out, env=env,
            )
    return path


def main(argv: "list[str] | None" = None) -> int:
    logs.configure_entry_point()
    p = argparse.ArgumentParser(
        prog="kb-reset-entities",
        description="Wipe the derived entity layer and flag memories for re-enrichment.")
    p.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    p.add_argument("--dry-run", action="store_true",
                   help="show what would be removed, then exit without changing anything")
    p.add_argument("-y", "--yes", action="store_true",
                   help="skip the interactive confirmation (for scripted use)")
    p.add_argument("--no-backup", action="store_true",
                   help="skip the pre-wipe pg_dump backup (NOT recommended)")
    p.add_argument("--no-requeue", action="store_true",
                   help="wipe only; don't flag memories 'pending' for re-enrichment")
    p.add_argument("--backup-dir", default="backups",
                   help="directory for the pre-wipe dump (default: ./backups)")
    p.add_argument("--db-container",
                   default=f"{os.environ.get('KB_COMPOSE_PROJECT') or 'kb_mcp'}_db",
                   help="docker container to dump from when pg_dump isn't on PATH "
                        "(default: <KB_COMPOSE_PROJECT>_db, i.e. kb_mcp_db)")
    args = p.parse_args(argv)

    if not args.database_url:
        # No URL on the command line and no KB_DATABASE_URL: the kb.toml this process
        # reads, when KB_CONFIG names one, says which variable holds it.
        args.database_url, variable = database_url()
        if not args.database_url:
            p.error(f"provide --database-url or set {variable}")

    # No migrate. The KnowledgeBase (and the policy it loads) is not built until after the
    # counts, the confirmation and the backup: the engine builds it on first use.
    engine = open_or_exit("kb-reset-entities", dsn=args.database_url)
    pool = engine.pool
    try:
        # Still no migrate. Under `[database] migrate = "manual"` a schema that lacks a
        # migration is refused before anything is counted; otherwise this does nothing.
        try:
            require_migrated(engine)
        except MigrationsPending as exc:
            print(f"kb-reset-entities: {exc}", file=sys.stderr, flush=True)
            return 1
        before = _counts(pool)
        print("Entity layer to remove (memories are preserved):")
        for key in _REMOVED:
            print(f"  {key:24} {before[key]}")
        print(f"  {'notes (preserved)':24} {before['notes']}")
        if not args.no_requeue:
            print(f"\nWill flag {before['notes']} memory notes 'pending' for re-enrichment.")

        if args.dry_run:
            print("\n--dry-run: no changes made.")
            return 0

        if not args.yes:
            dbname = conninfo_to_dict(args.database_url).get("dbname", "")
            reply = input(
                f"\nDestructive + irreversible. Type the database name ({dbname!r}) to confirm: "
            ).strip()
            if reply != dbname:
                print("Aborted — confirmation did not match.", file=sys.stderr)
                return 1

        if not args.no_backup:
            # Scoped to the schema the engine lives in: beside a host application, a dump
            # of the whole database would need tables the engine's role cannot read.
            written = _backup(args.database_url, out_dir=args.backup_dir,
                              container=args.db_container, schema=engine.schema)
            print(f"Backup written: {written}")

        kb = engine.kb
        print(f"Wiped entities: {kb.reset_entities()}")
        if not args.no_requeue:
            print(f"Requeued {kb.requeue_enrichment()} memory notes (status='pending').")

        after = _counts(pool)
        print("Post-state: " + " ".join(f"{k}={after[k]}" for k in _REMOVED))
    finally:
        engine.close()

    print("\nDone. Start the ingest daemon (e.g. `kb-dev`) to rebuild the taxonomy; once "
          "enrichment drains, the consolidate daemon re-attaches entities to concepts "
          "automatically (churn trigger — no manual kb-consolidate needed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
