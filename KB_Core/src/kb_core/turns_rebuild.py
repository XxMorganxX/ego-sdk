"""kb-turns-rebuild: re-derive mcp_trace.turn_id for every row at the gap in force.

Run after changing TURN_GAP_S in knowledge_base.py. The write path applies the new
constant to new rows on its own; this makes history agree with it. Idempotent. The
rebuild takes an EXCLUSIVE lock on mcp_trace for its transaction, so live trace
writes wait for it rather than race it (reads continue)."""

import argparse
import os
import sys

from kb_core import logs
from kb_core.config import database_url
from kb_core.db import MigrationsPending
from kb_core.engine import require_migrated, open_or_exit
from kb_core.knowledge_base import TURN_GAP_S


def main(argv: "list[str] | None" = None) -> int:
    logs.configure_entry_point()
    p = argparse.ArgumentParser(
        prog="kb-turns-rebuild",
        description="Re-derive mcp_trace.turn_id for every row at TURN_GAP_S (one-shot).")
    p.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    args = p.parse_args(argv)
    if not args.database_url:
        # No URL on the command line and no KB_DATABASE_URL: the kb.toml this process
        # reads, when KB_CONFIG names one, says which variable holds it.
        args.database_url, variable = database_url()
        if not args.database_url:
            p.error(f"provide --database-url or set {variable}")

    engine = open_or_exit("kb-turns-rebuild", dsn=args.database_url)      # no migrate: history only, in place
    try:
        # Still no migrate. Under `[database] migrate = "manual"` a schema that lacks a
        # migration is refused before anything is rebuilt; otherwise this does nothing.
        try:
            require_migrated(engine)
        except MigrationsPending as exc:
            print(f"kb-turns-rebuild: {exc}", file=sys.stderr, flush=True)
            return 1
        moved = engine.kb.rebuild_turns()
        print(f"[turns-rebuild] gap {TURN_GAP_S}s: {moved} row(s) moved.", flush=True)
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
