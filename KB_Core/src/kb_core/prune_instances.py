"""`kb-prune-instances` — list and remove junk-named entity instances.

A preview-then-apply cleanup for instances whose NAME is noise by the deterministic gate
(`instance_name_issue`): filenames (README.md), paths (a/b.py), task-slugs, pronouns,
placeholders. These were promoted before the staging gate existed; the gate now stops new
ones, so a delete here sticks.

Default is a dry preview (prints each offender + reason + support). Pass `--apply` to delete.
Only the named offenders are removed — real entities and classes are never touched. Operates
on an already-migrated database (data-only).
"""

import argparse
import os
import sys

from kb_core import logs
from kb_core.config import database_url
from kb_core.db import MigrationsPending
from kb_core.engine import require_migrated, open_or_exit


def main(argv: "list[str] | None" = None) -> int:
    logs.configure_entry_point()
    p = argparse.ArgumentParser(
        prog="kb-prune-instances",
        description="List (default) or delete entity instances with junk names.")
    p.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    p.add_argument("--apply", action="store_true",
                   help="delete the listed instances (default: preview only)")
    p.add_argument("-y", "--yes", action="store_true",
                   help="skip the confirmation prompt when applying (for scripted use)")
    args = p.parse_args(argv)

    if not args.database_url:
        # No URL on the command line and no KB_DATABASE_URL: the kb.toml this process
        # reads, when KB_CONFIG names one, says which variable holds it.
        args.database_url, variable = database_url()
        if not args.database_url:
            p.error(f"provide --database-url or set {variable}")

    engine = open_or_exit("kb-prune-instances", dsn=args.database_url)      # no migrate: data-only, see above
    try:
        # Still no migrate. Under `[database] migrate = "manual"` a schema that lacks a
        # migration is refused before anything is read; otherwise this does nothing.
        try:
            require_migrated(engine)
        except MigrationsPending as exc:
            print(f"kb-prune-instances: {exc}", file=sys.stderr, flush=True)
            return 1
        kb = engine.kb
        noisy = kb.noisy_instances()
        if not noisy:
            print("No junk-named instances found.")
            return 0

        print(f"{len(noisy)} junk-named instance(s):")
        for d in noisy:
            print(f"  {d['name']!r}  (support={d['support']}) — {d['reason']}")

        if not args.apply:
            print("\nPreview only — re-run with --apply to delete.")
            return 0

        if not args.yes:
            reply = input(f"\nDelete these {len(noisy)} instance(s)? Type 'yes' to confirm: ").strip()
            if reply != "yes":
                print("Aborted.", file=sys.stderr)
                return 1

        removed = kb.prune_noisy_instances([d["id"] for d in noisy])
        print(f"\nDeleted {removed} instance(s).")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
