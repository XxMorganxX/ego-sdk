"""`kb-mcp-sync`: one pull of a configured source, by default the notes folder.

The source is whichever the process's config names: a `[[source]]` of the `kb.toml` that
`KB_CONFIG` points at, or, for an install without one, a source `sources.toml` and the
environment describe. It is built by the same loader as the ingest daemon builds it and
run by the engine, so the command and the daemon agree on where a source's notes are
placed, whether they are stamped, and whether they are queued for enrichment.

Every refusal is a usage error (exit status 2), made before anything is written. The
config is resolved before the database is opened, and the sources are built before any
migration runs, so a mistake in either leaves the database as it was. A source name that
is not configured is refused with the names of the sources that are.

One refusal is not a usage error: a preference the config sets and the engine would
refuse (it has nowhere to render in the prompts this install sends, or the policy file
it is checked against cannot be read). It is found before
the database is opened, printed as one line under the command's name, and the exit
status is 1, as `kb serve` and `kb config check` answer it. A config that sets no
preference is not checked, and nothing more is read for it.

Nor is `[telemetry] enabled = true` where the `telemetry` extra is not installed: one
line under the command's name, before the database is opened, and exit status 1, as
every command that needs a missing extra stops.

The migrations are applied before the pull, unless the config says `[database] migrate =
"manual"`. Then nothing is applied, and a schema that lacks a migration is one line under
the command's name, naming what is missing and `kb migrate`, with exit status 1.
"""

import argparse
import os
import sys
from collections import ChainMap

from kb_core import logs, telemetry
from kb_core.config import ConfigError, load_config
from kb_core.config.cli import check_preferences_loaded
from kb_core.db import MigrationsPending
from kb_core.engine import Engine, migrate_at_start
from kb_core.policy import PolicyError

# The source synced when none is named, and the variable `--vault` stands in for: the
# notes folder of an install that has no `kb.toml`.
_DEFAULT_SOURCE = "obsidian"
_VAULT_ENV = "KB_OBSIDIAN_VAULT"


def _not_configured(name: str, configured: list[str]) -> str:
    """The refusal of a source name the config does not declare, with the names it does.

    A name that is not configured is most often a slip for one that is, so the operator
    is shown what could have been typed without opening the config. `configured` is every
    enabled source in the order it is declared. A push source is among them: it is
    configured, and asking for it is answered with what it is. With no source at all the
    message is the bare refusal."""
    refusal = f"source not configured: {name!r}"
    return f"{refusal} (configured sources: {', '.join(configured)})" if configured else refusal


def main(argv: list[str] | None = None, *, prog: str = "kb-mcp-sync",
         usage: str | None = None) -> int:
    """`prog` is the name usage errors are reported under, and `usage` the usage line
    printed above them; left out, the line is built from the options below.

    The `kb` command runs this one as `kb sync` and passes both. Its own command line is
    another one (the source is an argument, and there is no `--vault` or
    `--database-url`), so a refusal made here names what its operator typed and shows the
    options that command takes, not these. As anywhere in argparse, a `%` in `usage` is
    written `%%`."""
    logs.configure_entry_point()
    parser = argparse.ArgumentParser(prog=prog, usage=usage)
    parser.add_argument("--source", default=_DEFAULT_SOURCE)
    parser.add_argument("--vault", default=None)
    parser.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    # --vault is the vault variable given on the command line. It goes to the loader as
    # that variable, layered over the environment, which is never written.
    env = os.environ if args.vault is None else ChainMap({_VAULT_ENV: args.vault}, os.environ)
    try:
        loaded = load_config(env=env)
    except ConfigError as exc:
        parser.error(str(exc))

    if args.vault is not None and loaded.source_origin != "legacy":
        # Ignoring it would sync whatever vault the config names, with pruning on, while
        # the operator believes the one on the command line was synced.
        parser.error("--vault names the vault of an install whose sources come from "
                     "sources.toml and the KB_OBSIDIAN_* variables; this config declares its "
                     "own sources, so set the vault in that source's options")
    # The names come from the config as read, so this refusal needs neither the database
    # nor a connector: it is made before either is touched.
    names = [spec.name for spec in loaded.config.sources if spec.enabled]
    if args.source not in names:
        if (args.source == _DEFAULT_SOURCE and loaded.source_origin == "legacy"
                and not env.get(_VAULT_ENV)):
            parser.error("provide --vault or set KB_OBSIDIAN_VAULT")
        parser.error(_not_configured(args.source, names))
    if not args.database_url:
        # No URL on the command line and no KB_DATABASE_URL: the config says which
        # variable holds it. That is the engine's own unless a kb.toml names another.
        url = loaded.config.database.url
        args.database_url = url.resolve(env)
        if not args.database_url:
            parser.error(f"provide --database-url or set {url.env_name or 'KB_DATABASE_URL'}")
    # The preference check the engine makes when it first builds its `KnowledgeBase`,
    # made here before anything is opened or migrated, as `kb serve` and
    # `kb config check` make it. A config that sets no preference returns at once,
    # having read and imported nothing.
    try:
        check_preferences_loaded(loaded, env)
    except PolicyError as exc:
        # Not a usage error: the command line is fine, the config is not. One line, as
        # the commands that make the same check print it.
        print(f"{prog}: {exc}", file=sys.stderr, flush=True)
        return 1

    try:
        engine = Engine.open(loaded, dsn=args.database_url, env=env)
    except ConfigError as exc:
        if exc.field == telemetry.CONFIG_FIELD:
            # A missing extra, not a usage error: one line and status 1, as every command
            # that needs an extra stops (kb_core.extras).
            print(f"{prog}: {exc}", file=sys.stderr, flush=True)
            return 1
        parser.error(str(exc))
    try:
        # The sources are built before anything is migrated: a connector that cannot be
        # built, or a name that has nothing to pull, stops the command with the database
        # untouched.
        try:
            configured = next((cfg for cfg in engine.sources() if cfg.source == args.source),
                              None)
        except ConfigError as exc:
            parser.error(str(exc))
        if configured is None:
            parser.error(_not_configured(args.source, names))
        if configured.mode != "pull":
            parser.error(f"source {args.source!r} is a push source; it has nothing to pull")
        # Applied here unless the config says `[database] migrate = "manual"`: then a
        # schema that lacks a migration is one line and nothing is synced.
        try:
            migrate_at_start(engine)
        except MigrationsPending as exc:
            print(f"{prog}: {exc}", file=sys.stderr, flush=True)
            return 1
        # Without --no-prune the source's configured setting applies, not a blanket "on".
        result = engine.sync(args.source, prune=False if args.no_prune else None,
                             dry_run=args.dry_run)
    finally:
        engine.close()

    suffix = " (dry-run)" if args.dry_run else ""
    print(f"[{result.source}] upserted={result.upserted} "
          f"deleted={result.deleted} errors={len(result.errors)}{suffix}")
    for err in result.errors:
        print(f"  ERROR: {err}", file=sys.stderr)
    return 1 if result.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
