"""The `kb` command: one entry point for a host that installed `ego-os`.

    kb --version
    kb config check [PATH] [--config PATH]
    kb config show  [PATH] [--config PATH] [--json] [--prompts] [--prompt NAME]
    kb sync SOURCE [--config PATH] [--no-prune] [--dry-run]
    kb mcp [--config PATH]
    kb mcp --attach [--url URL] [--wait SECONDS] [--config PATH]
    kb serve [--config PATH] [--only A,B] [--except A,B]

`config`, `sync` and `mcp` each hand over to a command that already exists and add no
behaviour of their own: `config` is `python -m kb_core.config`, `sync` is `kb-mcp-sync`
and `mcp` is `kb-mcp` over stdio. What this module decides is which config file and which
database they run with, and it reports its own refusals as usage errors under the name
the operator typed (`kb sync: error: ...`).
A refusal the older sync command makes is printed the same way, under this command's
usage line: that command's own lists options `kb sync` does not take.

One answer of `kb sync` is this module's own. A database the engine will not install
itself in (`kb_core.db.SchemaRefusal`: a role that reaches the host's tables, a missing
extension it may not create) is not a mistake on the command line, so it is not a usage
error, and it is not a fault in the program, so it is not a traceback. It is printed as
`kb serve` prints it, the problem and then the fix under the command's name, and the
exit status is 1. The older command, run under its own name, still stops with the
refusal as its error.

`mcp --attach` is a different program under the same name: it starts no server and
opens no database, and only relays the client on its standard streams to a listener that
is already running. All of it is in `ego_os.attach`. What is decided here is that its two
options mean nothing without it, and that an address which cannot be worked out is a
usage error. Nothing written below about the environment or the database URL applies to
it: it adopts no config, writes no variable and needs no URL.

`serve` is this package's own: it checks the config, migrates and supervises the engine's
services. All of it is in `ego_os.serve`; what is decided here is only that a service
name it does not know is a usage error, reported before anything is read.

**Which config.** The path given on the command line, else the file `KB_CONFIG` names,
else `kb.toml` in the working directory when there is one, else none (the environment and
`sources.toml`, as an install without a `kb.toml` is configured). The working-directory
step is this command's alone and is decided by `kb_core.config.command_config_path`; the
older commands still read a file only when it is named.

**`--config` belongs to each subcommand** (`kb sync tickets --config kb.toml`). One parent
parser carries the option and every subcommand lists it, so it is spelt and described the
same everywhere.

**What this process writes into its own environment, and why.** `kb sync` and `kb mcp`
are one-shot processes that end by calling an entry point which reads the process
environment and takes no config argument. So the choice made here is handed over the way
those entry points already take it:

- `KB_CONFIG` is set to the resolved path of the config file in use (both commands), so
  the entry point reads the file this command chose, the working directory's included.
- `KB_MCP_TRANSPORT` is set to `stdio` (`kb mcp`). A client that spawned this process is
  waiting on its standard streams; a `[mcp] transport = "http"` written for a listener, or
  a variable left in the shell, must not turn it into a second listener instead. A
  variable that is present outranks the file, which is what makes this hold.
- `KB_DATABASE_URL` is set to the URL `[database] url` points at (`kb mcp`), when that
  variable is not in the environment already. The MCP server never reads `[database] url`:
  it takes the owner's database from `KB_DATABASE_URL` and, without it, from an address
  it builds on the local machine. A config that names a variable of the host's own would
  otherwise be synced into one database by `kb sync` and served from another by `kb mcp`.
  `kb sync` needs no such write, because its entry point takes the URL as an argument.

Nothing else is written, and `kb config` writes nothing: it passes the path as an
argument. `kb serve` writes nothing either: it builds each child's environment as a new
mapping and leaves its own alone.

**The database URL is required.** `kb sync` and `kb mcp` both refuse, as a usage error
naming the variable the config reads the URL from, when that variable is not set. Neither
falls back to an address built from other variables; `kb-mcp` run under its own name
still does.

**Imports.** Only the standard library is imported at the top. Each subcommand imports
the code it runs when it runs, so a subcommand never pays for another's imports.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from kb_core.config import LoadedConfig

# The distribution `--version` reports, and the variable the engine's own database URL
# is read from when a config names no other.
_DISTRIBUTION = "ego-os"
_DSN_ENV = "KB_DATABASE_URL"

_CONFIG_HELP = ("the kb.toml to read; without it, the file KB_CONFIG names, else kb.toml "
                "in the working directory, else no file (the environment and sources.toml)")


class _Version(argparse.Action):
    """`--version`. The version is read from the installed distribution when the option is
    given, not when the parser is built: looking it up loads the packaging metadata, and
    no other invocation has a use for it."""

    def __init__(self, option_strings: Sequence[str], dest: str, **kwargs: object) -> None:
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS,
                         help="print the installed version and exit")

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: object, option_string: str | None = None) -> NoReturn:
        from importlib.metadata import version
        print(f"{_DISTRIBUTION} {version(_DISTRIBUTION)}")
        parser.exit()


def _parser() -> argparse.ArgumentParser:
    """The whole command line. Every subcommand's parser records itself and its handler
    in the parsed arguments (`parser`, `run`), so a handler raises a usage error through
    the parser of the subcommand that was typed."""
    # The one definition of --config, listed by every subcommand that reads a config.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", metavar="PATH", default=None, help=_CONFIG_HELP)

    parser = argparse.ArgumentParser(
        prog="kb", description="ego-OS: check a config, sync a source, serve the engine "
                               "to an agent.")
    parser.add_argument("--version", action=_Version)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    config = commands.add_parser(
        "config", help="check or print the config a command would run with",
        description="Check or print the engine config this environment resolves to.")
    actions = config.add_subparsers(dest="action", required=True, metavar="{check,show}")
    check = actions.add_parser(
        "check", parents=[common],
        help="validate the config and its enabled sources; exit 1 on the first error",
        description="Validate the config and every enabled source, constructing nothing "
                    "and connecting to nothing.")
    check.add_argument("path", nargs="?", metavar="PATH",
                       help="the same as --config; give one of the two")
    check.set_defaults(run=_config, parser=check)
    show = actions.add_parser(
        "show", parents=[common], help="print every resolved value and where it came from",
        description="Print every resolved value and where it came from. A secret is shown "
                    "as its reference, never as its value.")
    show.add_argument("path", nargs="?", metavar="PATH",
                      help="the same as --config; give one of the two")
    show.add_argument("--json", action="store_true", dest="as_json",
                      help="print one JSON object instead of one line per value")
    show.add_argument("--prompts", action="store_true",
                      help="also print the size of each system prompt as it is sent and the "
                           "prompt overlay files in use")
    show.add_argument("--prompt", metavar="NAME", default=None,
                      help="print only the system prompt NAME, exactly as it is sent; not "
                           "with --json or --prompts")
    show.set_defaults(run=_config, parser=show)

    sync = commands.add_parser(
        "sync", parents=[common], help="run one pull of a configured source",
        description="Run one pull of a source the config declares and print what it did.")
    sync.add_argument("source", metavar="SOURCE", help="the name the source is configured under")
    sync.add_argument("--no-prune", action="store_true",
                      help="keep what the source no longer yields, whatever its setting")
    sync.add_argument("--dry-run", action="store_true", help="report what would change; write nothing")
    sync.set_defaults(run=_sync, parser=sync)

    mcp = commands.add_parser(
        "mcp", parents=[common],
        help="run the MCP server over stdio, or attach a stdio client to a running listener",
        description="Run the MCP server over stdio, for a client that starts it as a "
                    "subprocess. Always stdio, whatever [mcp] transport says. With "
                    "--attach, start no server and open no database: relay the client "
                    "to the MCP listener that `kb serve` runs.")
    mcp.add_argument("--attach", action="store_true",
                     help="relay stdin and stdout to a running MCP listener instead of "
                          "starting a server")
    mcp.add_argument("--url", metavar="URL", default=None,
                     help="with --attach: the listener's address; without it, "
                          "http://<host>:<port>/mcp from the config's [mcp] table")
    mcp.add_argument("--wait", metavar="SECONDS", type=_seconds, default=None,
                     help="with --attach: keep trying for this long when no listener "
                          "answers yet (default 0)")
    mcp.set_defaults(run=_mcp, parser=mcp)

    serve = commands.add_parser(
        "serve", parents=[common],
        help="run the engine's services and a local MCP listener in the foreground",
        description="Check the config, migrate the database, then run the engine's "
                    "services in the foreground until stopped: ingest, reanalyze, resolve, "
                    "consolidate, and mcp, an MCP listener on this machine. A start that "
                    "could only fail is refused first (exit 1).")
    serve.add_argument("--only", metavar="A,B", default=None,
                       help="run only these services (comma-separated)")
    serve.add_argument("--except", dest="excluded", metavar="A,B", default=None,
                       help="run every service but these (comma-separated)")
    serve.set_defaults(run=_serve, parser=serve)
    return parser


def _seconds(text: str) -> float:
    """The value of `--wait`: a number of seconds, zero or more."""
    try:
        seconds = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number of seconds") from None
    # Written so that a value that is not a number at all (nan) is refused as well.
    if not 0 <= seconds < float("inf"):
        raise argparse.ArgumentTypeError("must be a number of seconds, zero or more")
    return seconds


def main(argv: Sequence[str] | None = None) -> int:
    """Run one `kb` subcommand and return its exit status.

    A usage error leaves through `SystemExit(2)`, as argparse reports one, and so do
    `--help` and `--version` with status 0."""
    args = _parser().parse_args(argv)
    return args.run(args)


# ---- the config a command runs with -----------------------------------------------------

def _adopt_config(explicit: str | None, parser: argparse.ArgumentParser) -> LoadedConfig:
    """Resolve the config this command runs with and make it this process's config.

    The entry points `kb sync` and `kb mcp` hand over to read `KB_CONFIG` from the process
    environment, so the file chosen here is written there, as its resolved path. It is
    loaded here first: a file that cannot be read or does not validate is a usage error
    under this command's name, reported before anything else starts."""
    from kb_core.config import ConfigError, command_config_path, load_config

    try:
        loaded = load_config(command_config_path(explicit))
    except ConfigError as exc:
        parser.error(str(exc))
    if loaded.path is not None:
        os.environ["KB_CONFIG"] = str(loaded.path)
    return loaded


def _database_url(loaded: LoadedConfig, parser: argparse.ArgumentParser) -> str:
    """The database URL the config points at, or a usage error when there is none.

    `[database] url` names a variable: the engine's own, or one of the host's. The
    commands this one hands over to know only the engine's, so the URL is resolved here
    and the refusal names the variable the config reads, which is the one the operator
    has to set. `KB_DATABASE_URL` present in the environment is what the loader resolved
    the config to, so it is what this returns, whatever the file names."""
    url = loaded.config.database.url
    dsn = url.resolve(os.environ)
    if not (dsn or "").strip():
        parser.error(f"the environment variable {url.env_name or _DSN_ENV} is not set; "
                     "the config reads the database URL from it")
    return dsn


# ---- kb config --------------------------------------------------------------------------

def _config(args: argparse.Namespace) -> int:
    """`kb config check|show`: the engine's own command, pointed at the file this command
    resolves. Its output and its exit status are that command's, unchanged."""
    if args.path is not None and args.config is not None:
        args.parser.error("the config file was given twice, as PATH and with --config; "
                          "give it once")

    from kb_core.config import command_config_path
    from kb_core.config.cli import main as config_main

    path = command_config_path(args.path if args.path is not None else args.config)
    argv = [args.action]
    if path is not None:
        argv.append(str(path))
    if getattr(args, "as_json", False):
        argv.append("--json")
    # Forwarded as typed. Whether they may be combined is the engine's command to say, so
    # its refusal and its usage text are the only ones.
    if getattr(args, "prompts", False):
        argv.append("--prompts")
    if getattr(args, "prompt", None) is not None:
        argv += ["--prompt", args.prompt]
    return config_main(argv, prog="kb config")


# ---- kb sync ----------------------------------------------------------------------------

def _sync(args: argparse.Namespace) -> int:
    """`kb sync SOURCE`: one pull, run by the engine's own sync command.

    That command takes its database URL from `KB_DATABASE_URL` or from an argument, and
    knows nothing of a config that names another variable. So the URL is resolved here,
    from `[database] url`, and passed as the argument when the engine's variable is not
    set.

    Its refusals (a source that is not configured, a push source, a connector that cannot
    be built) are usage errors of this command, so it is given this command's usage line
    to print above them. Its own names `--source`, `--vault` and `--database-url`, none
    of which `kb sync` takes.

    A database the engine refuses to start in is answered here: one message on stderr,
    as `kb serve` gives it, and exit status 1. The refusal is raised before anything is
    created, and its text never holds the database URL."""
    loaded = _adopt_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)

    from kb_core.cli import main as sync_main
    from kb_core.db import SchemaRefusal

    argv = ["--source", args.source]
    if args.no_prune:
        argv.append("--no-prune")
    if args.dry_run:
        argv.append("--dry-run")
    if _DSN_ENV not in os.environ:
        # One argument, so a URL can never be read as an option of its own.
        argv.append(f"--database-url={dsn}")
    # The line as this command's parser prints it, less the "usage: " argparse puts back.
    # argparse fills a usage string in with `%`, so a literal one is doubled.
    usage = args.parser.format_usage().removeprefix("usage: ").strip().replace("%", "%%")
    try:
        return sync_main(argv, prog="kb sync", usage=usage)
    except SchemaRefusal as exc:
        # The problem, then on the following lines what to change or the SQL to run.
        print(f"kb sync: {exc}", file=sys.stderr, flush=True)
        return 1


# ---- kb mcp -----------------------------------------------------------------------------

def _mcp(args: argparse.Namespace) -> int:
    """`kb mcp`: the MCP server over stdio, with the config this command resolves.

    The transport is forced, not defaulted. This process was started by a client that
    speaks MCP on its standard streams, so a `[mcp] transport` written for a listener, or
    a transport variable left in the shell, must not apply to it.

    The database is the one the config points at. The server takes the owner's database
    from the tenant registry, which reads `KB_DATABASE_URL` and without it builds an
    address on the local machine from other variables; it passes that in code, where it
    outranks `[database] url`. So a config that names a variable of the host's own would
    be served from whatever answers at the built address, and migrated there. The URL is
    resolved here and handed over in the variable the registry reads. With no URL to be
    had the command refuses before the server starts; it never falls back to the built
    address.

    With `--attach` none of this happens: see `_attach`."""
    if args.attach:
        return _attach(args)
    for option, value in (("--url", args.url), ("--wait", args.wait)):
        if value is not None:
            args.parser.error(f"{option} belongs to --attach; without --attach this "
                              "command starts the stdio server, which connects to no "
                              "listener")

    loaded = _adopt_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)
    if _DSN_ENV not in os.environ:
        os.environ[_DSN_ENV] = dsn
    os.environ["KB_MCP_TRANSPORT"] = "stdio"

    import kb_mcp.server

    kb_mcp.server.main()
    return 0


def _attach(args: argparse.Namespace) -> int:
    """`kb mcp --attach`: relay the client on the standard streams to a running listener.

    Only the address is worked out here. `--url` is used as written, and then no config
    is read at all; otherwise the address is the `[mcp]` host and port of the config this
    command resolves. An address that cannot be had (a URL that is not one, a config that
    cannot be read) is a usage error. The config is read and nothing more: it is not
    adopted into the environment, and the database URL it names is never looked at."""
    from ego_os import attach

    try:
        url = attach.resolve_url(args.url, args.config)
    except ValueError as exc:
        # A config error is a ValueError too, and reads the same way here.
        args.parser.error(str(exc))
    return attach.run(url, wait=args.wait or 0.0)


# ---- kb serve ---------------------------------------------------------------------------

def _serve(args: argparse.Namespace) -> int:
    """`kb serve`: the engine's services and the local MCP listener, supervised.

    The selection is validated here, before the command reads anything, so that a
    mistyped service name is a usage error with this command's usage line above it.
    Everything else, the refusals of a start that would fail included, is the command's
    own and is reported by it (exit 1, one line each)."""
    from ego_os import serve

    try:
        serve.select_services(args.only, args.excluded)
    except ValueError as exc:
        args.parser.error(str(exc))
    return serve.main(args.config, only=args.only, excluded=args.excluded)
