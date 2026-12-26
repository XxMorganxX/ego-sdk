"""The `kb` command: one entry point for a host that installed `ego-os`.

    kb --version
    kb init [--config PATH] [--force | --update] [--database-url-env NAME] [--llm {openai-compatible,anthropic,claude-code,none}] [--embed {openai-compatible,ollama,none}]
    kb init [--url URL] [--key-env NAME] [--llm-model MODEL] [--embed-model MODEL] [--embed-dimensions N]
    kb init [--notes PATH] [--port N]
    kb config check [PATH] [--config PATH]
    kb config show  [PATH] [--config PATH] [--json] [--prompts] [--prompt NAME]
    kb sync SOURCE [--config PATH] [--no-prune] [--dry-run]
    kb migrate [--config PATH] [--list]
    kb usage [--config PATH] [--days N] [--json]
    kb export FILE [--config PATH] [--force]
    kb import FILE [--config PATH]
    kb mcp [--config PATH]
    kb mcp --attach [--url URL] [--wait SECONDS] [--config PATH]
    kb serve [--config PATH] [--only A,B] [--except A,B]
    kb doctor [--config PATH]

`init` writes the config a new install starts from: a `kb.toml` and, when the install is
to use a model, the `inference.toml` beside it. All of it is in `ego_os.init`. Its three
lines above are one command; the second holds the options that describe an
OpenAI-compatible endpoint, and the third adds a source over a folder of Markdown notes
and an `[mcp]` table, and prints the command that connects Claude Code to the listener.
It reads no config, so its `--config` is its own and names the file to write. `--llm` and
`--embed` say what runs the LLM passes and what embeds, and each is `none` when nothing is
chosen. `--force` replaces the files that are there; `--update` changes only the keys the
other options say, and keeps the tables and comments a person added. `--embed ollama` is
an Ollama on this machine and needs no other option; one that is not running, or does not
have the model, is a note and not a refusal. At a terminal the command asks for what no
option gave, but never for a folder of notes, and with `--notes` or `--embed ollama` not for
the name of the database variable either. It names secrets and never holds one: the
database URL and a key are written as the name of the variable that holds each. `--llm
claude-code` runs the passes on the `claude` command the developer installed and signed
in, for their own KB; a product or service that serves other people uses an API key. The
command is asked whether it is signed in, and when it is not, or is not found, the files
are written with the passes off, the two ways to sign in are printed, and the exit status
is still 0. No token is asked for, written or printed. Exit status 0 when the files were
written, 1 with one `kb init: ...` line when it refuses (a file that exists and neither
`--force` nor `--update`, a `kb.toml` `--update` cannot edit, a `--notes` that is not a
directory or cannot be listed, an embedding model whose vectors are not 1024 wide, an endpoint that rejects
the embed), 2 for a usage error. Nothing written below about which config a command reads
applies to it.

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
exit status is 1. So is a config that switches telemetry on where the OpenTelemetry API
cannot be imported: one line naming `ego-os[telemetry]`, status 1, no usage text. The
older command, run under its own name, still stops with the refusal as its error.

`mcp --attach` is a different program under the same name: it starts no server and
opens no database, and only relays the client on its standard streams to a listener that
is already running. All of it is in `ego_os.attach`. What is decided here is that its two
options mean nothing without it, and that an address which cannot be worked out is a
usage error. Nothing written below about the environment or the database URL applies to
it: it adopts no config, writes no variable and needs no URL.

`serve` is this package's own: it checks the config, migrates and supervises the engine's
services. All of it is in `ego_os.serve`; what is decided here is only that a service
name it does not know is a usage error, reported before anything is read.

`migrate` applies the migrations the database lacks and prints each version it applied,
one per line, or `nothing to apply`. It applies them whatever `[database] migrate` says:
with `manual` no other command does, each refuses to start on a schema that lacks one, and
this is the operator's step. `--list` prints what the database lacks, one version per
line, or `none pending`, and applies nothing; its exit status is 0 either way. Exit
status 1, with one message under `kb migrate:`, is a database that cannot be reached, one
the engine must not install itself in, a migration that failed, or a config that
switches telemetry on where the OpenTelemetry API cannot be imported; the message never
holds the database URL. It opens the database as `kb serve` does before its children
start (`ego_os.serve.migrate_database`), so the refusals are the same words.

`usage` prints the token counts the engine recorded for its model and embedding calls
(`kb_core.llm_usage`): one line per UTC day, provider, task and model of the last
`--days` days (7 unless given), with the calls, the calls whose tokens the provider did
not report, and the four kinds of token; then, per provider, today's total against its
daily ceiling (`daily_tokens` in inference.toml) or `no ceiling`; then every provider
pause in force, with its reason. `--json` prints the same as one JSON object. It reads
and never writes: it applies no migration, and under `[database] migrate = "manual"` it
refuses a schema that lacks one as every other command does. Exit status 1, with one
message under `kb usage:`, is a database that cannot be reached or that has no
`llm_usage` table yet (the message names migration `0065_llm_usage` and `kb migrate`),
a routing file that cannot be read, and a config that switches telemetry on where the
OpenTelemetry API cannot be imported; the message never holds the database URL.

`doctor` is this package's own as well (`ego_os.doctor`): seven checks in a fixed order,
one line each, `passed`, `failed` with the fix, or `skipped` with the reason. It reads and
never writes: nothing is created, migrated or started. A config that cannot be read and a
database URL variable that is not set are failed checks here, not usage errors. Exit
status 1 when a check failed.

`export` writes every memory, entity and link of the database to FILE in the portable
format (`kb_core.portable`, `ego-os.portable` version 1): one JSON object per line, the
notes in clear text, no secret, written owner-only (0600) through a temporary file in
FILE's directory and never to a standard stream. It reads and never writes the database
and applies no migration: a schema that lacks one is refused under either `[database]
migrate` setting. `import` loads such a file into a database that holds no memory yet,
in one transaction, after applying the pending migrations as `kb sync` does (under
`manual`, a schema that lacks one is refused). It checks every line of the file before
writing it and never puts a value of the file into SQL. Neither calls a model; vectors
and concepts are rebuilt afterwards. Each prints one line with the number of records of
each kind. Exit status 1, with one message under `kb export:` or `kb import:`, is a
database that cannot be reached or that the engine refuses, a schema that lacks a
migration as above, a FILE that exists already (export, without `--force`), a record the
format cannot hold (export, by its id), a file of another format version, a line that is
refused (import, by its number), a database that already holds memories (import), a file
that cannot be written or read, and a config that switches telemetry on where the
OpenTelemetry API cannot be imported; no message holds the database URL or a value from
the file. `-` and a directory for FILE are usage errors.

**Which config.** The path given on the command line, else the file `KB_CONFIG` names,
else `kb.toml` in the working directory when there is one, else none (the environment and
`sources.toml`, as an install without a `kb.toml` is configured). The working-directory
step is this command's alone and is decided by `kb_core.config.command_config_path`; the
older commands still read a file only when it is named.

**`--config` belongs to each subcommand** (`kb sync tickets --config kb.toml`). One parent
parser carries the option and every subcommand that reads a config lists it, so it is
spelt and described the same everywhere. `kb init` has its own, which names the file it
writes.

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
  variable is not in the environment already. The MCP server takes the owner's database
  from the tenant registry, which reads `KB_DATABASE_URL` first, so the URL this command
  resolved, and refused to start without, is the one served. (Started by itself with
  `KB_CONFIG`, the server resolves the same URL from the file.) `kb sync` needs no such
  write, because its entry point takes the URL as an argument.

Nothing else is written, and `kb config` writes nothing: it passes the path as an
argument. `kb serve` writes nothing either: it builds each child's environment as a new
mapping and leaves its own alone. Nor do `kb migrate`, `kb usage`, `kb export` and
`kb import`: each opens the engine itself, with the config it loaded, and hands over to
no entry point. `kb doctor` opens no engine and hands over to nobody.

**The database URL is required.** `kb sync`, `kb migrate`, `kb usage`, `kb export`,
`kb import` and `kb mcp` all refuse, as a usage error naming the variable the config reads the URL from, when that
variable is not set. None of them falls back to an address built from other variables; `kb-mcp` run under
its own name still does.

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

    # The choices are the module's own tuples, so the parser, its help and the questions
    # the command asks list the same names in the same order. Importing it costs nothing:
    # it loads the standard library only.
    from ego_os.init import (
        CLAUDE_CODE_BOUNDARY,
        EMBED_CHOICES,
        LLM_CHOICES,
        OLLAMA_MODEL,
        OLLAMA_URL,
    )

    init = commands.add_parser(
        "init", help="write the kb.toml, and the inference routing, of a new install",
        description="Write the config a new install starts from: a kb.toml and, when a "
                    "model is chosen, the inference.toml beside it. A key, a token and "
                    "the database URL are named by the variable that holds each and are "
                    "never asked for, written or printed. Questions are asked only at a "
                    "terminal, and only for what no option gave. Nothing is written "
                    "unless both files validate; the database is not connected to. Exit "
                    "1 for a file that already exists (without --force or --update), a "
                    "--notes that is not a directory, an embedding model whose vectors "
                    "are not 1024 wide, and an endpoint that rejects the embed.")
    # Its own --config: this command reads no config, it writes one.
    init.add_argument("--config", metavar="PATH", default=None,
                      help="the kb.toml to write (default: kb.toml in the working "
                           "directory); the routing file is written beside it, as "
                           "inference.toml")
    there = init.add_mutually_exclusive_group()
    there.add_argument("--force", action="store_true",
                       help="replace a kb.toml or an inference.toml that is already there")
    there.add_argument("--update", action="store_true",
                       help="change the kb.toml that is there to what the other options "
                            "say, key by key, and keep the rest of it; an option left out "
                            "keeps its value and nothing is asked")
    init.add_argument("--database-url-env", metavar="NAME", default=None,
                      help="the environment variable the database URL is read from "
                           "(default KB_DATABASE_URL); the URL itself is never written")
    init.add_argument("--llm", choices=LLM_CHOICES, default=None,
                      metavar="{" + ",".join(LLM_CHOICES) + "}",
                      help="what runs the LLM passes: an OpenAI-compatible endpoint, the "
                           "Anthropic API (key in ANTHROPIC_API_KEY), claude-code (the "
                           "claude command you installed and signed in; no token is "
                           "asked for or written), or none (the default: no LLM pass "
                           "runs). " + CLAUDE_CODE_BOUNDARY)
    init.add_argument("--embed", choices=EMBED_CHOICES, default=None,
                      metavar="{" + ",".join(EMBED_CHOICES) + "}",
                      help="what embeds, for search by meaning: an OpenAI-compatible "
                           "endpoint, ollama (Ollama on this machine, with "
                           f"{OLLAMA_MODEL}; no other option is needed), or none (the "
                           "default: search is by words)")
    init.add_argument("--url", metavar="URL", default=None,
                      help="the address of the OpenAI-compatible endpoint, such as "
                           "https://example.com/v1; one endpoint serves --llm and "
                           f"--embed. With --embed ollama: where Ollama is, when not at "
                           f"{OLLAMA_URL}")
    init.add_argument("--key-env", metavar="NAME", default=None,
                      help="the environment variable that holds that endpoint's key; "
                           "leave it out for an endpoint that needs none. --update keeps it "
                           "while --url stays on the same server")
    init.add_argument("--llm-model", metavar="MODEL", default=None,
                      help="with --llm openai-compatible: the model that runs the passes")
    init.add_argument("--embed-model", metavar="MODEL", default=None,
                      help="the embedding model: needed with --embed openai-compatible, "
                           f"and {OLLAMA_MODEL} with --embed ollama when it is not given")
    init.add_argument("--embed-dimensions", metavar="N", type=int, default=None,
                      help="the width of that model's vectors, when you know it; any "
                           "width but 1024, the width of every vector column, is refused")
    init.add_argument("--notes", metavar="PATH", default=None,
                      help="add a source over this folder of Markdown notes, which is only "
                           "ever read, and an [mcp] table, and print the command that "
                           "connects Claude Code to the listener")
    init.add_argument("--port", metavar="N", type=_port, default=None,
                      help="with --notes: the port of the MCP listener (default 3000)")
    init.set_defaults(run=_init, parser=init)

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
        "show", parents=[common], help="print the resolved values and where each came from",
        description="Print the resolved values and where each came from. A secret is shown "
                    "as its reference, never as its value. A preference is printed once "
                    "something sets it, enrichment.llm_passes when it is false and "
                    "database.migrate when it is manual.")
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

    migrate = commands.add_parser(
        "migrate", parents=[common],
        help="apply the migrations the database lacks, or list them",
        description="Apply the migrations the database lacks and print each one applied, "
                    "whatever [database] migrate says. With migrate = \"manual\" no other "
                    "command applies them: each refuses to start on a schema that lacks "
                    "one, and this command is the operator's step. Exit 1 for a database "
                    "that cannot be reached or must not be installed into, and for a "
                    "migration that fails.")
    migrate.add_argument("--list", action="store_true", dest="list_only",
                         help="print the migrations the database lacks and apply nothing")
    migrate.set_defaults(run=_migrate, parser=migrate)

    usage = commands.add_parser(
        "usage", parents=[common],
        help="print the token counts recorded for the engine's model calls",
        description="Print the tokens the engine's model and embedding calls used, as "
                    "each provider reported them: one line per UTC day, provider, task "
                    "and model, then today's total per provider against its daily "
                    "ceiling, then every provider pause in force. A call whose tokens "
                    "the provider did not report is counted as unknown and adds none. "
                    "Reads only. Exit 1 for a database that cannot be reached or that "
                    "lacks the llm_usage table (run kb migrate).")
    usage.add_argument("--days", metavar="N", type=_days, default=7,
                       help="how many UTC days to print, today included (default 7)")
    usage.add_argument("--json", action="store_true", dest="as_json",
                       help="print one JSON object instead of lines")
    usage.set_defaults(run=_usage, parser=usage)

    export = commands.add_parser(
        "export", parents=[common],
        help="write every memory, entity and link to a portable file",
        description="Write every memory, entity and link of the database to FILE, one "
                    "JSON object per line (format ego-os.portable, version 1), readable "
                    "by its owner only. The file holds the notes in clear text and no "
                    "secret. Vectors and other layers derived from the text are not "
                    "written: they are rebuilt after an import. Reads only, and applies "
                    "no migration. Exit 1 for a database that cannot be reached or lacks "
                    "a migration, a FILE that exists already (without --force), and a "
                    "record that cannot be written.")
    export.add_argument("file", metavar="FILE",
                        help="the file to write; never standard output")
    export.add_argument("--force", action="store_true",
                        help="replace FILE when it exists already")
    export.set_defaults(run=_export, parser=export)

    import_ = commands.add_parser(
        "import", parents=[common],
        help="load a file kb export wrote into an empty database",
        description="Load FILE, written by kb export, into the database the config names, "
                    "which must hold no memory yet. Every line is checked before it is "
                    "written, and the file is applied whole or not at all. Migrates the "
                    "database first, as kb sync does. Vectors and other derived layers "
                    "are not in the file: kb-embed-backfill and kb-consolidate rebuild "
                    "them. Exit 1 for a database that cannot be reached or holds memories "
                    "already, and for a file of another format version or with a line "
                    "that is refused.")
    import_.add_argument("file", metavar="FILE", help="the file kb export wrote")
    import_.set_defaults(run=_import, parser=import_)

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
                    "consolidate, and mcp, an MCP listener on this machine; and http, the "
                    "HTTP read and search API, where the config has [http] enabled = true. "
                    "A start that could only fail is refused first (exit 1).")
    serve.add_argument("--only", metavar="A,B", default=None,
                       help="run only these services (comma-separated)")
    serve.add_argument("--except", dest="excluded", metavar="A,B", default=None,
                       help="run every service but these (comma-separated)")
    serve.set_defaults(run=_serve, parser=serve)

    doctor = commands.add_parser(
        "doctor", parents=[common],
        help="check each part of an install, and say how to mend what does not work",
        description="Check, in this order: the config, the database, its extensions, its "
                    "migrations, the notes folder, the embedder and the MCP listener. One "
                    "line each: passed, failed with the fix, or skipped with the reason. "
                    "Reads only: nothing is created, migrated or started. Exit 1 when a "
                    "check failed.")
    doctor.set_defaults(run=_doctor, parser=doctor)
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


def _port(text: str) -> int:
    """The value of `--port`: a port a listener can be bound to."""
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be a port number, 1 to 65535")
    return port


def _days(text: str) -> int:
    """The value of `--days`: a whole number of days, one or more."""
    try:
        days = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number of days") from None
    if days < 1:
        raise argparse.ArgumentTypeError("must be a whole number of days, one or more")
    return days


def main(argv: Sequence[str] | None = None) -> int:
    """Run one `kb` subcommand and return its exit status.

    A usage error leaves through `SystemExit(2)`, as argparse reports one, and so do
    `--help` and `--version` with status 0."""
    # Imported here: importing this module loads no part of the engine, and this one
    # module of it holds the standard library only.
    from kb_core import logs
    logs.configure_entry_point()
    args = _parser().parse_args(argv)
    return args.run(args)


# ---- kb init ----------------------------------------------------------------------------

def _init(args: argparse.Namespace) -> int:
    """`kb init`: write a new install's config. Everything is the command's own
    (`ego_os.init.run`), its usage errors included; what is decided here is only that
    questions are asked when the standard input is a terminal, and never otherwise."""
    from pathlib import Path

    from ego_os import init

    return init.run(args, os.environ, Path.cwd(), init.terminal_ask())


# ---- the config a command runs with -----------------------------------------------------

def _adopt_config(explicit: str | None, parser: argparse.ArgumentParser) -> LoadedConfig:
    """Resolve the config this command runs with and make it this process's config.

    The entry points `kb sync` and `kb mcp` hand over to read `KB_CONFIG` from the process
    environment, so the file chosen here is written there, as its resolved path. It is
    loaded here first (`_load_config`): a file that cannot be read or does not validate
    is a usage error under this command's name, reported before anything else starts."""
    loaded = _load_config(explicit, parser)
    if loaded.path is not None:
        os.environ["KB_CONFIG"] = str(loaded.path)
    return loaded


def _load_config(explicit: str | None, parser: argparse.ArgumentParser) -> LoadedConfig:
    """Resolve and load the config this command runs with, writing nothing: the path
    given, else the file `KB_CONFIG` names, else `kb.toml` in the working directory, else
    none. A file that cannot be read or does not validate is a usage error under the
    command's name."""
    from kb_core.config import ConfigError, command_config_path, load_config

    try:
        return load_config(command_config_path(explicit))
    except ConfigError as exc:
        parser.error(str(exc))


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


# ---- kb migrate -------------------------------------------------------------------------

def _migrate(args: argparse.Namespace) -> int:
    """`kb migrate`: apply the migrations the database lacks, or with `--list` only name
    them.

    The config and the database URL are resolved as `kb sync` resolves them, and a file
    that cannot be read or a URL variable that is not set is a usage error. Nothing is
    written into the environment: no entry point is handed over to. The database
    is opened by the function `kb serve` opens it with before its children start, so a
    database that does not answer, one the engine refuses and a migration that fails are
    each the one line that command gives, under this command's name, and exit status 1.
    None of them holds the database URL.

    Nothing here reads `[database] migrate`: this is the command an operator runs under
    `manual`, and under `auto` it does what the next start would have done."""
    loaded = _load_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)

    from ego_os import serve
    from kb_core import telemetry
    from kb_core.config import ConfigError

    action, doing, nothing = (
        (serve.list_pending, "reading the pending migrations", "none pending")
        if args.list_only else (serve.apply_migrations, "the migration", "nothing to apply"))
    try:
        versions = serve.migrate_database(loaded, dsn, os.environ, action=action, doing=doing)
    except ConfigError as exc:
        # A config no engine can be opened with: the same answer `kb sync` gives it.
        if exc.field == telemetry.CONFIG_FIELD:   # a missing extra: one line, status 1
            print(f"kb migrate: {exc}", file=sys.stderr, flush=True)
            return 1
        args.parser.error(str(exc))
    except serve.ServeRefusal as exc:
        print(f"kb migrate: {exc}", file=sys.stderr, flush=True)
        return 1
    for version in versions:
        print(version)
    if not versions:
        print(nothing)
    return 0


# ---- kb usage ---------------------------------------------------------------------------

def _usage(args: argparse.Namespace) -> int:
    """`kb usage`: print the token counts the engine recorded, and where each provider
    stands against its daily ceiling.

    The config and the database URL are resolved as `kb migrate` resolves them, and the
    database is opened by the same function, so a database that does not answer and one
    the engine refuses are each the one line that command gives, under this command's
    name, with exit status 1 and never the database URL. Nothing is applied: under
    `[database] migrate = "manual"` a schema that lacks a migration is refused
    (`kb_core.engine.require_migrated`), and under `auto` a database that has no
    `llm_usage` table yet is answered with the migration that creates it.

    The ceilings are read from the routing file this install's config names
    (`kb_core.inference_routing.load_token_budgets`); a file that cannot be read is the
    one line its error gives, and exit status 1.

    The rows are read from the engine's pool with no `KnowledgeBase` built, so the
    command prints nothing of its own on stderr when all is well."""
    loaded = _load_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)

    from ego_os import serve
    from kb_core import llm_usage, telemetry
    from kb_core.config import ConfigError
    from kb_core.engine import Engine, require_migrated
    from kb_core.inference_routing import RoutingError, load_token_budgets

    found: list[dict] = []
    ceilings: dict[str, int] = {}

    def read(engine: Engine) -> list[str]:
        require_migrated(engine)
        ceilings.update(load_token_budgets(engine.env))
        found.append(llm_usage.summary(engine.pool, args.days))
        return []

    try:
        serve.migrate_database(loaded, dsn, os.environ, action=read,
                               doing="reading the token counts")
    except ConfigError as exc:
        if exc.field == telemetry.CONFIG_FIELD:   # a missing extra: one line, status 1
            print(f"kb usage: {exc}", file=sys.stderr, flush=True)
            return 1
        args.parser.error(str(exc))
    except (serve.ServeRefusal, RoutingError) as exc:
        print(f"kb usage: {exc}", file=sys.stderr, flush=True)
        return 1
    except llm_usage.UsageTableMissing as exc:
        print(f"kb usage: {exc}; run kb migrate", file=sys.stderr, flush=True)
        return 1

    report = found[0]
    paused = {pause["provider"]: pause for pause in report["pauses"]}
    today = {total["provider"]: total for total in report["today_by_provider"]}
    report["providers"] = [
        {"provider": name,
         "tokens_today": today.get(name, {}).get("tokens", 0),
         "calls_today": today.get(name, {}).get("calls", 0),
         "unknown_calls_today": today.get(name, {}).get("unknown_calls", 0),
         "daily_tokens": ceilings.get(name),
         "paused_until": paused.get(name, {}).get("until"),
         "pause_reason": paused.get(name, {}).get("reason")}
        for name in sorted({*today, *ceilings, *paused})]
    del report["today_by_provider"], report["pauses"]

    if args.as_json:
        import json

        print(json.dumps(report, indent=2))
        return 0
    for row in report["rows"]:
        print(f"{row['day']} {row['provider']} {row['task']} {row['model'] or '-'} "
              f"calls={row['calls']} unknown={row['unknown_calls']} "
              f"input={row['input_tokens']} output={row['output_tokens']} "
              f"cache_read={row['cache_read_tokens']} "
              f"cache_write={row['cache_write_tokens']}")
    if not report["rows"]:
        days = report["days"]
        print(f"no calls recorded in the last {days} day{'' if days == 1 else 's'}")
    for provider in report["providers"]:
        ceiling = provider["daily_tokens"]
        tokens = (f"{provider['tokens_today']} tokens, no ceiling" if ceiling is None
                  else f"{provider['tokens_today']} of {ceiling} tokens")
        print(f"today {report['today']} UTC: {provider['provider']} {tokens} "
              f"(calls={provider['calls_today']} unknown={provider['unknown_calls_today']})")
    for provider in report["providers"]:
        if provider["paused_until"] is not None:
            print(f"paused: {provider['provider']} until {provider['paused_until']} "
                  f"({provider['pause_reason']})")
    return 0


# ---- kb export and kb import ------------------------------------------------------------

def _portable_file(args: argparse.Namespace) -> str:
    """FILE of `kb export` and `kb import`, or a usage error: `-` (neither command uses a
    standard stream for the file) and a directory."""
    if args.file == "-":
        args.parser.error("FILE is -: name a file; the memories are never written to or "
                          "read from a standard stream")
    if os.path.isdir(args.file):
        args.parser.error("FILE is a directory: name a file")
    return str(args.file)


def _counts(counts: dict[str, int]) -> str:
    return " ".join(f"{kind}={number}" for kind, number in counts.items())


def _export(args: argparse.Namespace) -> int:
    """`kb export FILE`: every memory, entity and link, written to FILE in the portable
    format (`kb_core.portable`).

    The config, the URL and the database are resolved and opened as `kb usage` does,
    so a database that does not answer and one the engine refuses are each the one line
    that command gives, under this command's name, with exit status 1 and never the
    database URL. Nothing is applied: a schema that lacks a migration is refused under
    either `[database] migrate` setting, under `manual` with the line every command gives
    and under `auto` with one naming `kb migrate`, because the file is read by named
    columns.

    The file is written by the engine, owner-only, through a temporary file in its own
    directory, and only once it is complete. FILE that exists already is refused without
    `--force`, as is a record the format cannot hold, by its id; exit status 1. Success
    is one line on stdout with the number of records of each kind and FILE as typed.
    The rows are read from the engine's pool with no `KnowledgeBase` built."""
    target = _portable_file(args)
    loaded = _load_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)

    from ego_os import serve
    from kb_core import portable, telemetry
    from kb_core.config import ConfigError
    from kb_core.engine import Engine, pending_migration_names, require_migrated

    found: list[dict[str, int]] = []

    def write(engine: Engine) -> list[str]:
        require_migrated(engine)
        pending = pending_migration_names(engine)
        if pending:
            span = pending[0] if len(pending) == 1 else f"{pending[0]} to {pending[-1]}"
            raise serve.ServeRefusal(
                f"the database lacks {len(pending)} migration{'' if len(pending) == 1 else 's'}"
                f" ({span}); run kb migrate first")
        found.append(portable.export_to(engine.pool, target, force=args.force))
        return []

    try:
        serve.migrate_database(loaded, dsn, os.environ, action=write,
                               doing="reading the memories")
    except ConfigError as exc:
        if exc.field == telemetry.CONFIG_FIELD:   # a missing extra: one line, status 1
            print(f"kb export: {exc}", file=sys.stderr, flush=True)
            return 1
        args.parser.error(str(exc))
    except serve.ServeRefusal as exc:
        print(f"kb export: {exc}", file=sys.stderr, flush=True)
        return 1
    except portable.PortableError as exc:
        print(f"kb export: {target}: {exc}", file=sys.stderr, flush=True)
        return 1
    except OSError as exc:
        print(f"kb export: {target} cannot be written ({exc.strerror or type(exc).__name__})",
              file=sys.stderr, flush=True)
        return 1
    print(f"exported {_counts(found[0])} to {target}")
    return 0


def _import(args: argparse.Namespace) -> int:
    """`kb import FILE`: load a file `kb export` wrote into the empty database the config
    names (`kb_core.portable`).

    The file's first line is checked before the database is opened, so a file of another
    format version is refused with one line naming its version, and nothing is touched.
    Then the database is opened as `kb sync` opens it: the migrations are applied unless
    `[database] migrate = "manual"`, and then a schema that lacks one is refused with the
    line every command gives. A database that already holds a memory is refused with the
    number it holds. Every line is checked before it is written and the file is applied
    in one transaction: a line that is refused is named, by its number, and nothing is
    imported. Exit status 1 for each of those, never with a value from the file or the
    database URL. Success is one line on stdout with the number of records of each kind
    and FILE as typed. No `KnowledgeBase` is built and no model is called."""
    source = _portable_file(args)
    loaded = _load_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)

    from ego_os import serve
    from kb_core import portable, telemetry
    from kb_core.config import ConfigError
    from kb_core.engine import Engine, migrate_at_start

    found: list[dict[str, int]] = []

    def load(engine: Engine) -> list[str]:
        migrate_at_start(engine)
        found.append(portable.import_from(engine.pool, source))
        return []

    try:
        portable.read_header(source)
        serve.migrate_database(loaded, dsn, os.environ, action=load, doing="the import")
    except ConfigError as exc:
        if exc.field == telemetry.CONFIG_FIELD:   # a missing extra: one line, status 1
            print(f"kb import: {exc}", file=sys.stderr, flush=True)
            return 1
        args.parser.error(str(exc))
    except serve.ServeRefusal as exc:
        print(f"kb import: {exc}", file=sys.stderr, flush=True)
        return 1
    except portable.VersionRefused as exc:
        print(f"kb import: {source} is format version {exc.version}; this engine reads "
              f"version {portable.VERSION}", file=sys.stderr, flush=True)
        return 1
    except portable.NotEmpty as exc:
        print(f"kb import: {exc}", file=sys.stderr, flush=True)
        return 1
    except portable.PortableError as exc:
        print(f"kb import: {source}: {exc}; nothing was imported", file=sys.stderr,
              flush=True)
        return 1
    except OSError as exc:
        print(f"kb import: {source} cannot be read ({exc.strerror or type(exc).__name__})",
              file=sys.stderr, flush=True)
        return 1
    print(f"imported {_counts(found[0])} from {source}")
    return 0


# ---- kb mcp -----------------------------------------------------------------------------

def _mcp(args: argparse.Namespace) -> int:
    """`kb mcp`: the MCP server over stdio, with the config this command resolves.

    The transport is forced, not defaulted. This process was started by a client that
    speaks MCP on its standard streams, so a `[mcp] transport` written for a listener, or
    a transport variable left in the shell, must not apply to it.

    The database is the one the config points at. The server takes the owner's database
    from the tenant registry, which reads `KB_DATABASE_URL` first and passes what it
    finds in code. The URL is resolved here and handed over in that variable, so the one
    this command checked is the one served. With no URL to be had the command refuses
    with a usage error before the server starts; neither it nor the server falls back to
    an address built from other variables when the config names where the URL is.

    With `--attach` none of this happens: see `_attach`."""
    if args.attach:
        return _attach(args)
    for option, value in (("--url", args.url), ("--wait", args.wait)):
        if value is not None:
            args.parser.error(f"{option} belongs to --attach; without --attach this "
                              "command starts the stdio server, which connects to no "
                              "listener")
    if _lacks_server("kb mcp", "kb_mcp", "mcp"):
        return 1

    loaded = _adopt_config(args.config, args.parser)
    dsn = _database_url(loaded, args.parser)
    if _DSN_ENV not in os.environ:
        os.environ[_DSN_ENV] = dsn
    os.environ["KB_MCP_TRANSPORT"] = "stdio"

    import kb_mcp.server

    kb_mcp.server.main()
    return 0


def _lacks_server(command: str, *modules: str) -> bool:
    """Whether the MCP packages `command` needs are not installed; when they are not, the
    one line every missing extra gives is printed on stderr. Checked before the command
    reads anything, so an install without the server extra answers with what to install
    and never with a traceback from an import."""
    from kb_core import extras

    if not extras.missing("server", *modules):
        return False
    # The line opens with the command's name, so it is not put in front a second time.
    print(extras.message("server", command), file=sys.stderr, flush=True)
    return True


def _attach(args: argparse.Namespace) -> int:
    """`kb mcp --attach`: relay the client on the standard streams to a running listener.

    Only the address is worked out here. `--url` is used as written, and then no config
    is read at all; otherwise the address is the `[mcp]` host and port of the config this
    command resolves. An address that cannot be had (a URL that is not one, a config that
    cannot be read) is a usage error. The config is read and nothing more: it is not
    adopted into the environment, and the database URL it names is never looked at."""
    if _lacks_server("kb mcp --attach", "mcp"):
        return 1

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


# ---- kb doctor --------------------------------------------------------------------------

def _doctor(args: argparse.Namespace) -> int:
    """`kb doctor`: which part of this install works. Everything is the command's own
    (`ego_os.doctor.main`), a config that cannot be read included: that is its first
    check, not a usage error."""
    from ego_os import doctor

    return doctor.main(args.config)
