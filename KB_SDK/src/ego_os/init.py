"""`kb init`: write the config a new install starts from.

It writes a `kb.toml` and, when the install is to use a model, the `inference.toml` that
says which provider serves what, beside it. Two questions decide what is written:

  --llm    what runs the LLM passes (entities, summaries, concepts):
             openai-compatible   one endpoint that speaks the OpenAI protocol
             anthropic           the Anthropic API, with the key in ANTHROPIC_API_KEY
             claude-code         your own Claude Code login, through the `claude` command
             none                no LLM pass runs
  --embed  what embeds, for search by meaning:
             openai-compatible   the same kind of endpoint, with an embedding model
             ollama              Ollama on this machine, with no other option needed
             none                nothing is embedded; search is by words

`none` is what each takes when nothing is chosen. The choices are listed, and asked, in
that order (`LLM_CHOICES`, `EMBED_CHOICES`): an OpenAI-compatible endpoint first, because
one address and one key give both the LLM passes and search by meaning and it works on a
server; then the Anthropic API, which completes and does not embed; then your own Claude
Code login, which is for your own KB only and needs a desktop tool on the machine; and off
last, which is the default.

`--url` and `--key-env` describe the one OpenAI-compatible endpoint. A routing file names
one such endpoint, so when both questions are answered with it they share the address and
the key, and the command says so; it cannot write two. `--llm-model` is the model of the
LLM passes on that endpoint and `--embed-model` its embedding model. The Anthropic API
takes no option here: its key is always read from `ANTHROPIC_API_KEY`. Nor does
`claude-code`: it has no key to name.

**Ollama (`--embed ollama`).** A preset, not another provider: the files are those of an
OpenAI-compatible endpoint at `OLLAMA_URL` with `OLLAMA_MODEL` and no key, and none of the
three is asked for. `--url` (it ends in `/v1`) and `--embed-model` replace the first two;
`--key-env` is refused. A model of the qwen3-embedding family is written with the engine's
own query instruction, which is that family's; for any other model one line says that
search queries are embedded as typed. With `--llm openai-compatible` the one endpoint is
Ollama for both, so a `--url` other than `OLLAMA_URL` is refused: it would be a second one.
(In an install whose passes and embedder are on Ollama already, `--update --url` moves it.)
An Ollama that does not answer, or does not have the model (HTTP 404), stops nothing: the
files are written and a note gives the command that fixes it.

**Your Claude Code login (`--llm claude-code`).** The LLM passes are run by the `claude`
command you installed and signed in, on your own subscription. Wherever the choice is
shown (the list of choices, the help of `--llm`, the output when it is chosen) one
sentence says what it is for (`CLAUDE_CODE_BOUNDARY`): your own KB; a product or service
that serves other people uses an API key. The command is asked whether it is signed in
(`claude auth status`, through `kb_core.ingest.claude_cli_client.cli_login_status`):

- signed in: one line says which way (your Claude Code login, or a token from the
  environment) and, when the command reports it, the day the sign-in ends; the routing
  sends the completion tasks to `claude-cli` and `[enrichment] llm_passes = true`.
- not found, not readable or signed out: the two ways to sign in are printed (`claude
  auth login`; or `claude setup-token` on a machine with a browser, then
  `CLAUDE_CODE_OAUTH_TOKEN` in the environment of the user that runs `kb serve`), the
  same routing is written with `llm_passes = false`, so nothing is enabled that would
  fail, and the exit status is 0. The last two lines say how the passes are turned on
  once signed in: by setting `llm_passes = true` in the `kb.toml`, or by `kb init
  --update --llm claude-code`, which asks the command again and sets that key itself.

No token is asked for, here or anywhere, and nothing this command writes or prints holds
one: the token stays in the environment, where the `claude` command reads it.

**What is written.** `kb.toml`: the variable the database URL is read from (`[database]
url`), `schema = "kb"`, `mode = "managed"`, the two switches (`[embedding] enabled`,
`[enrichment] llm_passes`) and, when there is a routing file, `[files] inference`. No
source, no `[mcp]` table: those are the host's to add, unless `--notes` is given (below).
`inference.toml`: every task routed, written by
`kb_core.inference_routing.render_routing`, which is the one writer of that format. With
`--llm none --embed none` no routing file is written.

**A folder of notes (`--notes PATH`, `--port N`).** One source over a folder of Markdown
is appended, `notes`, read by `kb_connectors.obsidian:ObsidianAdapter` with `stamp =
false`, so nothing is ever written into the folder; and an `[mcp]` table for a listener on
127.0.0.1, on port 3000 or `--port`. PATH is written absolute, with `~` expanded and links
kept; a folder that cannot be listed is refused. The source's `enrich` is true when an
embedder or an LLM was chosen. When an LLM was, one line says how many notes the folder
holds, counted by the connector's own rule, and what each can cost (`CALLS_PER_NOTE`). The output then ends with the `claude mcp add`
command that connects Claude Code to the listener; it is printed, never run. The folder is
never asked for at a terminal. Without `--notes` nothing written or printed is different.

**Changing an install (`--update`).** `--force` replaces both files. `--update` changes a
`kb.toml` that is there, key by key, and keeps every other byte of it: the tables, the
comments and the settings a person added, and the file's mode. An option that is not given
keeps the value the files have, and nothing is asked. The edits are `ego_os.config_edit`'s,
each checked by parsing the file before and after; a layout they cannot change is refused
with the line to set by hand. `schema` and `mode` are never changed.

- `inference.toml` (wherever `[files] inference` says it is) is written only when what it
  routes changes, and only over a file that is, byte for byte, one `kb init` writes. Any
  other was edited by hand, and is refused. With both choices `none` it is left as it is,
  because nothing uses it.
- `--notes` points the source named `notes` at the folder and sets its `enrich`, or adds
  the source and an `[mcp]` table when the file has none; `--port` changes the port of a
  table that is there. No other source is changed: when a model is switched on, one line
  names the sources that have `enrich = false`, and when the LLM passes are, the line on
  what the notes can cost is printed for that source.
- With both switches off in the `kb.toml` nothing is in use, whatever a routing file that is
  still there says: a choice in it counts again only when `--llm` or `--embed` names it.
- The name of a key is kept only while the endpoint's scheme, host and port are the ones it
  was given for. A new address gets no key until `--key-env` names one, and a line says so.
- A changed embedder is written, with a warning: vectors of two embedders do not mix, so a
  database that holds vectors of the former one refuses the new one.

**No secret is asked for, written or printed.** A key, a token and the database URL are
only ever named, by the environment variable that holds each. Where a name belongs, only
a name is taken (letters, digits and underscores), and what was given instead is never
repeated: it may be the key itself, typed in the wrong place. The variables need not be
set when this runs; the command lists the ones that are not.

**Questions.** A question is asked only when the standard input is a terminal, and only
for an answer no option gave. The variable of the database URL is not asked for when
`--notes` or `--embed ollama` is given: it is `KB_DATABASE_URL` unless an option says
otherwise, so the one-command setup asks nothing. Without a terminal an unanswered choice takes its default
and a missing answer that is needed (`--url` for an endpoint) is a usage error that names
the option.

**Nothing half-written.** Both files are rendered into a directory of their own beside
the target, read back and validated there by the loaders every service uses
(`kb_core.config.load_config` and `check_loaded`; `load_routing` and
`load_embedder_config`), and only then moved into place, `kb.toml` last. When that last move
fails, the routing file is put back. A refusal leaves nothing behind. `--update` does the
same with the files it changes, and refuses when either was changed by somebody else while
it ran. The database is never connected to.

**The embedding model's width.** Every vector column is 1024 wide. `--embed-dimensions`
states the width of the model's vectors, and any other number is refused before anything
is asked of anybody. When the endpoint's key variable is set (or it needs no key), one
text is embedded through the engine's own client (`kb_core.inference_probe.embed_probe`,
the probe `kb serve` uses at start): a rejection (HTTP 400, 401, 403, 404) or a vector
of another width refuses, and nothing is written, but for a 404 from Ollama (above). An
endpoint that does not answer is a note, and the files are written. Whenever an
embedding endpoint is written and no vector came back, one line says the width was not
verified and that `kb serve` verifies it at start.

**Exit status.** 0 when the files were written, or `--update` found nothing to change; 1
for a refusal (a file that exists and neither `--force` nor `--update`, a `--notes` that is
not a directory or cannot be listed, a width other than 1024, an endpoint that rejects the embed, a second
endpoint beside Ollama, a rendered file that does not validate, a file that cannot be
replaced; with `--update`, no
`kb.toml`, one that does not load or cannot be edited, an `inference.toml` edited by hand),
with one `kb init: ...` line on stderr; 2 for a usage error.

**Imports.** The standard library only at the top; the engine's modules are imported by
the functions that use them, and only modules an install without extras can import.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import tomllib
import urllib.parse
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# The choices, in the order they are listed and asked. `ego_os.cli` gives the parser these
# tuples, so the command line, its help and the questions cannot disagree.
LLM_CHOICES = ("openai-compatible", "anthropic", "claude-code", "none")
EMBED_CHOICES = ("openai-compatible", "ollama", "none")

_ENDPOINT = "openai-compatible"
_NONE = "none"

# What `--embed ollama` stands for: the address Ollama listens on, under the path where it
# speaks the OpenAI protocol, and a model of it whose vectors are as wide as the columns.
OLLAMA_URL = "http://127.0.0.1:11434/v1"
OLLAMA_MODEL = "qwen3-embedding:0.6b"
# The family of models `kb_core.embedding.QUERY_INSTRUCTION` is the query format of, by the
# name less its namespace and tag: the name itself, or with one of its sizes after it, as
# the copies other people publish have it (`Qwen3-Embedding-0.6B-GGUF`).
_INSTRUCTED_FAMILY = re.compile(r"qwen3-embedding(-\d+(\.\d+)?b(-.*)?)?", re.IGNORECASE)

# What the Claude Code choice is for, in one sentence, said wherever the choice is shown:
# the list of choices, the help of --llm, and the output when it is chosen.
CLAUDE_CODE_BOUNDARY = (
    "Your Claude Code login is for your own KB (your data, on a machine or container you "
    "run, for your own agents); a product or service that serves other people uses an "
    "API key (--llm anthropic or --llm openai-compatible).")
_DATABASE_ENV = "KB_DATABASE_URL"
_CONFIG_NAME = "kb.toml"
_ROUTING_NAME = "inference.toml"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The `[mcp]` table written with `--notes`: this machine only, on the engine's own port.
_MCP_HOST, _MCP_PORT = "127.0.0.1", 3000
_NOTES_CONNECTOR = "kb_connectors.obsidian:ObsidianAdapter"
# The completion calls one new note costs at most: the passes of the shipped
# `enrichment.toml` that run over a new note, one call each. A test holds the two equal.
CALLS_PER_NOTE = 5
# How many times one question is put before the command gives up on it.
_TRIES = 3

Ask = Callable[[str], str]


class _Usage(Exception):
    """A mistake on the command line, or an answer that is needed and was not given."""


class _Refusal(Exception):
    """Something that stops the files being written. Its text is the line printed."""


# ---- what each choice writes --------------------------------------------------------------

@dataclass(frozen=True)
class _Llm:
    """How one `--llm` choice is written."""
    label: str                              # the line the question lists it with
    completion: str                         # where `render_routing` sends completion tasks
    passes: bool                            # `[enrichment] llm_passes`
    endpoint: bool = False                  # served by the OpenAI-compatible endpoint
    variable: tuple[str, str] | None = None  # a variable it always reads, and what it holds
    login: bool = False                     # runs on the `claude` command's own sign-in
    note: str | None = None                 # a sentence the list of choices ends with


@dataclass(frozen=True)
class _Embed:
    """How one `--embed` choice is written."""
    label: str
    embed: str                              # where `render_routing` sends `embed`
    enabled: bool                           # `[embedding] enabled`
    endpoint: bool = False
    ollama: bool = False                    # that endpoint is Ollama: no key, no question


def _llm_openai_compatible() -> _Llm:
    return _Llm("one endpoint that speaks the OpenAI protocol: one address, one key, and "
                "it can embed too", completion=_ENDPOINT, passes=True, endpoint=True)


def _llm_anthropic() -> _Llm:
    return _Llm("the Anthropic API, with the key in ANTHROPIC_API_KEY; it does not embed",
                completion="anthropic", passes=True,
                variable=("ANTHROPIC_API_KEY", "the Anthropic API key"))


def _llm_claude_code() -> _Llm:
    # `passes` is what a signed-in command gets. Whether it is signed in is asked when
    # the choice is made (`_claude_login`), and a command that is not gets the same
    # routing with the passes off.
    return _Llm("your own Claude Code login, through the claude command on this machine; "
                "it does not embed", completion="claude-cli", passes=True, login=True,
                note=CLAUDE_CODE_BOUNDARY)


def _llm_none() -> _Llm:
    # A routing file names every task, so when one is written for the embedder alone the
    # completion tasks keep the route the engine ships. Nothing runs them: the passes are
    # off, and the file says so in a comment.
    return _Llm("no LLM pass runs", completion="claude-cli", passes=False)


def _embed_openai_compatible() -> _Embed:
    return _Embed("an endpoint that speaks the OpenAI protocol, with a model whose "
                  "vectors are 1024 wide", embed=_ENDPOINT, enabled=True, endpoint=True)


def _embed_ollama() -> _Embed:
    return _Embed(f"Ollama on this machine, with its model {OLLAMA_MODEL} and no key; an "
                  "OpenAI-compatible endpoint for the LLM passes is then Ollama too",
                  embed=_ENDPOINT, enabled=True, endpoint=True, ollama=True)


def _embed_none() -> _Embed:
    # `local` is the route a routing file gives `embed` when nothing else is chosen. With
    # the switch off no embedder is built, so nothing is asked of it.
    return _Embed("nothing is embedded; search is by words", embed="local", enabled=False)


_LLM: dict[str, Callable[[], _Llm]] = {
    "openai-compatible": _llm_openai_compatible,
    "anthropic": _llm_anthropic,
    "claude-code": _llm_claude_code,
    "none": _llm_none,
}
_EMBED: dict[str, Callable[[], _Embed]] = {
    "openai-compatible": _embed_openai_compatible,
    "ollama": _embed_ollama,
    "none": _embed_none,
}


@dataclass(frozen=True)
class _Answers:
    """Everything the two files are written from. Only names and addresses: no secret."""
    database_env: str
    llm: str
    embed: str
    url: str | None = None
    key_env: str | None = None
    llm_model: str | None = None
    embed_model: str | None = None
    # The folder `--notes` named, absolute, and the port of the `[mcp]` table that is
    # written with it. Without a folder neither the source nor the table is written.
    notes: str | None = None
    port: int = _MCP_PORT
    # For `--llm claude-code` only: what the `claude` command said about its sign-in
    # (a `kb_core.ingest.claude_cli_client.CliLogin`, which holds no credential).
    login: Any = None
    # For `--update` only: the switches as the kb.toml has them, for a choice no option
    # made. None when the switch follows from the choice.
    kept_passes: bool | None = None
    kept_embedding: bool | None = None

    @property
    def routed(self) -> bool:
        """Whether a routing file is written: for any choice but none and none."""
        return (self.llm, self.embed) != (_NONE, _NONE)

    @property
    def passes(self) -> bool:
        """`[enrichment] llm_passes`: on for a choice that runs the passes, unless it
        runs them on the `claude` command and that command is not signed in. Nothing is
        switched on that would fail at the first note."""
        if self.kept_passes is not None:
            return self.kept_passes
        llm = _LLM[self.llm]()
        if llm.login and not (self.login is not None and self.login.signed_in):
            return False
        return llm.passes

    @property
    def embedding(self) -> bool:
        """`[embedding] enabled`."""
        if self.kept_embedding is not None:
            return self.kept_embedding
        return _EMBED[self.embed]().enabled

    @property
    def enrich(self) -> bool:
        """The notes source's `enrich`: on when anything was chosen that a note is
        enriched with. A `claude` that is not signed in counts: `llm_passes` is the
        switch that holds the passes back until it is."""
        return _LLM[self.llm]().passes or self.passes or self.embedding

    @property
    def query_instruction(self) -> str | None:
        """What a search query is wrapped in before it is embedded: the engine's own
        instruction for a model of the family it was made for, from Ollama. None for any
        other, whose queries are embedded as typed. The family is the model's name less
        its namespace and its tag."""
        if not _EMBED[self.embed]().ollama or self.embed_model is None:
            return None
        if not _INSTRUCTED_FAMILY.fullmatch(
                self.embed_model.rpartition("/")[2].partition(":")[0]):
            return None
        from kb_core.embedding import QUERY_INSTRUCTION

        return QUERY_INSTRUCTION


# ---- the command --------------------------------------------------------------------------

def terminal_ask() -> Ask | None:
    """The function that puts a question to the person at the terminal, or None when the
    standard input is not one (a pipe, a file, nothing): then no question is asked."""
    try:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    except ValueError:              # a standard input that was closed
        interactive = False
    return input if interactive else None


def run(args: argparse.Namespace, env: Mapping[str, str], cwd: Path,
        ask: Ask | None = None) -> int:
    """`kb init`, from its parsed arguments, and its exit status.

    `env` is read for three things only: whether each variable the files name is set,
    the key of an embedding endpoint for the one probe, and, for `--llm claude-code`,
    where the `claude` command is and what it is given when asked whether it is signed
    in (`PATH`, `KB_CLAUDE_CLI_BIN`; a token in it is handed to that command and to
    nothing else). `cwd` is where a relative
    `--config` is resolved. `ask` puts one question and returns the answer; None means
    there is no terminal, and nothing is asked."""
    try:
        return _run(args, env, Path(cwd), ask)
    except _Usage as exc:
        parser = getattr(args, "parser", None)
        if parser is not None:
            parser.print_usage(sys.stderr)
        print(f"kb init: error: {exc}", file=sys.stderr, flush=True)
        return 2
    except _Refusal as exc:
        print(f"kb init: {exc}", file=sys.stderr, flush=True)
        return 1


def _run(args: argparse.Namespace, env: Mapping[str, str], cwd: Path,
         ask: Ask | None) -> int:
    target = Path(args.config) if args.config else Path(_CONFIG_NAME)
    target = target if target.is_absolute() else cwd / target
    routing = target.parent / _ROUTING_NAME
    if target.is_dir():
        raise _Usage(f"--config names a directory; give the {_CONFIG_NAME} to write")
    if target.name == _ROUTING_NAME:
        raise _Usage(f"--config names {_ROUTING_NAME}, which is the name the routing file "
                     "is written under beside it; give the config another name")
    if not target.parent.is_dir():
        raise _Usage(f"--config: the directory {_shown(target.parent, cwd)} does not exist")
    # What an option gave wrongly is said before anything else: a mistake on the command
    # line is the same mistake whether or not a file is in the way.
    for flag, given in (("--database-url-env", args.database_url_env),
                        ("--key-env", args.key_env)):
        _name(flag, given, None, "", default=None)
    if args.url is not None:
        _needed("--url", args.url, None, "")
        problem = _usable_url(args.url.strip())
        if problem:
            raise _Usage(f"--url {problem}")
    if args.port is not None and args.notes is None:
        raise _Usage("--port belongs to --notes: it is the port of the [mcp] table that is "
                     "written with the notes source")
    notes = None if args.notes is None else _notes_folder(args.notes, cwd)
    if args.update:
        return _update(args, env, cwd, target, notes)
    if target.exists() and not args.force:
        update = ("--update changes it and keeps what you added; "
                  if notes is not None or args.embed == "ollama" else "")
        raise _Refusal(f"{_shown(target, cwd)} already exists; nothing was written "
                       f"({update}--force replaces it)")

    try:
        answers = _answers(args, ask)
    except KeyboardInterrupt:
        raise _Refusal("interrupted; nothing was written") from None
    answers = replace(answers, notes=notes, port=args.port or _MCP_PORT)
    answers = _claude_login(answers, env)
    if answers.routed and routing.exists() and not args.force:
        raise _Refusal(f"{_shown(routing, cwd)} already exists; nothing was written "
                       "(--force replaces it)")

    config_text = render_config(answers)
    routing_text = render_routing_file(answers)
    with _scratch(target.parent, cwd) as scratch:
        (scratch / _CONFIG_NAME).write_text(config_text, encoding="utf-8")
        if routing_text is not None:
            (scratch / _ROUTING_NAME).write_text(routing_text, encoding="utf-8")
        embedder = _validate(scratch, answers)
        verified, note = _probe(embedder, answers, env)
        moves = [(scratch / _CONFIG_NAME, target)]
        if routing_text is not None:
            moves.insert(0, (scratch / _ROUTING_NAME, routing))
        _put_in_place(moves, cwd)

    if note is not None:
        print(f"kb init: note: {note}", file=sys.stderr, flush=True)
    heads = [f"wrote {_shown(target, cwd)}"]
    if answers.routed:
        heads.append(f"wrote {_shown(routing, cwd)}")
    elif routing.exists():
        heads.append(f"{_shown(routing, cwd)} was already there and is left as it is; "
                     f"this {_CONFIG_NAME} does not use it")
    mcp = _config_data(answers).get("mcp")
    for line in _closing(answers, heads, target, routing, env, cwd, routed=answers.routed,
                         notes=notes, unverified=embedder is not None and not verified,
                         listener=mcp and (mcp["host"], mcp["port"])):
        print(line)
    return 0


@contextmanager
def _scratch(directory: Path, cwd: Path) -> Iterator[Path]:
    """A directory of its own in `directory`, where files are written and checked before
    they are moved into place, and which is gone afterwards. A refusal from the loaders
    names the file they read, which is the copy being checked; it is made to name the
    place the copy stands for."""
    try:
        scratch = Path(tempfile.mkdtemp(prefix=".kb-init-", dir=directory))
    except OSError as exc:
        raise _Refusal(f"cannot write in {_shown(directory, cwd)} "
                       f"({exc.strerror or type(exc).__name__}); nothing was written") from None
    try:
        yield scratch
    except _Refusal as exc:
        raise _Refusal(str(exc).replace(str(scratch), str(directory))) from None
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---- changing an install (--update) ---------------------------------------------------------

def _update(args: argparse.Namespace, env: Mapping[str, str], cwd: Path, target: Path,
            notes: str | None) -> int:
    """`kb init --update`: change the files that are there to what the options say, and
    nothing else in them. Returns the exit status."""
    from kb_core.config import ConfigError, load_config

    shown = _shown(target, cwd)
    if not target.exists():
        raise _Refusal(f"there is no {shown} to update; nothing was written (leave --update "
                       "out to write one)")
    # A link stays a link: the file it leads to is the one that is edited, and the one
    # the loader resolves `[files]` beside.
    path = target.resolve() if target.is_symlink() else target
    try:
        config = load_config(path, env={}).config
    except ConfigError as exc:
        raise _Refusal(f"{shown} does not load, so it is not updated: {exc}; nothing was "
                       "written") from None
    before = path.read_bytes()
    text = before.decode("utf-8")
    data = tomllib.loads(text)

    database_env = args.database_url_env or config.database.url.env_name
    if database_env is None or not _NAME.fullmatch(database_env):
        raise _Refusal(f"[database] url in {shown} names no environment variable (what it "
                       "holds is not repeated here); nothing was written (give the name with "
                       "--database-url-env)")
    named = config.files.inference is not None
    routing = path.parent / (data["files"]["inference"] if named else _ROUTING_NAME)

    routing_before = _bytes(routing)

    current = _current(args, config, routing if named else None)
    answers = _updated(args, current, routing, shown, cwd)
    answers = replace(
        answers, database_env=database_env, notes=notes, port=args.port or _MCP_PORT,
        kept_passes=config.enrichment.llm_passes if args.llm is None else None,
        kept_embedding=config.embedding.enabled if args.embed is None else None)
    if args.llm is not None:
        answers = _claude_login(answers, env)

    # Two arrangements are the same when the engine's writer gives them the same text.
    # The comment about the passes being off is no part of it.
    routes = answers.routed and (
        current is None or _routes(answers) != _routes(current)) and _asked(args)
    routing_text = render_routing_file(answers) if routes else None
    if routes and routing.exists() and not _written_by_init(routing):
        raise _edited_by_hand(routing, cwd)

    new_text = _edited(text, data, config, answers, shown, port=args.port,
                       names_routing=routes and not named)
    switched_on = answers.embedding and not config.embedding.enabled
    embedder = None

    def put_in_place(*moves: tuple[Path, Path]) -> None:
        # A sign-in check and an embed may have taken a while.
        for file, was in ((path, before), (routing, routing_before)):
            if moves and _bytes(file) != was:
                raise _Refusal(f"{_shown(file, cwd)} changed while this ran; nothing was "
                               "written (run it again)")
        _put_in_place(moves, cwd, keep_mode=True)

    with _scratch(path.parent, cwd) as scratch:
        (scratch / _CONFIG_NAME).write_bytes(new_text.encode("utf-8"))
        checked = _validate_config(scratch / _CONFIG_NAME, "with these changes")
        edited = [(scratch / _CONFIG_NAME, path)] if new_text != text else []
        if routing_text is None:
            if switched_on and named and _EMBED[answers.embed]().endpoint:
                embedder = _embedder(routing)
            verified, note = _probe(embedder, answers, env)
            put_in_place(*edited)
        else:
            with _scratch(routing.resolve().parent, cwd) as beside:
                (beside / _ROUTING_NAME).write_text(routing_text, encoding="utf-8")
                embedder = _validate_routing(beside / _ROUTING_NAME, answers)
                embedder = embedder if answers.embedding else None
                verified, note = _probe(embedder, answers, env)
                put_in_place((beside / _ROUTING_NAME, routing.resolve()), *edited)

    if note is not None:
        print(f"kb init: note: {note}", file=sys.stderr, flush=True)
    if routes and answers.embedding and config.embedding.enabled and (
            current is None or _embedder_identity(answers) != _embedder_identity(current)):
        print(f"kb init: warning: the embedder is now {answers.embed_model}. A database that "
              "already holds vectors of another one refuses it, and no command embeds them "
              f"again: it needs a new database (set {database_env} to one, then sync the "
              "sources again). kb doctor checks it", file=sys.stderr, flush=True)
    heads = [f"wrote {shown}" if new_text != text else f"{shown} needs no change"]
    if routes:
        heads.append(f"wrote {_shown(routing, cwd)}")
    elif named and _asked(args) and not answers.routed and routing.exists():
        heads.append(f"{_shown(routing, cwd)} is left as it is: with both choices none, "
                     "nothing uses it")
    if (routes and answers.url is not None and answers.key_env is None and args.key_env is None
            and current is not None and current.key_env is not None
            and not _EMBED[answers.embed]().ollama):
        heads.append(f"the key variable {current.key_env} belonged to the former address and is "
                     f"not kept: give --key-env {current.key_env} to send its key to this one")
    sources = checked.sources if "source" in data or notes is not None else ()
    own = next((source for source in sources if source.name == "notes"), None)
    passes_on = answers.passes and not config.enrichment.llm_passes
    if notes is None and (switched_on or passes_on):
        left = [source.name for source in sources if source.enabled and not source.enrich]
        if left:
            heads.append(f"not enriched: {', '.join(left)}. A model reads a source's notes "
                         "only with enrich = true under its [[source]]")
    if notes is not None and own is not None:
        if own.options.get("stamp") is not False:
            heads.append("the source named notes writes an id into each note it reads: set "
                         "stamp = false under its [source.options] to leave the notes alone")
        if not own.enabled:
            heads.append("the source named notes is switched off: set enabled = true under its "
                         "[[source]] to have the folder read")
    costed = notes
    if (notes is None and passes_on and own is not None and own.enabled and own.enrich
            and own.connector == _NOTES_CONNECTOR):
        costed = own.options["vault"]
    for line in _closing(answers, heads, target, routing, env, cwd, routed=routes,
                         notes=costed, unverified=embedder is not None and not verified,
                         listener=(checked.mcp.host, checked.mcp.port)
                         if "mcp" in data or notes is not None else None):
        print(line)
    return 0


def _asked(args: argparse.Namespace) -> bool:
    """Whether an option was given that says something about the routing."""
    return any(value is not None for value in (
        args.llm, args.embed, args.url, args.key_env, args.llm_model, args.embed_model,
        args.embed_dimensions))


def _current(args: argparse.Namespace, config: Any, routing: Path | None) -> _Answers | None:
    """The answers the files give now, or None when the routing file is not there or
    routes in a way no answers do. `routing` is the file the config names; without one the
    engine's own routing is in force, whose completion tasks all run on the `claude`
    command and whose `embed` is no choice of this command.

    With both switches off the routing file is one nothing uses: what it says is what was
    chosen before. A choice of it then counts only when `args` names it again, which finds
    its options there, or when only its options are given. `claude-code` counts always: the
    same files are written for a `claude` that is not signed in yet."""
    if routing is None:
        return _Answers(_DATABASE_ENV, "claude-code" if config.enrichment.llm_passes else _NONE,
                        _NONE)
    answers = _routing_answers(routing)
    if (answers is not None and answers.llm == "claude-code" and answers.embed != _NONE
            and not config.enrichment.llm_passes):
        # The same file is written for no LLM beside an embedder.
        answers = replace(answers, llm=_NONE)
    if (answers is None or config.enrichment.llm_passes or config.embedding.enabled
            or (_asked(args) and args.llm is None and args.embed is None)):
        return answers
    if answers.llm not in (args.llm, "claude-code"):
        answers = replace(answers, llm=_NONE, llm_model=None)
    if answers.embed != args.embed:
        answers = replace(answers, embed=_NONE, embed_model=None)
    if _LLM[answers.llm]().endpoint or _EMBED[answers.embed]().endpoint:
        return answers
    return replace(answers, url=None, key_env=None)


def _routing_answers(path: Path) -> _Answers | None:
    """The answers `kb init` would write the routing file at `path` for, going by what it
    routes and names, or None when there are none: every completion task has to go one
    way. Whether the file is byte for byte that one is `_written_by_init`'s question."""
    from kb_core.inference_routing import EMBED, TASKS, RoutingError, load_routing

    try:
        routes = load_routing({}, path=str(path))
        providers = tomllib.loads(path.read_text(encoding="utf-8")).get("provider", {})
    except (RoutingError, OSError, ValueError):
        return None
    completion = {routes[name].provider for name, spec in TASKS.items() if spec.kind != EMBED}
    llm = {"claude-cli": "claude-code", "anthropic": "anthropic",
           _ENDPOINT: _ENDPOINT}.get(completion.pop()) if len(completion) == 1 else None
    if llm is None:
        return None
    embed = _ENDPOINT if routes["embed"].provider == _ENDPOINT else _NONE
    if _ENDPOINT not in (llm, embed):
        return _Answers(_DATABASE_ENV, llm, embed)

    block = providers[_ENDPOINT]
    url, key_env = block["url"], block.get("api_key", {}).get("env")
    # Neither is repeated anywhere unless it is what this command would have taken.
    if _usable_url(url) or (key_env is not None and not _NAME.fullmatch(key_env)):
        return None
    answers = _Answers(
        _DATABASE_ENV, llm, embed, url=url, key_env=key_env,
        llm_model=block.get("completion_model") if llm == _ENDPOINT else None,
        embed_model=block["model"] if embed == _ENDPOINT else None)
    if llm == _ENDPOINT and answers.llm_model is None:
        return None
    # Ollama is that endpoint without a key: known by the instruction the preset writes,
    # and by the port where a model has none.
    ollama = replace(answers, embed="ollama")
    instruction = ollama.query_instruction
    if (embed == _ENDPOINT and key_env is None and url.endswith("/v1")
            and block.get("query_instruction") == instruction
            and (instruction is not None or urllib.parse.urlsplit(url).port
                 == urllib.parse.urlsplit(OLLAMA_URL).port)):
        return ollama
    return answers


def _routes(answers: _Answers) -> str | None:
    """The routing file of `answers`, whatever the switch says of the passes."""
    return render_routing_file(replace(answers, kept_passes=True))


def _written_by_init(path: Path) -> bool:
    """Whether the routing file at `path` is, byte for byte, one this command writes, with
    or without the comment that the passes are off."""
    answers = _routing_answers(path)
    if answers is None:
        return False
    return path.read_bytes() in [
        (render_routing_file(replace(answers, kept_passes=passes)) or "").encode("utf-8")
        for passes in (True, False)]


def _edited_by_hand(routing: Path, cwd: Path) -> _Refusal:
    return _Refusal(
        f"{_shown(routing, cwd)} is not as kb init writes it (it was edited by hand, or "
        "written by another version), so it is not replaced; nothing was written (move it "
        "aside, then run this again with --llm and --embed and the options of each)")


def _embedder_identity(answers: _Answers) -> tuple:
    """What makes two embedders' vectors comparable; the width is always the columns'."""
    return _EMBED[answers.embed]().embed, answers.embed_model, answers.query_instruction


def _updated(args: argparse.Namespace, current: _Answers | None, routing: Path,
             shown: str, cwd: Path) -> _Answers:
    """The answers `--update` writes: each option given, and for each left out what
    `current` says. The checks, and their words, are those of a first run."""
    if not _asked(args):
        return current or _Answers(_DATABASE_ENV, _NONE, _NONE)
    if current is None:
        missing = [flag for flag, given in (("--llm", args.llm), ("--embed", args.embed))
                   if given is None]
        if missing and routing.exists():
            raise _edited_by_hand(routing, cwd)
        if missing:
            raise _Usage(f"{' and '.join(missing)} must be given: {shown} names "
                         f"{_shown(routing, cwd)}, which is not there, so what it said "
                         "cannot be kept")
        return _answers(args, None)

    filled = argparse.Namespace(**vars(args))
    filled.llm, filled.embed = args.llm or current.llm, args.embed or current.embed
    by_llm, embed = _LLM[filled.llm]().endpoint, _EMBED[filled.embed]()
    same_ollama = embed.ollama and current.embed == filled.embed

    def keep(option: str) -> None:
        if getattr(filled, option) is None:
            setattr(filled, option, getattr(current, option))

    if by_llm:
        keep("llm_model")
    if embed.endpoint and (same_ollama or not embed.ollama):
        keep("embed_model")
    if (by_llm or embed.endpoint) and not embed.ollama:
        keep("url")
        # A key is sent only where the person said it goes.
        if current.url is not None and _origin(filled.url) == _origin(current.url):
            keep("key_env")
    if (embed.ollama and not same_ollama and by_llm and args.llm is None and args.url is None
            and current.url != OLLAMA_URL):
        raise _Refusal(
            f"the LLM passes use the OpenAI-compatible endpoint at {current.url}, and --embed "
            f"ollama is another, at {OLLAMA_URL}; a routing file names one, so nothing was "
            f"written (give --llm too: {_ENDPOINT} to run the passes on Ollama as well, or "
            f"another choice; or give --embed {_ENDPOINT} and an --embed-model of the endpoint "
            "in use)")
    return _answers(filled, None, ollama_url=current.url if same_ollama else None,
                    ollama_moves=same_ollama and _LLM[current.llm]().endpoint)


def _origin(url: str) -> tuple:
    """Who `url`, a usable address, is a request to: its scheme, host and port."""
    parts = urllib.parse.urlsplit(url.strip())
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}[parts.scheme]


def _edited(text: str, data: Mapping[str, Any], config: Any, answers: _Answers, shown: str, *,
            port: int | None, names_routing: bool) -> str:
    """The `kb.toml`'s text with the keys that change, and only those."""
    from ego_os.config_edit import CannotEdit, append, set_key

    changes: list[tuple[tuple[str | int, ...], str]] = []
    if answers.database_env != config.database.url.env_name:
        changes.append((("database", "url"),
                        f"{{ env = {_toml_string(answers.database_env)} }}"))
    if answers.embedding != config.embedding.enabled:
        changes.append((("embedding", "enabled"), _toml_bool(answers.embedding)))
    if answers.passes != config.enrichment.llm_passes:
        changes.append((("enrichment", "llm_passes"), _toml_bool(answers.passes)))
    if names_routing:
        changes.append((("files", "inference"), _toml_string(_ROUTING_NAME)))

    blocks: list[list[str]] = []
    if answers.notes is not None:
        wanted = _notes_source(answers.notes, enrich=answers.enrich)
        index = next((n for n, source in enumerate(config.sources)
                      if data.get("source") and source.name == wanted["name"]), None)
        if index is None:
            blocks.append(_source_lines(wanted))
        else:
            there = config.sources[index]
            if there.connector != wanted["connector"]:
                raise _Refusal(f"the source named {there.name} in {shown} is read by another "
                               "connector than a folder of notes is; nothing was written "
                               "(give that source another name first)")
            if there.options.get("vault") != answers.notes:
                changes.append((("source", index, "options", "vault"),
                                _toml_string(answers.notes)))
            if there.enrich != answers.enrich:
                changes.append((("source", index, "enrich"), _toml_bool(answers.enrich)))
        if "mcp" not in data:
            blocks.append(_mcp_lines({"host": _MCP_HOST, "port": answers.port}))
        elif port is not None and port != config.mcp.port:
            changes.append((("mcp", "port"), str(port)))
    try:
        for path, written in changes:
            text = set_key(text, path, written)
        for block in blocks:
            text = append(text, "\n".join(block))
    except CannotEdit as exc:
        raise _Refusal(f"{shown} is laid out in a way this command does not edit; nothing was "
                       f"written (by hand: {exc})") from None
    return text


def _bytes(path: Path) -> bytes | None:
    """What the file at `path` holds, or None when there is none to read."""
    try:
        return path.read_bytes()
    except OSError:
        return None


def _put_in_place(moves: Sequence[tuple[Path, Path]], cwd: Path, *,
                  keep_mode: bool = False) -> None:
    """Move each checked file over the path it was written for, in order, and all of them
    or none: when one cannot be moved, those moved before it are put back as they were.
    `keep_mode` gives a file the mode of the one it replaces."""
    moved: list[tuple[Path | None, Path]] = []
    for written, path in moves:
        former = None
        try:
            if path != moves[-1][1] and os.path.lexists(path):
                former = written.with_name(f"{written.name}.former")
                shutil.copy(path, former, follow_symlinks=False)
            if keep_mode and path.exists():
                shutil.copymode(path, written)
            written.replace(path)
        except OSError as exc:
            for copy, place in reversed(moved):
                if copy is None:
                    place.unlink()
                else:
                    copy.replace(place)
            raise _Refusal(f"cannot replace {_shown(path, cwd)} "
                           f"({exc.strerror or type(exc).__name__}); nothing was "
                           "written") from None
        moved.append((former, path))


# ---- the answers ----------------------------------------------------------------------------

def _answers(args: argparse.Namespace, ask: Ask | None, *,
             ollama_url: str | None = None, ollama_moves: bool = False) -> _Answers:
    """The answers, from the options and, at a terminal, from questions for the rest.

    An option that belongs to a choice that was not made is a usage error: it would
    otherwise be dropped without a word. A width other than the columns' is refused here,
    before the endpoint's details are asked for. `ollama_url` is where Ollama is when no
    option says, for an install that has it somewhere else than the preset does, and
    `ollama_moves` whether the LLM passes run there already, so that `--url` moves the one
    endpoint and names no second."""
    # `--notes` and `--embed ollama` are the setup in one command, which asks nothing.
    one_command = args.notes is not None or args.embed == "ollama"
    database_env = _name("--database-url-env", args.database_url_env,
                         None if one_command else ask,
                         "The environment variable that holds the database URL "
                         "(its name; the URL itself is never written)",
                         default=_DATABASE_ENV)
    llm = _choice("--llm", args.llm, ask,
                  "What runs the LLM passes (entities, summaries, concepts)?",
                  {name: make().label for name, make in _LLM.items()},
                  notes=[f"{name}: {made.note}" for name, made in
                         ((name, make()) for name, make in _LLM.items()) if made.note])
    embed = _choice("--embed", args.embed, ask,
                    "What embeds, for search by meaning?",
                    {name: make().label for name, make in _EMBED.items()})
    by_llm, by_embed = _LLM[llm]().endpoint, _EMBED[embed]().endpoint
    ollama = _EMBED[embed]().ollama

    if ollama and args.key_env is not None:
        raise _Usage(f"--key-env belongs to {_ENDPOINT}: with --embed {embed} the one "
                     "endpoint is Ollama, which takes no key")
    for flag, value, wanted, belongs in (
            ("--url", args.url, by_llm or by_embed,
             f"describes the OpenAI-compatible endpoint, and neither --llm nor --embed is "
             f"{_ENDPOINT} (nor is --embed ollama)"),
            ("--key-env", args.key_env, by_llm or by_embed,
             f"names the key of the OpenAI-compatible endpoint, and neither --llm nor "
             f"--embed is {_ENDPOINT} (the Anthropic API's key is always read from "
             "ANTHROPIC_API_KEY, and the claude command has no key to name: it uses its "
             "own sign-in)"),
            ("--llm-model", args.llm_model, by_llm,
             f"belongs to --llm {_ENDPOINT} (the Anthropic API and the claude command run "
             "each pass on the model the engine's own routing names for it)"),
            ("--embed-model", args.embed_model, by_embed,
             f"belongs to --embed {_ENDPOINT} or --embed ollama"),
            ("--embed-dimensions", args.embed_dimensions, by_embed,
             f"belongs to --embed {_ENDPOINT} or --embed ollama")):
        if value is not None and not wanted:
            raise _Usage(f"{flag} {belongs}")
    _check_width(args.embed_dimensions)
    if not (by_llm or by_embed):
        return _Answers(database_env, llm, embed)

    if ollama:
        url = _ollama_url(args.url, ollama_url or OLLAMA_URL, shared=by_llm and not ollama_moves)
        llm_model = (_needed("--llm-model", args.llm_model, ask,
                             f"The model that runs the LLM passes, on Ollama at {url}")
                     if by_llm else None)
        embed_model = (OLLAMA_MODEL if args.embed_model is None
                       else _needed("--embed-model", args.embed_model, None, ""))
        return _Answers(database_env, llm, embed, url=url, llm_model=llm_model,
                        embed_model=embed_model)

    shared = (" (one endpoint serves both the LLM passes and the embedder: a routing file "
              "names one)" if by_llm and by_embed else "")
    url = _needed("--url", args.url, ask,
                  f"The address of the OpenAI-compatible endpoint, such as "
                  f"https://example.com/v1{shared}", check=_usable_url)
    key_env = _name("--key-env", args.key_env, ask,
                    "The environment variable that holds the endpoint's key (its name, "
                    "never the key; empty when the endpoint needs no key)", default=None)
    llm_model = (_needed("--llm-model", args.llm_model, ask,
                         "The model that runs the LLM passes on that endpoint")
                 if by_llm else None)
    embed_model = (_needed("--embed-model", args.embed_model, ask,
                           "The embedding model on that endpoint (its vectors must be "
                           "1024 wide)")
                   if by_embed else None)
    return _Answers(database_env, llm, embed, url=url, key_env=key_env,
                    llm_model=llm_model, embed_model=embed_model)


def _ollama_url(given: str | None, own: str, *, shared: bool) -> str:
    """The address of `--embed ollama`: its `own`, or the one `--url` gives. `shared` is
    whether the LLM passes run on the OpenAI-compatible endpoint too. There is one such
    endpoint, so an address that is not Ollama's own is then somebody's second, and
    neither of the two is dropped without a word."""
    if given is None:
        return own
    url = given.strip().rstrip("/")
    if shared and url != own:
        raise _Refusal(f"--embed ollama puts the one OpenAI-compatible endpoint at "
                       f"{own}, and --url names another; a routing file names one, so "
                       "nothing was written (leave --url out to run the LLM passes on Ollama "
                       f"too, or give --embed {_ENDPOINT} to use the endpoint --url names)")
    if not url.endswith("/v1"):
        raise _Usage("--url must end in /v1 with --embed ollama: that is where Ollama speaks "
                     f"the OpenAI protocol, as in {OLLAMA_URL}")
    return url


def _notes_folder(given: str, cwd: Path) -> str:
    """The folder `--notes` names, as the config holds it: `~` expanded, absolute against
    `cwd` and normalised. A link in it is kept, so the config names the path the person
    knows. What is not a directory, or cannot be listed, is refused."""
    if not given.strip():
        raise _Usage("--notes is empty")
    folder = os.path.normpath(cwd / os.path.expanduser(given))
    if not os.path.isdir(folder):
        raise _Refusal(f"--notes: {given} is not a directory; nothing was written")
    try:
        with os.scandir(folder):
            pass
    except OSError as exc:
        raise _Refusal(f"--notes: {given} cannot be listed ({exc.strerror or type(exc).__name__})"
                       "; nothing was written (let this user, and the terminal program, "
                       "read the folder)") from None
    try:
        folder.encode("utf-8")
    except UnicodeEncodeError:
        raise _Refusal("--notes: the folder's path is not valid UTF-8, which a TOML file "
                       "must be; nothing was written") from None
    return folder


def _claude_login(answers: _Answers, env: Mapping[str, str]) -> _Answers:
    """`answers` with what the `claude` command says about its sign-in, when the choice
    is the one that runs on it; `answers` itself for every other choice, and then the
    command is not run.

    The command is found and asked with `env` (`cli_login_status`): `claude auth status`,
    within five seconds, with the API-key variables left out as a completion leaves them
    out. Nothing it holds is a credential or an address."""
    if not _LLM[answers.llm]().login:
        return answers

    from kb_core.ingest.claude_cli_client import cli_login_status

    return replace(answers, login=cli_login_status(env))


def _put(ask: Ask, prompt: str) -> str | None:
    """One question and its answer, trimmed; None when the input ended instead."""
    try:
        return ask(prompt).strip()
    except EOFError:
        return None


def _choice(flag: str, given: str | None, ask: Ask | None, question: str,
            labels: Mapping[str, str], *, notes: Sequence[str] = ()) -> str:
    """One of `labels`' names: the option's value, else the answer at a terminal, else
    `none`. An answer is a name or its number in the list; an empty one takes `none`.
    `notes` are sentences shown under the list, each about one choice."""
    if given is not None:
        return given
    if ask is None:
        return _NONE
    names = list(labels)
    width = max(len(name) for name in names)
    listing = "\n".join([*(f"  {n}. {name:<{width}}  {labels[name]}"
                           for n, name in enumerate(names, 1)),
                         *(f"  {note}" for note in notes)])
    prompt = f"{question}\n{listing}\nA number or a name [{_NONE}]: "
    for _ in range(_TRIES):
        answer = _put(ask, prompt)
        if not answer:
            return _NONE
        if answer.lower() in names:
            return answer.lower()
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        # The answer is not repeated: anything may have been pasted here.
        prompt = f"That is not one of the choices. A number or a name [{_NONE}]: "
    raise _Usage(f"no usable answer was given; choose with {flag}")


def _name(flag: str, given: str | None, ask: Ask | None, question: str, *,
          default: str | None) -> str | None:
    """The name of an environment variable: the option's value, else the answer at a
    terminal, else `default`. What is not a name is refused and never repeated, in an
    error or in the next question: it may be the secret itself."""
    not_a_name = ("takes the name of an environment variable (letters, digits and "
                  "underscores), never the value it holds")
    if given is not None:
        if not _NAME.fullmatch(given):
            raise _Usage(f"{flag} {not_a_name}; what was given is not a name and is not "
                         "repeated here")
        return given
    if ask is None:
        return default
    prompt = f"{question}{f' [{default}]' if default else ''}: "
    for _ in range(_TRIES):
        answer = _put(ask, prompt)
        if not answer:
            return default
        if _NAME.fullmatch(answer):
            return answer
        prompt = (f"That is not the name of a variable (letters, digits and underscores). "
                  f"Give the name, never the value it holds"
                  f"{f' [{default}]' if default else ''}: ")
    raise _Usage(f"no usable answer was given; {flag} {not_a_name}")


def _needed(flag: str, given: str | None, ask: Ask | None, question: str, *,
            check: Callable[[str], str | None] | None = None) -> str:
    """An answer the files cannot be written without: the option's value, else the answer
    at a terminal, else a usage error that names the option. `check` returns what is wrong
    with a value, or None."""
    if given is not None:
        value = given.strip()
        problem = "is empty" if not value else check(value) if check else None
        if problem:
            raise _Usage(f"{flag} {problem}")
        return value
    if ask is None:
        raise _Usage(f"{flag} is needed: {question[0].lower()}{question[1:]}")
    prompt = f"{question}: "
    for _ in range(_TRIES):
        answer = _put(ask, prompt)
        if answer is None:
            break
        problem = "is empty" if not answer else check(answer) if check else None
        if not problem:
            return answer
        prompt = f"That {problem}. {question}: "
    raise _Usage(f"no usable answer was given; give {flag}")


def _usable_url(url: str) -> str | None:
    """What is wrong with `url` as the address of an endpoint, or None. The routing loader
    has the last word when the file is read back; this is the same rule, asked first so
    that the answer names the option. The address is never repeated: it could carry a
    credential."""
    try:
        parts = urllib.parse.urlsplit(url)
        usable = (parts.scheme in ("http", "https") and bool(parts.hostname)
                  and (parts.port is None or parts.port > 0))
    except ValueError:
        return "must be an http:// or https:// address with a host, such as https://example.com/v1"
    if not usable:
        return "must be an http:// or https:// address with a host, such as https://example.com/v1"
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        return ("takes no user name, password, query or fragment (the key is named with "
                "--key-env and read from that variable)")
    return None


def _check_width(stated: int | None) -> None:
    """Refuse a stated width that is not the width of the vector columns."""
    from kb_core.inference_routing import EMBED_DIMENSIONS

    if stated is not None and stated != EMBED_DIMENSIONS:
        raise _Refusal(
            f"every vector column is {EMBED_DIMENSIONS} wide, so a model whose vectors "
            f"have {stated} values cannot be stored; nothing was written (choose a model "
            f"that returns {EMBED_DIMENSIONS}, or one that takes a dimensions setting of "
            f"{EMBED_DIMENSIONS})")


# ---- the two files ----------------------------------------------------------------------------

def _toml_string(value: str) -> str:
    """`value` as a TOML basic string. JSON's escapes are all TOML's, but not the pair of
    them JSON writes for a character beyond the first 65,536 (an emoji in a folder's
    name), so a character that is not ASCII is written as itself; DEL is the one
    character JSON leaves alone and TOML does not allow bare."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _config_data(answers: _Answers) -> dict[str, Any]:
    """The tables of the `kb.toml`, as plain data: what the rendered file must parse to."""
    data: dict[str, Any] = {
        "database": {"url": {"env": answers.database_env}, "schema": "kb", "mode": "managed"},
        "embedding": {"enabled": answers.embedding},
        "enrichment": {"llm_passes": answers.passes},
    }
    if answers.routed:
        data["files"] = {"inference": _ROUTING_NAME}
    if answers.notes is not None:
        data["source"] = [_notes_source(answers.notes, enrich=answers.enrich)]
        data["mcp"] = {"host": _MCP_HOST, "port": answers.port}
    return data


def _notes_source(folder: str, *, enrich: bool) -> dict[str, Any]:
    """The `[[source]]` entry over a folder of Markdown notes. `stamp` is off, unlike the
    connector's own default: `kb init` sets up nothing that writes into the notes."""
    return {"name": "notes", "connector": _NOTES_CONNECTOR,
            "every": "tick", "enrich": enrich,
            "options": {"vault": folder, "layer": "Notes", "stamp": False}}


def render_config(answers: _Answers) -> str:
    """The text of the `kb.toml`."""
    data = _config_data(answers)
    lines = [
        "# The config of this ego-OS install, written by `kb init`. `kb config check`",
        "# validates it, and `kb config show` prints every value and where it came from.",
        "",
        "[database]",
        f"url = {{ env = {_toml_string(data['database']['url']['env'])} }}",
        f"schema = {_toml_string(data['database']['schema'])}",
        f"mode = {_toml_string(data['database']['mode'])}",
        "",
        "[embedding]",
        f"enabled = {_toml_bool(data['embedding']['enabled'])}",
        "",
        "[enrichment]",
        f"llm_passes = {_toml_bool(data['enrichment']['llm_passes'])}",
        "",
    ]
    if "files" in data:
        lines += ["[files]", f"inference = {_toml_string(data['files']['inference'])}", ""]
    lines += ["# Each source is its own [[source]] table: add one for every connector.", ""]
    for source in data.get("source", []):
        lines += _source_lines(source)
    if "mcp" in data:
        lines += _mcp_lines(data["mcp"])
    return "\n".join(lines)


def _mcp_lines(mcp: Mapping[str, Any]) -> list[str]:
    return ["[mcp]", f"host = {_toml_string(mcp['host'])}", f"port = {mcp['port']}", ""]


def _source_lines(source: Mapping[str, Any]) -> list[str]:
    """The lines of the notes source's `[[source]]` table, a blank one after them."""
    options = source["options"]
    return [
        "[[source]]",
        f"name = {_toml_string(source['name'])}",
        f"connector = {_toml_string(source['connector'])}",
        f"every = {_toml_string(source['every'])}",
        f"enrich = {_toml_bool(source['enrich'])}",
        "[source.options]",
        f"vault = {_toml_string(options['vault'])}",
        f"layer = {_toml_string(options['layer'])}",
        f"stamp = {_toml_bool(options['stamp'])}   # true writes an id into each note, so a "
        "moved note keeps its identity",
        "",
    ]


def _toml_bool(value: bool) -> str:
    return "true" if value else "false"


def render_routing_file(answers: _Answers) -> str | None:
    """The text of the `inference.toml`, or None when no routing file is written. The
    engine's own writer renders it; this only says which arrangement."""
    if not answers.routed:
        return None
    from kb_core.inference_routing import render_routing

    llm, embed = _LLM[answers.llm](), _EMBED[answers.embed]()
    try:
        return render_routing(
            completion=llm.completion, embed=embed.embed, url=answers.url,
            api_key_env=answers.key_env, completion_model=answers.llm_model,
            embed_model=answers.embed_model, query_instruction=answers.query_instruction,
            passes_off=not answers.passes) + "\n"
    except ValueError as exc:
        raise _Refusal(f"{exc}; nothing was written") from None


def _routing_block(answers: _Answers) -> dict[str, Any] | None:
    """The endpoint's block as plain data: what the rendered routing file must parse to,
    or None when it names no endpoint."""
    from kb_core.inference_routing import EMBED_DIMENSIONS

    llm, embed = _LLM[answers.llm](), _EMBED[answers.embed]()
    if not (llm.endpoint or embed.endpoint):
        return None
    block: dict[str, Any] = {"url": answers.url}
    if answers.key_env is not None:
        block["api_key"] = {"env": answers.key_env}
    if llm.endpoint:
        block["completion_model"] = answers.llm_model
    if embed.endpoint:
        block["model"] = answers.embed_model
        block["dimensions"] = EMBED_DIMENSIONS
    if answers.query_instruction is not None:
        block["query_instruction"] = answers.query_instruction
    return block


def _validate(scratch: Path, answers: _Answers) -> Any:
    """Read the rendered files back and hold them to the loaders the services use.

    Each file must parse to exactly what was meant (so nothing an answer held can have
    changed the file's shape), the config must be one an engine opens with, and the
    routing file one a daemon starts with, routing every task where the choice sends it.
    The files are read alone, with an empty environment: what is checked is what was
    written. Returns the embedder's config when an embedding endpoint was written, else
    None. Raises `_Refusal`."""
    config = scratch / _CONFIG_NAME
    if tomllib.loads(config.read_text(encoding="utf-8")) != _config_data(answers):
        raise _Refusal(f"the {_CONFIG_NAME} it rendered does not read back as it was "
                       f"meant{_BUG}")
    _validate_config(config, "it rendered")
    return _validate_routing(scratch / _ROUTING_NAME, answers) if answers.routed else None


_BUG = "; nothing was written (this is a fault in kb init, not in what you gave it)"


def _validate_config(path: Path, which: str) -> Any:
    """Hold the `kb.toml` at `path` to what an engine opens with, and return the config it
    resolves to. `which` is what a refusal calls the file."""
    from kb_core.config import ConfigError, load_config
    from kb_core.config.cli import check_loaded

    try:
        loaded = load_config(path, env={})
        check_loaded(loaded)
    except ConfigError as exc:
        raise _Refusal(f"the {_CONFIG_NAME} {which} is refused: {exc}; nothing was "
                       "written") from None
    return loaded.config


def _embedder(path: Path) -> Any:
    """The embedder the routing file at `path` names. Raises `_Refusal`."""
    from kb_core.inference_routing import RoutingError, load_embedder_config

    try:
        return load_embedder_config({}, path=str(path))
    except RoutingError as exc:
        raise _Refusal(f"the {_ROUTING_NAME} it rendered is refused: {exc}; nothing was "
                       "written") from None


def _validate_routing(routing_path: Path, answers: _Answers) -> Any:
    """Hold the routing file at `routing_path` to `answers`, and return its embedder when
    that is an endpoint, else None."""
    from kb_core.inference_routing import EMBED, TASKS, load_routing

    llm, embed = _LLM[answers.llm](), _EMBED[answers.embed]()
    parsed = tomllib.loads(routing_path.read_text(encoding="utf-8"))
    if parsed.get("provider", {}).get(_ENDPOINT) != _routing_block(answers):
        raise _Refusal(f"the {_ROUTING_NAME} it rendered does not read back as it was "
                       f"meant{_BUG}")
    embedder = _embedder(routing_path)              # it holds the whole file to the loader
    routes = load_routing({}, path=str(routing_path))
    for name, spec in TASKS.items():
        wanted = embed.embed if spec.kind == EMBED else llm.completion
        if routes[name].provider != wanted:
            raise _Refusal(f"the {_ROUTING_NAME} it rendered routes {name} elsewhere than "
                           f"was meant{_BUG}")
    return embedder if embed.endpoint else None


def _probe(embedder: Any, answers: _Answers, env: Mapping[str, str]) -> tuple[bool, str | None]:
    """Ask the embedding endpoint for one vector, when it can be asked.

    Returns whether a vector of the right width came back, and a note for an endpoint
    that was asked and gave none. Nothing is asked when no embedding endpoint is written,
    or when its key variable is not set now: the files name the variable, and `kb serve`
    asks at start. A rejection, and a vector of another width, raise `_Refusal`; but a
    404 from Ollama is a model that is not pulled yet, and is a note."""
    if embedder is None:
        return False, None
    if answers.key_env is not None and not (env.get(answers.key_env) or "").strip():
        return False, None

    from kb_core.inference_probe import embed_probe

    ollama = _EMBED[answers.embed]().ollama
    pull = f"`ollama pull {shlex.quote(answers.embed_model or '')}`"
    result = embed_probe(embedder, env)
    if ollama and result.status == 404:
        return False, (f"Ollama at {answers.url} does not have the model "
                       f"{answers.embed_model} (HTTP 404); the files are written all the "
                       f"same. Before kb serve, where Ollama runs: {pull}")
    if result.refusal is not None:
        check = ("--url and --embed-model" if ollama else
                 f"--url, --embed-model and {'--key-env' if answers.key_env is None else 'the key'}")
        raise _Refusal(f"{result.refusal}; nothing was written (check {check})")
    if result.verified:
        return True, None
    if ollama:
        return False, (f"Ollama at {answers.url} gave no vector when asked for one (not "
                       "running, still loading the model, or failing); the files are "
                       "written all the same. Before kb serve, where Ollama runs: start it "
                       f"with `ollama serve`, then {pull}")
    return False, ("the embedding endpoint gave no vector when asked for one (no answer, "
                   "or a failure that is not a rejection); the files are written all the "
                   "same")


# ---- what is said at the end --------------------------------------------------------------

def _shown(path: Path, cwd: Path) -> str:
    """`path` as a person would type it from `cwd`: relative when it lies below."""
    try:
        return str(path.relative_to(cwd))
    except ValueError:
        return str(path)


def _closing(answers: _Answers, heads: Sequence[str], target: Path, routing: Path,
             env: Mapping[str, str], cwd: Path, *, routed: bool, notes: str | None,
             unverified: bool, listener: tuple[str, int] | None) -> list[str]:
    """The lines printed once the files are in place: the `heads`, which say what was
    written, then which of the variables the files name are not set now, whether the
    embedding model's width was verified, what an LLM pass over the notes costs, the
    commands to run next and, when the config has an `[mcp]` table, the command that
    connects an agent to its `listener`. That command is printed and never run. `routed`
    is whether a routing file was written by this run, and `notes` the folder an LLM now
    reads, if any."""
    from kb_core.inference_routing import EMBED_DIMENSIONS

    llm, embed = _LLM[answers.llm](), _EMBED[answers.embed]()
    option = ""
    remarks = []
    other = (env.get("KB_CONFIG") or "").strip()
    if other and _resolved(Path(other), cwd) != _resolved(target, cwd):
        remarks = [f"KB_CONFIG names another file ({other}): the kb commands read that "
                   "one, not the file written here, unless --config is given"]
        option = f" --config {shlex.quote(_shown(target, cwd))}"
    elif not other and _resolved(target, cwd) != _resolved(Path(_CONFIG_NAME), cwd):
        option = f" --config {shlex.quote(_shown(target, cwd))}"

    lines = list(heads)
    if routed and llm.endpoint and embed.endpoint:
        which = f", Ollama at {answers.url}" if embed.ollama else ""
        lines.append(f"the LLM passes and the embedder use the one endpoint{which}: a routing "
                     "file names one OpenAI-compatible endpoint, with one address and one key")
    if answers.login is not None:
        lines += _login_lines(answers, option)
    if notes is not None and answers.llm != _NONE:
        lines.append(_cost_line(notes))

    if routed and embed.ollama and answers.query_instruction is None:
        lines.append(f"search queries are embedded as typed: the engine has no query "
                     f"instruction for {answers.embed_model} (if the model has one, set "
                     f"query_instruction in {_shown(routing, cwd)} before the first note is "
                     "embedded)")

    named = [(answers.database_env, "the database URL")]
    if answers.key_env is not None:
        named.append((answers.key_env, "the key of the OpenAI-compatible endpoint"))
    if llm.variable is not None:
        named.append(llm.variable)
    for name, holds in named:
        if not (env.get(name) or "").strip():
            lines.append(f"not set now: {name} ({holds}); set it where the kb commands run")

    if unverified:
        lines.append(
            f"not verified: the width of the vectors {answers.embed_model} returns. Every "
            f"vector column is {EMBED_DIMENSIONS} wide; kb serve verifies the model at "
            "start and refuses another width")

    lines += remarks
    lines += ["next:", f"  kb config check{option}", f"  kb serve{option}"]
    if listener is not None:
        from ego_os.attach import listener_url

        lines += ["to connect Claude Code, in another terminal while kb serve runs:",
                  f"  claude mcp add --transport http kb {listener_url(*listener)}"]
    return lines


def _cost_line(folder: str) -> str:
    """How many notes an LLM would read and what each can cost. They are counted by the
    connector's own rule for which files it reads."""
    from kb_connectors.obsidian import iter_markdown

    unread: list[OSError] = []
    count = sum(1 for _ in iter_markdown(Path(folder), unread.append))
    but = (f" (not counting {len(unread)} folder{'' if len(unread) == 1 else 's'} that cannot "
           "be listed)" if unread else "")
    return (f"{folder} holds {count} Markdown file{'' if count == 1 else 's'}{but}: each can cost "
            f"up to {CALLS_PER_NOTE} completion calls, plus follow-on calls (entities, "
            "concepts, re-analysis, retries)")


def _login_lines(answers: _Answers, option: str) -> list[str]:
    """What is said about the Claude Code choice once the files are in place: what it is
    for, and either how the `claude` command is signed in or, when it is not, the two
    ways to sign in and the command that turns the passes on afterwards, with the
    `--config` option it needs. No line holds a
    credential or an address: only what `CliLogin` carries is read."""
    from kb_core.ingest.claude_cli_client import (
        LOGIN_AUTH_METHOD,
        MISSING,
        OAUTH_TOKEN_VAR,
        SIGNED_OUT,
    )

    login = answers.login
    lines = [CLAUDE_CODE_BOUNDARY]
    if login is not None and login.signed_in:
        if login.by_token:
            how = f"a token from the environment ({OAUTH_TOKEN_VAR})"
        elif login.auth_method == LOGIN_AUTH_METHOD:
            how = "your Claude Code login"
        elif login.auth_method is not None:
            how = f"the credential it reports as {login.auth_method}"
        else:
            how = "a credential it does not name"
        if login.expires_at is not None:
            ends = f"; the sign-in ends on {login.expires_at.date().isoformat()}"
        elif login.unconfirmed_end is not None:
            # Less than a day ahead, or past: said as what the command reports, since it
            # is either the sign-in's last day or not the sign-in's end at all.
            ends = ("; claude gives an end of sign-in less than a day ahead, or past "
                    f"({login.unconfirmed_end.date().isoformat()}): if that is the "
                    "end of this sign-in, sign in again")
        else:
            ends = ""
        lines.append(f"claude is signed in with {how}{ends}")
        lines.append("the LLM passes are on and run through the claude command "
                     f"({login.binary}), as the user that runs kb serve")
        return lines

    state = login.state if login is not None else MISSING
    if state == MISSING:
        what = ("the claude command was not found on PATH (install Claude Code, or name "
                "the command with KB_CLAUDE_CLI_BIN)")
    elif state == SIGNED_OUT:
        what = "the claude command is signed out"
    else:
        what = "the claude command did not say whether it is signed in"
    lines += [
        f"{what}: the LLM passes are written off ([enrichment] llm_passes = false), so "
        "nothing is switched on that would fail",
        "two ways to sign in:",
        "  claude auth login",
        f"  claude setup-token   (on a machine with a browser; then set {OAUTH_TOKEN_VAR} "
        "in the environment of the user that runs kb serve)",
        "once signed in, turn the passes on: set llm_passes = true under [enrichment] "
        "in the kb.toml",
        f"  (or run kb init --update --llm claude-code{option}, which does it for you and "
        "keeps everything else in the file)",
    ]
    return lines


def _resolved(path: Path, cwd: Path) -> Path:
    return (path if path.is_absolute() else cwd / path).resolve()
