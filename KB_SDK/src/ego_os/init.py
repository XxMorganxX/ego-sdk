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
  --force` with the same options, which writes both files anew and so loses the tables
  the host added to the first.

No token is asked for, here or anywhere, and nothing this command writes or prints holds
one: the token stays in the environment, where the `claude` command reads it.

**What is written.** `kb.toml`: the variable the database URL is read from (`[database]
url`), `schema = "kb"`, `mode = "managed"`, the two switches (`[embedding] enabled`,
`[enrichment] llm_passes`) and, when there is a routing file, `[files] inference`. No
source, no `[mcp]` table: those are the host's to add. `inference.toml`: every task routed,
written by `kb_core.inference_routing.render_routing`, which is the one writer of that
format. With `--llm none --embed none` no routing file is written.

**No secret is asked for, written or printed.** A key, a token and the database URL are
only ever named, by the environment variable that holds each. Where a name belongs, only
a name is taken (letters, digits and underscores), and what was given instead is never
repeated: it may be the key itself, typed in the wrong place. The variables need not be
set when this runs; the command lists the ones that are not.

**Questions.** A question is asked only when the standard input is a terminal, and only
for an answer no option gave. Without a terminal an unanswered choice takes its default
and a missing answer that is needed (`--url` for an endpoint) is a usage error that names
the option.

**Nothing half-written.** Both files are rendered into a directory of their own beside
the target, read back and validated there by the loaders every service uses
(`kb_core.config.load_config` and `check_loaded`; `load_routing` and
`load_embedder_config`), and only then moved into place, `kb.toml` last. A refusal leaves
nothing behind. The database is never connected to.

**The embedding model's width.** Every vector column is 1024 wide. `--embed-dimensions`
states the width of the model's vectors, and any other number is refused before anything
is asked of anybody. When the endpoint's key variable is set (or it needs no key), one
text is embedded through the engine's own client (`kb_core.inference_probe.embed_probe`,
the probe `kb serve` uses at start): a rejection (HTTP 400, 401, 403, 404) or a vector of
another width refuses, and nothing is written. An endpoint that does not answer is a note,
and the files are written. Whenever an embedding endpoint is written and no vector came
back, one line says the width was not verified and that `kb serve` verifies it at start.

**Exit status.** 0 when the files were written; 1 for a refusal (a file that exists and
no `--force`, a width other than 1024, an endpoint that rejects the embed, a rendered
file that does not validate), with one `kb init: ...` line on stderr; 2 for a usage error.

**Imports.** The standard library only at the top; the engine's modules are imported by
the functions that use them, and only modules an install without extras can import.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import sys
import tempfile
import tomllib
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The choices, in the order they are listed and asked. `ego_os.cli` gives the parser these
# tuples, so the command line, its help and the questions cannot disagree.
LLM_CHOICES = ("openai-compatible", "anthropic", "claude-code", "none")
EMBED_CHOICES = ("openai-compatible", "none")

_ENDPOINT = "openai-compatible"
_NONE = "none"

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
    # For `--llm claude-code` only: what the `claude` command said about its sign-in
    # (a `kb_core.ingest.claude_cli_client.CliLogin`, which holds no credential).
    login: Any = None

    @property
    def routed(self) -> bool:
        """Whether a routing file is written: for any choice but none and none."""
        return (self.llm, self.embed) != (_NONE, _NONE)

    @property
    def passes(self) -> bool:
        """`[enrichment] llm_passes`: on for a choice that runs the passes, unless it
        runs them on the `claude` command and that command is not signed in. Nothing is
        switched on that would fail at the first note."""
        llm = _LLM[self.llm]()
        if llm.login and not (self.login is not None and self.login.signed_in):
            return False
        return llm.passes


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
    if target.exists() and not args.force:
        raise _Refusal(f"{_shown(target, cwd)} already exists; nothing was written "
                       "(--force replaces it)")

    try:
        answers = _answers(args, ask)
    except KeyboardInterrupt:
        raise _Refusal("interrupted; nothing was written") from None
    answers = _claude_login(answers, env)
    if answers.routed and routing.exists() and not args.force:
        raise _Refusal(f"{_shown(routing, cwd)} already exists; nothing was written "
                       "(--force replaces it)")

    config_text = render_config(answers)
    routing_text = render_routing_file(answers)
    try:
        scratch = Path(tempfile.mkdtemp(prefix=".kb-init-", dir=target.parent))
    except OSError as exc:
        raise _Refusal(f"cannot write in {_shown(target.parent, cwd)} "
                       f"({exc.strerror or type(exc).__name__}); nothing was written") from None
    try:
        (scratch / _CONFIG_NAME).write_text(config_text, encoding="utf-8")
        if routing_text is not None:
            (scratch / _ROUTING_NAME).write_text(routing_text, encoding="utf-8")
        try:
            embedder = _validate(scratch, answers)
        except _Refusal as exc:
            # The loaders name the file they read, which is the copy being checked.
            raise _Refusal(str(exc).replace(str(scratch), str(target.parent))) from None
        verified, note = _probe(embedder, answers, env)
        if routing_text is not None:
            (scratch / _ROUTING_NAME).replace(routing)
        (scratch / _CONFIG_NAME).replace(target)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    if note is not None:
        print(f"kb init: note: {note}", file=sys.stderr, flush=True)
    for line in _closing(answers, target, routing, env, cwd, verified=verified,
                         stale_routing=not answers.routed and routing.exists()):
        print(line)
    return 0


# ---- the answers ----------------------------------------------------------------------------

def _answers(args: argparse.Namespace, ask: Ask | None) -> _Answers:
    """The answers, from the options and, at a terminal, from questions for the rest.

    An option that belongs to a choice that was not made is a usage error: it would
    otherwise be dropped without a word. A width other than the columns' is refused here,
    before the endpoint's details are asked for."""
    database_env = _name("--database-url-env", args.database_url_env, ask,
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

    for flag, value, wanted, belongs in (
            ("--url", args.url, by_llm or by_embed,
             f"describes the OpenAI-compatible endpoint, and neither --llm nor --embed is "
             f"{_ENDPOINT}"),
            ("--key-env", args.key_env, by_llm or by_embed,
             f"names the key of the OpenAI-compatible endpoint, and neither --llm nor "
             f"--embed is {_ENDPOINT} (the Anthropic API's key is always read from "
             "ANTHROPIC_API_KEY, and the claude command has no key to name: it uses its "
             "own sign-in)"),
            ("--llm-model", args.llm_model, by_llm,
             f"belongs to --llm {_ENDPOINT} (the Anthropic API and the claude command run "
             "each pass on the model the engine's own routing names for it)"),
            ("--embed-model", args.embed_model, by_embed,
             f"belongs to --embed {_ENDPOINT}"),
            ("--embed-dimensions", args.embed_dimensions, by_embed,
             f"belongs to --embed {_ENDPOINT}")):
        if value is not None and not wanted:
            raise _Usage(f"{flag} {belongs}")
    _check_width(args.embed_dimensions)
    if not (by_llm or by_embed):
        return _Answers(database_env, llm, embed)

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


def _claude_login(answers: _Answers, env: Mapping[str, str]) -> _Answers:
    """`answers` with what the `claude` command says about its sign-in, when the choice
    is the one that runs on it; `answers` itself for every other choice, and then the
    command is not run.

    The command is found and asked with `env` (`cli_login_status`): `claude auth status`,
    within five seconds, with the API-key variables left out as a completion leaves them
    out. Nothing it holds is a credential or an address."""
    if not _LLM[answers.llm]().login:
        return answers
    from dataclasses import replace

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
    """`value` as a TOML basic string. JSON's escapes are all TOML's, and with ASCII
    output every control and non-ASCII character is written as an escape; DEL is the one
    character JSON leaves alone and TOML does not allow bare."""
    return json.dumps(value, ensure_ascii=True).replace("\x7f", "\\u007f")


def _config_data(answers: _Answers) -> dict[str, Any]:
    """The tables of the `kb.toml`, as plain data: what the rendered file must parse to."""
    data: dict[str, Any] = {
        "database": {"url": {"env": answers.database_env}, "schema": "kb", "mode": "managed"},
        "embedding": {"enabled": _EMBED[answers.embed]().enabled},
        "enrichment": {"llm_passes": answers.passes},
    }
    if answers.routed:
        data["files"] = {"inference": _ROUTING_NAME}
    return data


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
    return "\n".join(lines)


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
            embed_model=answers.embed_model, passes_off=not answers.passes) + "\n"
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
    return block


def _validate(scratch: Path, answers: _Answers) -> Any:
    """Read the rendered files back and hold them to the loaders the services use.

    Each file must parse to exactly what was meant (so nothing an answer held can have
    changed the file's shape), the config must be one an engine opens with, and the
    routing file one a daemon starts with, routing every task where the choice sends it.
    The files are read alone, with an empty environment: what is checked is what was
    written. Returns the embedder's config when an embedding endpoint was written, else
    None. Raises `_Refusal`."""
    from kb_core.config import ConfigError, load_config
    from kb_core.config.cli import check_loaded

    bug = "; nothing was written (this is a fault in kb init, not in what you gave it)"
    config_path = scratch / _CONFIG_NAME
    if tomllib.loads(config_path.read_text(encoding="utf-8")) != _config_data(answers):
        raise _Refusal(f"the {_CONFIG_NAME} it rendered does not read back as it was meant{bug}")
    try:
        check_loaded(load_config(config_path, env={}))
    except ConfigError as exc:
        raise _Refusal(f"the {_CONFIG_NAME} it rendered is refused: {exc}; nothing was "
                       "written") from None
    if not answers.routed:
        return None

    from kb_core.inference_routing import (
        EMBED,
        TASKS,
        RoutingError,
        load_embedder_config,
        load_routing,
    )

    llm, embed = _LLM[answers.llm](), _EMBED[answers.embed]()
    routing_path = scratch / _ROUTING_NAME
    parsed = tomllib.loads(routing_path.read_text(encoding="utf-8"))
    if parsed.get("provider", {}).get(_ENDPOINT) != _routing_block(answers):
        raise _Refusal(f"the {_ROUTING_NAME} it rendered does not read back as it was "
                       f"meant{bug}")
    try:
        routes = load_routing({}, path=str(routing_path))
        embedder = load_embedder_config({}, path=str(routing_path))
    except RoutingError as exc:
        raise _Refusal(f"the {_ROUTING_NAME} it rendered is refused: {exc}; nothing was "
                       "written") from None
    for name, spec in TASKS.items():
        wanted = embed.embed if spec.kind == EMBED else llm.completion
        if routes[name].provider != wanted:
            raise _Refusal(f"the {_ROUTING_NAME} it rendered routes {name} elsewhere than "
                           f"was meant{bug}")
    return embedder if embed.endpoint else None


def _probe(embedder: Any, answers: _Answers, env: Mapping[str, str]) -> tuple[bool, str | None]:
    """Ask the embedding endpoint for one vector, when it can be asked.

    Returns whether a vector of the right width came back, and a note for an endpoint
    that was asked and gave none. Nothing is asked when no embedding endpoint is written,
    or when its key variable is not set now: the files name the variable, and `kb serve`
    asks at start. A rejection, and a vector of another width, raise `_Refusal`."""
    if embedder is None:
        return False, None
    if answers.key_env is not None and not (env.get(answers.key_env) or "").strip():
        return False, None

    from kb_core.inference_probe import embed_probe

    result = embed_probe(embedder, env)
    if result.refusal is not None:
        raise _Refusal(f"{result.refusal}; nothing was written (check --url, "
                       "--embed-model and the key)")
    if result.verified:
        return True, None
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


def _closing(answers: _Answers, target: Path, routing: Path, env: Mapping[str, str],
             cwd: Path, *, verified: bool, stale_routing: bool) -> list[str]:
    """The lines printed once the files are in place: what was written, which of the
    variables they name are not set now, whether the embedding model's width was
    verified, and the commands to run next."""
    from kb_core.inference_routing import EMBED_DIMENSIONS

    llm, embed = _LLM[answers.llm](), _EMBED[answers.embed]()
    lines = [f"wrote {_shown(target, cwd)}"]
    if answers.routed:
        lines.append(f"wrote {_shown(routing, cwd)}")
    elif stale_routing:
        lines.append(f"{_shown(routing, cwd)} was already there and is left as it is; "
                     f"this {_CONFIG_NAME} does not use it")
    if llm.endpoint and embed.endpoint:
        lines.append("the LLM passes and the embedder use the one endpoint: a routing file "
                     "names one OpenAI-compatible endpoint, with one address and one key")
    if llm.login:
        lines += _login_lines(answers)

    named = [(answers.database_env, "the database URL")]
    if answers.key_env is not None:
        named.append((answers.key_env, "the key of the OpenAI-compatible endpoint"))
    if llm.variable is not None:
        named.append(llm.variable)
    for name, holds in named:
        if not (env.get(name) or "").strip():
            lines.append(f"not set now: {name} ({holds}); set it where the kb commands run")

    if embed.endpoint and not verified:
        lines.append(
            f"not verified: the width of the vectors {answers.embed_model} returns. Every "
            f"vector column is {EMBED_DIMENSIONS} wide; kb serve verifies the model at "
            "start and refuses another width")

    option = ""
    other = (env.get("KB_CONFIG") or "").strip()
    if other and _resolved(Path(other), cwd) != _resolved(target, cwd):
        lines.append(f"KB_CONFIG names another file ({other}): the kb commands read that "
                     "one, not the file written here, unless --config is given")
        option = f" --config {shlex.quote(_shown(target, cwd))}"
    elif not other and _resolved(target, cwd) != _resolved(Path(_CONFIG_NAME), cwd):
        option = f" --config {shlex.quote(_shown(target, cwd))}"
    lines += ["next:", f"  kb config check{option}", f"  kb serve{option}"]
    return lines


def _login_lines(answers: _Answers) -> list[str]:
    """What is said about the Claude Code choice once the files are in place: what it is
    for, and either how the `claude` command is signed in or, when it is not, the two
    ways to sign in and the command that turns the passes on afterwards. No line holds a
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
        "  (or run kb init again with the same options and --force; that writes both "
        "files anew, so put back the [[source]] and [mcp] tables you added)",
    ]
    return lines


def _resolved(path: Path, cwd: Path) -> Path:
    return (path if path.is_absolute() else cwd / path).resolve()
