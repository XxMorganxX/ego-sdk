"""`python -m kb_core.config check|show`: ask what config a process would run with.

Both commands resolve the config exactly as a service does: the `kb.toml` named on the
command line, else the one `KB_CONFIG` names, else the legacy boot (`sources.toml` and the
environment). So they answer for the shell they are run in, and running one under a
service's environment answers for that service.

- **`check`** is the promise that a file which passes is a file the engine opens. It
  applies the same refusal the engine applies when it opens (`require_supported`), then
  takes every enabled source through the steps that come before construction: the
  connector imports, it is a pull or a push connector, and its options fit its own model.
  A refused value that no `kb.toml` wrote is named as the daemons name it, with the
  variable or the sources file that set it (`(set by KB_VAULT_LAYER)`).
  Nothing is constructed and nothing is connected to, so a check never touches a vault, an
  API or the database. It stops at the first problem, names the setting and exits 1.
  Because nothing is constructed, the promise reaches as far as a connector's `Options`
  model does. For the built-in connectors that is all the way: their models refuse
  everything their constructors refuse. A connector of your own can still refuse at
  construction a value its `Options` accepted, and `check` cannot see that.
  When the config sets a preference, `check` also runs the start-up path an engine runs
  with it (`kb_core.preferences.apply_preferences`): the categories are added to the
  policy the environment names, and a preference with nowhere to render in the prompts
  this install sends (an overlay, an inline pass prompt or a policy taxonomy took its
  place, or `[enrichment] llm_passes = false` leaves it no prompt at all) is refused, so a
  file that passes is one the engine builds its `KnowledgeBase` with.
- **`show`** prints the resolved values with where each came from. It says what was
  resolved, supported or not, and needs no connector to import to do it: it is how a file
  is read that `check` has just turned down. A preference is printed once something gives
  it a value, `enrichment.llm_passes` once it is false, `database.migrate` once it is
  `manual`, `telemetry.enabled` once it is true, and the `http` settings once
  `http.enabled` is true.
- **`show --prompts`** adds, after the values, the size of every system prompt as it is
  sent (with the reply schema sentence where the client appends one), the file each came
  from, and the prompt overlay files in use, which the preference limits do not reach.
  **`show --prompt NAME`** prints one of those prompts, exactly the text the engine
  resolves; it stands alone, without `--json` or `--prompts`. Both resolve everything
  before printing, so a preference the engine would refuse leaves stdout empty.

With no preference set, neither command reads a policy, enrichment or prompt file it did
not read before; only the two prompt flags do. Both print a note on stderr for a preference
that is valid but may not do what its owner expects (an added category of kind `event`, a
`prioritize` phrase the extraction prompt's fixed 0.3 band may already cover).

Neither prints a secret. A secret in the config is a reference and is shown as one
(`<secret:env NAME>`); the variable it names is never read here. That settles the engine's
own settings (the database URL, the receiver secret), which can hold nothing else.

A source's options are whatever the file wrote, and a credential can be typed into them by
mistake. `check` refuses one typed where the connector expects a secret, without repeating
it. `show` has to print the options of a file `check` has refused, or could not judge, so
it echoes an option only when something vouches for it: the
connector's own `Options` model declares the option and types no part of it as a `Secret`.
An option the model does type as a secret is shown as its reference, or as `<secret>` when
the file holds anything else. An option nothing vouches for (its connector does not
import, declares no options model, or does not declare that key) has its text shown as
`<hidden>`. To read the model `show` imports the connector, as `check` does, and
constructs nothing.

Results go to stdout. Errors and notices go to stderr, prefixed `kb config:`, so the output
of `show --json` is always one object and nothing else.
"""
from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import (
    Annotated,
    Any,
    ForwardRef,
    Literal,
    TypeVar,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import AliasChoices, BaseModel
from pydantic.fields import FieldInfo

from kb_core import logs
from kb_core.config.loader import LoadedConfig, load_config, require_supported, with_origin
from kb_core.config.models import ConfigError, EngineConfig, Secret
from kb_core.config.preferences import Preferences
# Already imported by the preference models, which validate categories against it.
from kb_core.policy import Policy, PolicyError

_T = TypeVar("_T")

# What every line on stderr starts with.
_PREFIX = "kb config"

# What the usage text calls the command when nobody says otherwise: how it is run from a
# checkout or an install that has no `kb` command.
_PROG = "python -m kb_core.config"

_LEGACY = "legacy boot (no kb.toml named)"

# How a config file spells the source list, which is also how provenance keys it.
_SOURCE_KEY = EngineConfig.model_fields["sources"].alias

# What is printed in place of an option's value. `_SECRET` stands for a literal where the
# connector's model types a secret, and is the text a literal `Secret` prints as;
# `_HIDDEN` stands for text that no model vouches for.
_SECRET = "<secret>"
_HIDDEN = "<hidden>"


# Provenance keys of the prompt preferences start with this.
_PREFERENCES = "preferences."

# The provenance key of the LLM-pass switch.
_LLM_PASSES = "enrichment.llm_passes"

# The provenance key of the setting that says who applies the migrations.
_MIGRATE = "database.migrate"

# The provenance key of the telemetry switch.
_TELEMETRY = "telemetry.enabled"

# Provenance keys of the HTTP API's settings start with this.
_HTTP = "http."


def shown_leaves(loaded: LoadedConfig) -> list[str]:
    """The leaves `show` prints, in model order: every leaf the loader recorded
    provenance for, except a preference that nothing set, the LLM-pass switch while it
    is on, the migrate setting while it is `auto`, the telemetry switch while it is
    off and every setting of the HTTP API while that listener is off.

    A preference is printed as an ordinary leaf once a file, a variable or code gives it a
    value. One that is still its default is left out, so an install that sets none prints
    exactly what it printed before preferences existed. The switch is printed only when it
    is off: an install with no `kb.toml`, whose passes are on, prints what it printed
    before the key existed, and so does a file that writes `true`. A file that leaves the
    key out has the passes off, and its line says so. The migrate setting
    follows the same rule: it is printed only when it is `manual`, so an install that
    leaves it out, or writes `auto`, prints what it printed before the key existed. So
    does the telemetry switch: it is printed only when it is on. The `http` section is
    printed, whole, only when `http.enabled` is true: the listener is off unless a config
    switches it on, and an install that leaves it off prints what it printed before the
    section existed.
    `LoadedConfig.provenance` still carries every leaf."""
    passes_on = loaded.config.enrichment.llm_passes
    migrate_auto = loaded.config.database.migrate == "auto"
    telemetry_off = not loaded.config.telemetry.enabled
    http_off = not loaded.config.http.enabled
    return [leaf for leaf, origin in loaded.provenance.items()
            if not (leaf.startswith(_PREFERENCES) and origin == "default")
            and not (leaf == _LLM_PASSES and passes_on)
            and not (leaf == _MIGRATE and migrate_auto)
            and not (leaf == _TELEMETRY and telemetry_off)
            and not (leaf.startswith(_HTTP) and http_off)]


def describe(loaded: LoadedConfig) -> list[tuple[str, object, str]]:
    """Every shown leaf of a resolved config as `(leaf, value, provenance)`, in model
    order.

    The leaves are those of `shown_leaves`: each setting of each section, each preference
    that was given a value, and for each source its settings and one entry per option
    (`source.<name>.options.<key>`).

    A value is plain data, ready for `json.dumps`, in the spelling a config file uses: a
    secret is its redacted string, a source's `every` is `"tick"` or a duration such as
    `"5m"`, and a connector given as a class is `"module:qualname"`.

    No value is a secret, whatever the config was given. A section cannot hold one. An
    option can, so it is given as it was written only when its connector's `Options`
    model declares it and types no part of it as a `Secret`:

    - An option the model types as a secret keeps its references (`{ env = "NAME" }`, or
      a `Secret`'s redaction) and has everything else replaced by `<secret>`.
    - An option nothing vouches for keeps its references, numbers and booleans and has
      its text replaced by `<hidden>`. That is every option of a connector that does not
      import or declares no options model, and any key a model does not declare: a
      credential under a mistyped key is still a credential.

    Each connector whose source has options is imported to read its model, which runs the
    connector's module. Nothing is constructed, and a connector that fails to import is
    not an error here."""
    # The models' own serialisers do the spelling, so this and a dump of the config agree.
    # Python mode, not JSON mode: an option may hold a value JSON mode would refuse, and
    # `_plain` has an answer for it.
    values = loaded.config.model_dump(by_alias=True)
    sources = {source["name"]: source for source in values[_SOURCE_KEY]}
    # Only where there is an option to decide about: a source without options is shown in
    # full without its connector being imported.
    declared = {spec.name: _declared_options(spec.connector)
                for spec in loaded.config.sources if spec.options}
    return [(leaf, _value(values, sources, declared, leaf), loaded.provenance[leaf])
            for leaf in shown_leaves(loaded)]


def _value(values: Mapping[str, Any], sources: Mapping[str, Mapping[str, Any]],
           declared: Mapping[str, Mapping[str, bool]], leaf: str) -> Any:
    """The value at a provenance key, as plain data. A source's name cannot hold a dot and
    neither can a setting's, but an option key can, so an option is everything after
    `options.`."""
    head, _, rest = leaf.partition(".")
    if head == _SOURCE_KEY:
        name, _, setting = rest.partition(".")
        if setting.startswith("options."):
            key = setting.removeprefix("options.")
            return _option(sources[name]["options"][key], declared[name].get(key))
        return _plain(sources[name][setting])
    node: Any = values
    for key in leaf.split("."):
        node = node[key]
    return _plain(node)


# ---- which options may be shown ---------------------------------------------------------

def _declared_options(connector: str | type) -> dict[str, bool]:
    """The option keys a connector's `Options` model declares, each with whether the model
    types a secret anywhere in that option. Empty when there is no model to ask: the
    connector does not import, or declares none.

    A key is listed under every spelling the model could take it by (the field's name and
    its aliases), whichever of them this model does take: listing one too many only
    decides how a key that `check` refuses is shown."""
    # Imported here, not at the top: the source builder brings the ingest machinery with
    # it, and a config with no source options never needs either.
    from kb_core.ingest.sources import resolve_connector

    try:
        cls = resolve_connector(connector, field=_SOURCE_KEY)
    except ConfigError:
        # `check` is the command that reports this. Here it only means that nothing can
        # say which of the source's options is a credential.
        return {}
    model = getattr(cls, "Options", None)
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        return {}
    declared: dict[str, bool] = {}
    for name, info in model.model_fields.items():
        secret = _types_a_secret(info.annotation, set())
        for key in _spellings(name, info):
            # Two fields that share a spelling: a secret if either is.
            declared[key] = declared.get(key, False) or secret
    return declared


def _spellings(name: str, info: FieldInfo) -> Iterator[str]:
    """The keys an options table could give this field under."""
    yield name
    for alias in (info.alias, info.validation_alias):
        if isinstance(alias, str):
            yield alias
        elif isinstance(alias, AliasChoices):
            yield from (choice for choice in alias.choices if isinstance(choice, str))


def _types_a_secret(annotation: Any, seen: set[type]) -> bool:
    """Whether a value of this type can hold a `Secret`: the type is one, or is built from
    one (`Secret | None`, `list[Secret]`), or is a model, dataclass or typed dict with
    such a field at any depth. A type that cannot be read counts as one that can, because
    the answer decides whether a value is echoed."""
    if isinstance(annotation, (str, ForwardRef)):
        return True                                 # a reference nobody resolved
    if isinstance(annotation, type):
        if issubclass(annotation, Secret):
            return True
        if annotation in seen:                      # a model that contains itself
            return False
        seen.add(annotation)
        if issubclass(annotation, BaseModel):
            return any(_types_a_secret(info.annotation, seen)
                       for info in annotation.model_fields.values())
        if dataclasses.is_dataclass(annotation) or is_typeddict(annotation):
            try:
                hints = get_type_hints(annotation)
            except Exception:
                return True
            return any(_types_a_secret(hint, seen) for hint in hints.values())
    origin = get_origin(annotation)
    if origin is Literal:
        return False                                # its arguments are values, not types
    if origin is Annotated:
        return _types_a_secret(get_args(annotation)[0], seen)   # the rest is metadata
    return any(_types_a_secret(argument, seen) for argument in get_args(annotation))


def _option(value: Any, secret: bool | None) -> Any:
    """One option's value as it may be shown. `secret` is what the connector's model says
    of the option: `False`, it holds no secret; `True`, it can; `None`, the model does not
    declare it or there is no model."""
    if secret is False:
        return _plain(value)
    return _withheld(value, _SECRET if secret else _HIDDEN)


def _withheld(value: Any, marker: str) -> Any:
    """`value` with `marker` in place of everything that could be a credential.

    A reference stays, at any depth: it is the name of a variable, which is what a config
    is meant to hold and to show. Under a type that holds a secret nothing else is
    legitimate, so everything else goes. Where nothing is known about the option, a number
    or a boolean stays too: a page size or a switch says a good deal about a source, and
    is not what a pasted token looks like. Keys stay in both cases; they name settings."""
    if value is None:
        return None
    if isinstance(value, Secret):
        return str(value)
    if isinstance(value, Mapping):
        if _is_reference(value):
            return {"env": value["env"]}
        return {str(key): _withheld(item, marker) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_withheld(item, marker) for item in value]
    if marker == _HIDDEN and isinstance(value, (bool, int, float)):
        return _plain(value)
    return marker


def _is_reference(value: Mapping) -> bool:
    """Whether a table is a secret reference as a config file writes one,
    `{ env = "NAME" }`: the one form `Secret` accepts from a file."""
    return set(value) == {"env"} and isinstance(value["env"], str) and bool(value["env"])


def _plain(value: Any) -> Any:
    """`value` as something `json.dumps` writes as valid JSON.

    Only an option can need more than a copy: the sections hold strings, numbers and
    booleans, and the preferences' lists (tuples, turned into lists here) hold only
    strings and tables of strings. An
    option is whatever the file or the caller put there, which may be a date, a number
    that is not finite (TOML has `nan` and `inf`; JSON has neither) or, from Python, an
    object. Each of those is shown as its text, and a `Secret`'s text is its redaction.

    This echoes what it is given, so an option reaches it only through `_option`."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)


def check_loaded(loaded: LoadedConfig) -> None:
    """Raise `ConfigError` for the first thing that would stop an engine opening with this
    config or building its sources.

    Public because a command that starts the engine's services applies it before it starts
    any of them: what `check` refuses is what would otherwise be a service restarting in a
    loop."""
    # Imported here, not at the top: the source builder brings the ingest machinery with
    # it, and showing a config with no source options has no use for either.
    from kb_core.ingest.sources import connector_mode, resolve_connector, validate_options

    require_supported(loaded.config)
    for spec in loaded.config.sources:
        if not spec.enabled:
            # A disabled source is never built, so its connector need not even be
            # installed on this machine.
            continue
        field = f"{_SOURCE_KEY}.{spec.name}"
        connector = resolve_connector(spec.connector, field=field)
        connector_mode(connector, field=field)
        validate_options(connector, spec.options, field=field)


# What the policy loader prints when no policy file is found. These commands say what is
# resolved on stdout; the line would only repeat, on stderr, what `show` already prints.
_SHIPPED_POLICY_LINE = "policy: shipped defaults (no policy.toml)\n"


def _without_policy_line(run: Callable[[], _T]) -> _T:
    """Run `run` with the policy loader's "shipped defaults" line held back. Everything
    else written to stderr on the way is passed on, in order, also when `run` raises."""
    buffer = io.StringIO()
    try:
        with redirect_stderr(buffer):
            return run()
    finally:
        text = buffer.getvalue().replace(_SHIPPED_POLICY_LINE, "")
        if text:
            sys.stderr.write(text)


def _has_preferences(loaded: LoadedConfig) -> bool:
    """Whether the config sets any preference. Compared with the model's own default, so
    an install that sets none imports nothing of the engine's preference code."""
    return loaded.config.preferences != Preferences()


def check_preferences_loaded(loaded: LoadedConfig,
                             env: Mapping[str, str] | None = None) -> Policy | None:
    """Run the start-up path of a config's preferences, as an engine opened with this
    config runs it when it builds its `KnowledgeBase`, and return the policy it would run
    with (the shipped categories and the install's own).

    `None`, having read and imported nothing, when the config sets no preference: an
    install without preferences is checked exactly as before. Otherwise the policy and
    prompts are those of the environment as the config sees it (`engine_env` over `env`,
    the process environment when omitted). Raises `PolicyError` (a `PreferenceError` for a
    preference with nowhere to render) for what an engine would refuse.

    Public because `kb serve` applies it before it starts any service."""
    if not _has_preferences(loaded):
        return None
    # Imported here, not at the top: an install without preferences never needs them, and
    # the start-up path is looked up through its module so that a test can replace it.
    from kb_core import preferences as engine_preferences
    from kb_core.engine import engine_env

    env = os.environ if env is None else env
    view = engine_env(loaded.config, env)
    source = None if loaded.path is None else str(loaded.path)
    # Named only when off, so a config that leaves the passes on is checked by the very
    # call it always was.
    switch = {} if loaded.config.enrichment.llm_passes else {"llm_passes": False}
    with _policy_blamed_on_config(loaded, env):
        return _without_policy_line(lambda: engine_preferences.apply_preferences(
            view, loaded.config.preferences, source=source, **switch))


@contextmanager
def _policy_blamed_on_config(loaded: LoadedConfig, env: Mapping[str, str]) -> Iterator[None]:
    """Let a `PolicyError` raised inside through, worded as the engine words it: a policy
    file that `[files] policy` named is reported as named there, not by the variable the
    engine's view of the environment carries it in (`kb_core.engine.policy_error_for`)."""
    from kb_core.engine import policy_error_for

    try:
        yield
    except PolicyError as exc:
        blamed = policy_error_for(exc, loaded.config, env, loaded.path)
        if blamed is exc:
            raise
        raise blamed from None


def _notices(loaded: LoadedConfig) -> tuple[str, ...]:
    """The loader's notices and, when a preference is set, the notes about preferences."""
    if not _has_preferences(loaded):
        return loaded.notices
    from kb_core.preferences import preference_notices

    return (*loaded.notices, *preference_notices(loaded.config.preferences))


@dataclasses.dataclass(frozen=True)
class _Prompts:
    """What `show --prompts` and `show --prompt` print, resolved before anything is."""

    prompts: Mapping[str, Any]          # name -> kb_core.preferences.EffectivePrompt
    overlays: tuple[tuple[str, str], ...]  # (file name, path) per overlay file in use


def _resolve_prompts(loaded: LoadedConfig) -> _Prompts:
    """Every system prompt this config's install sends, and the overlay files in use.

    With a preference set, the policy is the one `check` approves, so a refused preference
    is refused here too; with none, the policy the environment names. The prompt directory
    is the one beside the enrichment file, as the engine finds it.

    With `[enrichment] llm_passes = false` the install sends no prompt and reads neither
    the enrichment file nor a prompt, so there is nothing to resolve: asking for the
    prompts is refused in one line, before any of those files is opened."""
    if not loaded.config.enrichment.llm_passes:
        raise ConfigError("enrichment.llm_passes",
                          "is false, so this install sends no prompt and there is none to show")
    from kb_core.engine import engine_env
    from kb_core.policy import load_policy
    from kb_core.preferences import effective_prompts
    from kb_core.prompts import PromptResolver, prompts_base_dir

    view = engine_env(loaded.config, os.environ)
    policy = check_preferences_loaded(loaded)
    if policy is None:
        with _policy_blamed_on_config(loaded, os.environ):
            policy = _without_policy_line(lambda: load_policy(view))
    prompts_dir = prompts_base_dir(view)
    prompts = effective_prompts(view, policy, loaded.config.preferences,
                                prompts_dir=prompts_dir)
    resolver = PromptResolver(policy, prompts_dir)
    # Every listed name is a file in the overlay directory, by construction; it is not
    # routed through `path_for`, which refuses a name that is no prompt name (a stray
    # copy with a space in it) although the engine runs fine beside such a file.
    overlays = tuple((name, str(Path(policy.prompts.overlay_dir or "") / name))
                     for name in resolver.overlays())
    return _Prompts(prompts, overlays)


def _show(loaded: LoadedConfig, *, as_json: bool, prompts: _Prompts | None = None) -> str:
    # `describe` imports connectors, and a module is free to print while it loads. Stdout
    # is this command's result (one JSON object, for `--json`), so whatever is written to
    # it on the way goes to stderr, where the notices are.
    with redirect_stdout(sys.stderr):
        rows = describe(loaded)
    if as_json:
        body: dict[str, Any] = {
            "path": None if loaded.path is None else str(loaded.path),
            "legacy": loaded.legacy,
            "notices": list(_notices(loaded)),
            "values": {leaf: {"value": value, "source": origin} for leaf, value, origin in rows},
        }
        if prompts is not None:
            body["prompts"] = {name: {"chars": _sent_size(prompt), "origin": prompt.origin}
                               for name, prompt in prompts.prompts.items()}
            body["overlays"] = [name for name, _ in prompts.overlays]
        return json.dumps(body, indent=2)
    header = f"# {_LEGACY}" if loaded.path is None else f"# kb.toml: {loaded.path}"
    lines = [header, *(f"{leaf} = {json.dumps(value)}  [{origin}]"
                       for leaf, value, origin in rows)]
    if prompts is not None:
        lines.append("# system prompts as sent (characters, with the reply schema where one "
                     "is appended)")
        lines += [f"prompt.{name} = {_sent_size(prompt)}  [{prompt.origin}]"
                  for name, prompt in prompts.prompts.items()]
        if prompts.overlays:
            lines.append("# overlays (outside the preference limits)")
            lines += [f"overlay.{name} = {json.dumps(path)}" for name, path in prompts.overlays]
        else:
            lines.append("# overlays: none")
    return "\n".join(lines)


def _sent_size(prompt: Any) -> int:
    """The characters of a system prompt as the call sends it, schema sentence included
    where the client appends one: the same function builds both."""
    from kb_core.ingest.claude_cli_client import system_with_schema

    return len(system_with_schema(prompt.system, prompt.schema))


def _parser(prog: str = _PROG) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Check or print the engine config this environment resolves to.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="{check,show}")
    path_help = ("the kb.toml to read; without it, the file KB_CONFIG names, and without "
                 "that the legacy boot (sources.toml and the environment)")
    check = commands.add_parser(
        "check", help="validate the config and its enabled sources; exit 1 on the first error",
        description="Validate the config and every enabled source, constructing nothing.")
    check.add_argument("path", nargs="?", help=path_help)
    show = commands.add_parser(
        "show", help="print the resolved values and where each came from",
        description="Print the resolved values and where each came from: a preference "
                    "once something sets it, enrichment.llm_passes when it is false, "
                    "database.migrate when it is manual, telemetry.enabled when it "
                    "is true and the http settings when http.enabled is true. A secret is "
                    "shown as its reference. A source option is shown as written when "
                    "its connector's Options model declares it and does not type it as "
                    "a secret; otherwise its text is shown as <secret> or <hidden>.")
    show.add_argument("path", nargs="?", help=path_help)
    show.add_argument("--json", action="store_true", dest="as_json",
                      help="print one JSON object instead of one line per value")
    show.add_argument("--prompts", action="store_true",
                      help="also print the size of each system prompt as it is sent and the "
                           "prompt overlay files in use")
    show.add_argument("--prompt", metavar="NAME", default=None,
                      help="print only the system prompt NAME, exactly as it is sent; not "
                           "with --json or --prompts")
    show.set_defaults(parser=show)
    return parser


def main(argv: list[str] | None = None, *, prog: str = _PROG) -> int:
    """Run `check` or `show`. Returns 0, or 1 after printing the one thing that is wrong.

    `prog` is the name the usage text gives the command. Another command that runs this
    one under its own name passes it, so the help its operator reads names what they
    typed."""
    logs.configure_entry_point()
    args = _parser(prog).parse_args(argv)
    one_prompt = getattr(args, "prompt", None)
    if one_prompt is not None and (args.as_json or args.prompts):
        # Checked here, not by argparse: one option cannot be in two exclusive groups, and
        # `--json --prompts` together is a legal request.
        args.parser.error("--prompt prints one prompt as text; it cannot be combined with "
                          "--json or --prompts")
    try:
        loaded = load_config(args.path)
        # Before anything else is said: a notice is about an input that was set and
        # ignored, which is often the explanation for the error that follows it.
        for notice in _notices(loaded):
            print(f"{_PREFIX}: note: {notice}", file=sys.stderr)
        if args.command == "check":
            try:
                check_loaded(loaded)
            except ConfigError as exc:
                # Named as the daemons name it: a value the operator did not write in a
                # kb.toml says which variable or sources file set it.
                raise with_origin(exc, loaded.provenance, loaded.path) from None
            check_preferences_loaded(loaded)
            print(f"ok: {_LEGACY if loaded.path is None else loaded.path}")
        elif one_prompt is not None:
            # Resolved in full before anything is printed: a refusal leaves stdout empty.
            prompts = _resolve_prompts(loaded).prompts
            if one_prompt not in prompts:
                print(f"{_PREFIX}: unknown prompt {one_prompt!r}; the prompts are "
                      f"{', '.join(prompts)}", file=sys.stderr)
                return 1
            print(prompts[one_prompt].system)
        else:
            prompts = _resolve_prompts(loaded) if args.prompts else None
            print(_show(loaded, as_json=args.as_json, prompts=prompts))
    except (ConfigError, PolicyError) as exc:
        # One line, the setting first. A `ConfigError` is built without the value it
        # rejects, so this is safe to print wherever the command's output ends up. A
        # `PolicyError` names a file and a setting, never a credential.
        print(f"{_PREFIX}: {exc}", file=sys.stderr)
        return 1
    return 0
