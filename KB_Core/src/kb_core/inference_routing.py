"""Single source of truth for which model tier serves each inference task.

The registration table is TASKS (static, so ANY process can validate the whole config);
the routing itself lives in `inference.toml` (path: KB_INFERENCE_ROUTING env, else
./inference.toml, else the copy shipped with the engine — the order kb_core.defaults.locate
gives, the same one enrichment.toml follows). The file must be COMPLETE:
every task here has a [task.<name>] block, every block names a task registered here, and
unknown keys are errors. Routing env vars (KB_INFERENCE_PROVIDER, KB_CONCEPT_LABEL_*,
KB_ANTHROPIC_MODEL, KB_CLAUDE_CLI_MODEL) are retired — set ones draw a startup warning.

A task has a kind, and a provider serves one kind or both. `embed` routes only to a
provider that embeds: `local`, or a remote `openai-compatible` endpoint. A completion task
routes to any provider: `local` and `openai-compatible` serve both kinds, and
`claude-cli`, `anthropic` and `agent` serve completions only. No provider can only embed
(`openai-compatible` could, until it gained a completion client).

`[provider.openai-compatible]` is one block for both kinds: one `url` and one `api_key`
reference, shared. Its embedder's settings are read through one object, EmbedderConfig
(load_embedder_config), and built in one place, build_embedding_client; the address and
the key are read through OpenAIEndpoint (load_openai_endpoint), and a completion client
for it is built in one place, build_completion_client. A file names one such endpoint.

render_routing writes the text of a complete routing file for the few arrangements an
install is offered, so the file's format has one owner.

**Token counts and the daily ceiling.** `InferenceRouter` gives every client it builds
the place its replies' token counts are recorded (`usage_sink`, see
`kb_core.llm_usage`): the `usage=` it was constructed with, else the database behind its
`pool=`, else nowhere. `daily_tokens = N` in a `[provider.<name>]` block is a ceiling on
the tokens that provider reports in one UTC calendar day; reaching it pauses the
provider until the next 00:00 UTC (load_token_budgets). It is absent by default and is
refused for `local` and `agent`, which report no tokens. `count_tokens = true` in
`[provider.claude-cli]` runs the routed `claude -p` calls with `--output-format json`,
the only mode in which that command reports tokens; `daily_tokens` there implies it
(counts_cli_tokens). Without either the command runs in text mode, as it always did, and
its calls are recorded with their tokens unknown.

Adding an inference task = one TASKS row + one [task.<name>] block + a row in
docs/llm-inference-map.md, all in the same change.
"""

import hashlib
import json
import logging
import math
import os
import re
import tomllib
import urllib.parse
from dataclasses import dataclass

from kb_core import defaults as _defaults
from kb_core import llm_usage
from kb_core.config import Secret
from kb_core.defaults import locate
from kb_core.embedding import (QUERY_INSTRUCTION, QUERY_INSTRUCTION_VERSION,
                               ConfidenceThresholds, EmbeddingIdentity)
from kb_core.inference_limits import ProviderLimiter, budget_key
from kb_core.ingest.inference import (LOCAL_INFERENCE_URL, EmbeddingClient,
                                      HTTPInferenceClient, InferenceClient,
                                      build_inference_client)
from kb_core.ingest.openai_completion import (REMOTE_COMPLETION_TIMEOUT,
                                              OpenAICompatibleCompletionClient)
from kb_core.ingest.openai_embeddings import OpenAICompatibleEmbeddingClient

_log = logging.getLogger(__name__)

COMPLETION = "completion"
EMBED = "embed"


@dataclass(frozen=True)
class TaskSpec:
    kind: str = COMPLETION


TASKS: "dict[str, TaskSpec]" = {
    "entity_gate":      TaskSpec(),
    "discover_classes": TaskSpec(),
    "classify_memory":  TaskSpec(),
    "extract_entities": TaskSpec(),
    "doc_kind":         TaskSpec(),
    "describe_entity":  TaskSpec(),
    "merge_judge":      TaskSpec(),
    "meaning_gate":     TaskSpec(),   # also the kb-denoise-instances backfill judge
    "concept_label":    TaskSpec(),
    "curate_parse":     TaskSpec(),
    # The embedder is chosen once per database: the database records which one made its
    # vectors (nodes, chunks, entities, concepts) and any other is refused there, because
    # vectors from two embedders cannot be compared.
    "embed":            TaskSpec(kind=EMBED),
}

_OPENAI = "openai-compatible"
_PROVIDERS = ("local", "claude-cli", "claude-p", "anthropic", "agent", _OPENAI)
# The kind rule's two lists. The providers in the first serve `embed`; a provider in the
# second would serve nothing else. Both in the first also complete, so the second is
# empty: it named `openai-compatible` until that provider gained a completion client, and
# it stays so that a provider which can only embed has one place to be declared.
EMBED_PROVIDERS = ("local", _OPENAI)
EMBED_ONLY_PROVIDERS: "tuple[str, ...]" = ()
# The width of every vector column. A database stores no other, so a provider is asked for
# this width and a reply of any other is refused.
EMBED_DIMENSIONS = 1024
_CLAUDE_CLI = ("claude-cli", "claude-p")
# Tiers build_inference_client forwards a per-task `timeout` to. `agent` takes one too:
# it is how long a caller waits for the tenant's machine before pausing the provider.
_TIMEOUT_PROVIDERS = _CLAUDE_CLI + ("agent",)
_TASK_KEYS = {"provider", "model", "timeout", "effort"}
# `claude -p --effort` levels. How much the model reasons before answering: the largest
# single lever on a call's output tokens, and on extraction recall.
_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_PROVIDER_KEYS = {"model", "concurrency", "timeout", "daily_tokens", "count_tokens"}
# The providers that report no token count for a reply, so a ceiling in tokens could
# never be reached on them: `daily_tokens` is refused there.
_NO_USAGE_PROVIDERS = ("local", "agent")
# [provider.openai-compatible] has its own keys. `url` is always required. `model` (the
# embedding model) and `dimensions` are required when [task.embed] routes to the provider
# and optional otherwise; `completion_model` is the default model of the completion tasks
# routed to it. `concurrency` and `timeout` are not among the keys on purpose: the block is
# shared with the embedder, which the concurrency gate cannot wrap (it forwards
# completions only), and a completion's time limit is KB_INFERENCE_TIMEOUT. `daily_tokens`
# is the block's one ceiling, for its completions and its embeddings together: they are
# one endpoint and one bill.
_OPENAI_EMBED_REQUIRED = ("model", "dimensions")
_OPENAI_PROVIDER_KEYS = {
    "url", "api_key", "completion_model", *_OPENAI_EMBED_REQUIRED,
    "query_instruction", "confidence_strong", "confidence_weak", "send_dimensions",
    "daily_tokens"}
# What `api_key = { env = "NAME" }` may name: the form of an environment variable's name.
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RETIRED_ENV = ("KB_INFERENCE_PROVIDER", "KB_CONCEPT_LABEL_PROVIDER",
                "KB_CONCEPT_LABEL_MODEL", "KB_ANTHROPIC_MODEL", "KB_CLAUDE_CLI_MODEL")


class RoutingError(RuntimeError):
    """inference.toml is missing, incomplete, or inconsistent with TASKS."""


@dataclass(frozen=True)
class TaskRoute:
    provider: str
    model: "str | None" = None
    timeout: "float | None" = None
    effort: "str | None" = None


@dataclass(frozen=True)
class EmbedderConfig:
    """Everything that is configured about the embedder, for either provider.

    The query instruction and the confidence thresholds are here, beside the model,
    because they are properties of the model: the instruction is the form that model
    wants a query in, and the thresholds were measured on its similarity scores. So an
    embedder that is not the local one never inherits the local model's numbers.

    Safe to print: `api_key` is a reference to an environment variable, never its value.
    """

    provider: str                                   # "local" | "openai-compatible"
    model: "str | None"                             # None for local: the server reports it
    dimensions: int                                 # always 1024
    query_instruction: str                          # holds {q}; "" embeds the bare query
    query_instruction_version: "str | None"         # the trace marker; None for a bare query
    thresholds: "ConfidenceThresholds | None"       # None = uncalibrated
    url: "str | None" = None                        # remote only
    api_key: "Secret | None" = None                 # remote only: a reference, never the value
    send_dimensions: bool = True

    def instruct(self, q: str) -> "str | None":
        """The text to embed for the search query `q`: the instruction with the query in
        it, the query itself when there is no instruction, and None for a blank query (an
        instructed blank would embed the instruction alone and match real rows)."""
        if not q or not q.strip():
            return None
        if not self.query_instruction:
            return q
        return self.query_instruction.format(q=q)

    def identity(self, reported: "str | None") -> "EmbeddingIdentity | None":
        """What a database records about this embedder, or None while that is not yet
        known. The configured model when the config names one (an endpoint may echo an
        alias that changes); otherwise `reported`, the name a client learned from a reply."""
        model = self.model or reported
        if not model:
            return None
        return EmbeddingIdentity(self.provider, model, EMBED_DIMENSIONS, self.query_instruction)


@dataclass(frozen=True)
class OpenAIEndpoint:
    """What the completion tasks and the embedder routed to `[provider.openai-compatible]`
    share: the address, the key, and the completion tasks' default model.

    Safe to print: `api_key` is a reference to an environment variable, never its value.
    """

    url: str
    api_key: "Secret | None" = None                 # a reference, never the value
    completion_model: "str | None" = None           # a task's own `model` beats it


@dataclass(frozen=True)
class _OpenAIBlock:
    """A validated [provider.openai-compatible] block. `embedder` holds the keyword
    arguments of its EmbedderConfig when [task.embed] routes to it, and is None otherwise:
    a block that only completes need not name an embedding model."""

    endpoint: OpenAIEndpoint
    embedder: "dict | None" = None
    daily_tokens: "int | None" = None


@dataclass(frozen=True)
class _Spend:
    """What the provider blocks say about counting and capping tokens, folded by budget
    (`claude-p` is `claude-cli`): the daily ceiling of each provider that has one, and
    whether the routed `claude -p` calls ask for the JSON result that reports tokens."""

    budgets: "dict[str, int]"
    count_cli: bool


def _daily_tokens(block: dict, where: str) -> "int | None":
    """A block's `daily_tokens`, validated; None when the block has none."""
    if "daily_tokens" not in block:
        return None
    value = block["daily_tokens"]
    # type(), not isinstance: `daily_tokens = true` is an int to Python and is no count.
    if type(value) is not int or value < 1:
        raise RoutingError(f"{where}: daily_tokens must be an integer >= 1, the tokens "
                           f"this provider may report in one UTC day (got {value!r})")
    return value


def _instruction_version(instruction: str) -> "str | None":
    """The marker a search trace carries for a query vector made with `instruction`. It
    names the instruction, whichever provider embedded with it: the local model's
    instruction keeps the marker traces already hold, no instruction leaves no marker (a
    bare vector, as before there were instructions), and any other gets a marker derived
    from its text, so two different instructions are never taken for one."""
    if not instruction:
        return None
    if instruction == QUERY_INSTRUCTION:
        return QUERY_INSTRUCTION_VERSION
    return "custom-" + hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:12]


def _read_toml(env: dict, path: "str | None") -> "tuple[dict, str]":
    """Load the routing file, returning (parsed, resolved_path).

    The file is found in this order: `path` when given; KB_INFERENCE_ROUTING when it is
    set (a missing file there is an error, never a reason to load another one);
    ./inference.toml; the copy packaged in an installed wheel; the copy at the root of a
    checkout. So a process started from any working directory finds the shipped routing."""
    path = locate("inference.toml", env, "KB_INFERENCE_ROUTING", explicit=path)
    try:
        with open(path, "rb") as f:
            return tomllib.load(f), path
    except FileNotFoundError:
        # A relative path is read against the working directory, which differs between
        # services (kb-mcp runs from KB_MCP, the daemons from KB_Core). Naming it turns
        # "not found" into something an operator can act on.
        where = "" if os.path.isabs(path) else f" (looked in {os.getcwd()})"
        raise RoutingError(
            f"inference routing file not found: {path}{where} — every KB_Core process "
            "needs it (canonical copy: KB_Core/inference.toml; override path with "
            "KB_INFERENCE_ROUTING)") from None


def _embeds_remotely(data: dict) -> bool:
    """Whether [task.embed] names the OpenAI-compatible provider, read from the raw file:
    the provider block is validated before the tasks are, and which of its keys are
    required depends on this."""
    tasks = data.get("task")
    embed = tasks.get("embed") if isinstance(tasks, dict) else None
    return isinstance(embed, dict) and embed.get("provider") == _OPENAI


def _parse_openai_provider(block: dict, path: str, *, embeds: bool) -> _OpenAIBlock:
    """Validate a [provider.openai-compatible] block. `embeds` says whether [task.embed]
    routes to it, which is when `model` and `dimensions` are required; a key that is
    present is checked either way.

    One implementation, two consumers (_parse_providers, so every loader refuses a bad
    block whoever routes to it, and load_embedder_config, which builds the config), so
    the two cannot disagree about which files are valid. No message repeats a value that
    may hold a credential: the `api_key` and the `url`.
    """
    where = f"[provider.{_OPENAI}] in {path}"
    if not isinstance(block, dict):
        raise RoutingError(f"{where}: must be a table of settings")
    unknown = set(block) - _OPENAI_PROVIDER_KEYS
    if unknown:
        raise RoutingError(f"{where}: unknown key(s) {sorted(unknown)} "
                           f"(allowed: {sorted(_OPENAI_PROVIDER_KEYS)})")
    required = ("url", *(_OPENAI_EMBED_REQUIRED if embeds else ()))
    missing = [key for key in required if key not in block]
    if missing:
        why = (" ([task.embed] routes to this provider)"
               if set(missing) & set(_OPENAI_EMBED_REQUIRED) else "")
        raise RoutingError(f"{where}: {', '.join(missing)} "
                           f"{'is' if len(missing) == 1 else 'are'} required{why}")

    url = block["url"]
    try:
        parts = urllib.parse.urlsplit(url) if isinstance(url, str) else None
        # Reading .port is what raises for a port that is not a number.
        usable = (parts is not None and parts.scheme in ("http", "https")
                  and bool(parts.hostname) and (parts.port is None or parts.port > 0))
    except ValueError:
        parts, usable = None, False
    if not usable:
        raise RoutingError(f"{where}: url must be an http:// or https:// address with a "
                           "host, such as https://example.com/v1")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        # A client appends its route to this, so a query or fragment could not work;
        # and a credential belongs in api_key, where it is a reference and never printed.
        raise RoutingError(f"{where}: url takes no user name, password, query or fragment "
                           '(a credential goes in api_key = { env = "NAME" })')

    model = block.get("model")
    if "model" in block and (not isinstance(model, str) or not model.strip()):
        raise RoutingError(f"{where}: model must be the name of the embedding model")

    completion_model = block.get("completion_model")
    if "completion_model" in block and (not isinstance(completion_model, str)
                                        or not completion_model.strip()):
        raise RoutingError(f"{where}: completion_model must be the name of the model "
                           "that serves the completion tasks routed here")

    dimensions = block.get("dimensions")
    # type(), not isinstance: `dimensions = true` and `dimensions = 1024.0` both equal
    # 1024 to Python, and neither is the integer the columns are declared with.
    if "dimensions" in block and (type(dimensions) is not int
                                  or dimensions != EMBED_DIMENSIONS):
        raise RoutingError(
            f"{where}: dimensions must be {EMBED_DIMENSIONS} (got {dimensions!r}): every "
            f"vector column is {EMBED_DIMENSIONS} wide, so the model must return that width")

    api_key = None
    if "api_key" in block:
        ref = block["api_key"]
        name = ref.get("env") if isinstance(ref, dict) and set(ref) == {"env"} else None
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
            # Never the value: a key typed here by mistake must not travel on into a log.
            # The name is held to the form a variable name has for the same reason: a key
            # pasted where the name belongs would otherwise be printed as the reference.
            raise RoutingError(
                f'{where}: api_key must be written as {{ env = "NAME" }}, the name of the '
                "environment variable that holds the key (letters, digits and "
                "underscores); the key itself never goes in this file")
        api_key = Secret.env(name)

    instruction = block.get("query_instruction", "")
    if not isinstance(instruction, str):
        raise RoutingError(f"{where}: query_instruction must be a string")
    if instruction:
        # Formatted once here, so it cannot fail at the first search instead. The probe
        # must come out the other side: "{{q}}" holds the text {q} and formats without
        # error, but it is a literal brace pair and would embed the same text every time.
        probe = "\x00query\x00"
        try:
            formats = "{q}" in instruction and probe in instruction.format(q=probe)
        except (KeyError, IndexError, ValueError, AttributeError):
            formats = False
        if not formats:
            raise RoutingError(
                f"{where}: query_instruction must hold the placeholder {{q}} where the "
                "query goes, and no other placeholder (write a literal brace doubled); "
                'leave it out or set "" to embed the bare query')

    strong, weak = block.get("confidence_strong"), block.get("confidence_weak")
    thresholds = None
    if strong is not None or weak is not None:
        absent = ("confidence_strong" if strong is None
                  else "confidence_weak" if weak is None else None)
        if absent:
            raise RoutingError(
                f"{where}: the two confidence thresholds are set together or not at all, "
                f"and {absent} is missing")
        for key, value in (("confidence_strong", strong), ("confidence_weak", weak)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not (math.isfinite(value) and 0 < value <= 1)):
                raise RoutingError(f"{where}: {key} must be a number above 0 and at most 1 "
                                   "(a cosine similarity)")
        if weak > strong:
            raise RoutingError(f"{where}: confidence_weak must not be above the strong "
                               "threshold")
        thresholds = ConfidenceThresholds(strong=float(strong), weak=float(weak))

    send_dimensions = block.get("send_dimensions", True)
    if not isinstance(send_dimensions, bool):
        raise RoutingError(f"{where}: send_dimensions must be true or false")

    daily_tokens = _daily_tokens(block, where)

    endpoint = OpenAIEndpoint(
        url=url, api_key=api_key,
        completion_model=completion_model.strip() if completion_model else None)
    if not embeds:
        return _OpenAIBlock(endpoint, daily_tokens=daily_tokens)
    return _OpenAIBlock(endpoint, daily_tokens=daily_tokens, embedder={
        "provider": _OPENAI, "model": model.strip(),
        "dimensions": EMBED_DIMENSIONS, "query_instruction": instruction,
        "query_instruction_version": _instruction_version(instruction),
        "thresholds": thresholds, "url": url, "api_key": api_key,
        "send_dimensions": send_dimensions})


def _parse_providers(data: dict, path: str) -> "tuple[dict[str, str | None], dict[str, int | None], dict[str, float], _OpenAIBlock | None, _Spend]":
    """Validate every [provider.*] block once -> (default models, concurrency limits,
    default timeouts, the OpenAI-compatible block or None, the token ceilings and the
    claude-cli counting switch).

    One implementation for every loader (load_routing wants the models and timeouts,
    load_provider_limits the limits, load_openai_endpoint the block, load_token_budgets
    and counts_cli_tokens the last), so the validation cannot drift between them.
    """
    models: "dict[str, str | None]" = {}
    limits: "dict[str, int | None]" = {}
    timeouts: "dict[str, float]" = {}
    openai: "_OpenAIBlock | None" = None
    # Per budget (claude-p is claude-cli): the block that set each key, and its value.
    budgets: "dict[str, tuple[str, int]]" = {}
    counting: "dict[str, tuple[str, bool]]" = {}
    for name, block in (data.get("provider") or {}).items():
        if name not in _PROVIDERS:
            raise RoutingError(f"[provider.{name}] in {path}: unknown provider "
                               f"(one of {', '.join(_PROVIDERS)})")
        if name == _OPENAI:
            # Its own keys and rules. The default model here is the completion tasks'
            # and never the embedding model, which belongs to the `embed` route alone
            # (load_routing gives it that one); there is no cap and no timeout.
            openai = _parse_openai_provider(block, path, embeds=_embeds_remotely(data))
            models[name] = openai.endpoint.completion_model
            limits[name] = None
            if openai.daily_tokens is not None:
                budgets[budget_key(name)] = (name, openai.daily_tokens)
            continue
        unknown = set(block) - _PROVIDER_KEYS
        if unknown:
            raise RoutingError(f"[provider.{name}] in {path}: unknown key(s) "
                               f"{sorted(unknown)} (allowed: {sorted(_PROVIDER_KEYS)})")
        if name == "local" and block.get("model"):
            raise RoutingError(
                f"[provider.local] in {path} takes no model — the local model is "
                "whatever KB_Inference serves (OLLAMA_MODEL, swapped via kb-model.sh)")
        limit = block.get("concurrency")
        if limit is not None:
            if name == "local":
                raise RoutingError(
                    f"[provider.local] in {path} takes no concurrency — local calls are "
                    "not gated client-side (two daemons isinstance-check "
                    "HTTPInferenceClient and one calls health(); a proxy would silently "
                    "disable the health preflight). Set KB_INFERENCE_MAX_CONCURRENCY on "
                    "the inference server instead")
            # bool first: True is an int in Python and `concurrency = true` must not pass.
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise RoutingError(
                    f"[provider.{name}] in {path}: concurrency must be an integer >= 1 "
                    f"(got {limit!r})")
        if "timeout" in block:
            if name != "agent":
                raise RoutingError(f"[provider.{name}] in {path}: timeout is only a "
                                   "[provider.agent] key (per-task timeouts go in [task.*])")
            t = block["timeout"]
            if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
                raise RoutingError(f"[provider.agent] in {path}: timeout must be a positive number")
            timeouts[name] = float(t)
        where = f"[provider.{name}] in {path}"
        daily = _daily_tokens(block, where)
        if daily is not None:
            if name in _NO_USAGE_PROVIDERS:
                raise RoutingError(
                    f"[provider.{name}] in {path} takes no daily_tokens: the {name} "
                    "provider reports no token count for a reply, so its calls are "
                    "recorded as unknown and a ceiling in tokens could never be reached")
            key = budget_key(name)
            if key in budgets:
                raise RoutingError(
                    f"{where}: daily_tokens is also set in [provider.{budgets[key][0]}]. "
                    f"{name} and {budgets[key][0]} are one provider with one budget; "
                    "set it once")
            budgets[key] = (name, daily)
        if "count_tokens" in block:
            if name not in _CLAUDE_CLI:
                raise RoutingError(
                    f"{where}: count_tokens is only a [provider.claude-cli] key (it "
                    "switches `claude -p` to the JSON result that reports tokens; the "
                    "other providers report theirs, or none, whatever is set); remove it")
            count = block["count_tokens"]
            if not isinstance(count, bool):
                raise RoutingError(f"{where}: count_tokens must be true or false")
            key = budget_key(name)
            if key in counting and counting[key][1] != count:
                raise RoutingError(
                    f"{where}: count_tokens is also set, to the opposite, in "
                    f"[provider.{counting[key][0]}]. {name} and {counting[key][0]} are "
                    "one provider; set it once")
            counting[key] = (name, count)
        models[name] = block.get("model")
        limits[name] = limit
    cli = budget_key(_CLAUDE_CLI[0])
    if cli in budgets and cli in counting and not counting[cli][1]:
        raise RoutingError(
            f"[provider.{counting[cli][0]}] in {path}: count_tokens = false cannot be "
            f"combined with daily_tokens (set in [provider.{budgets[cli][0]}]): a "
            "ceiling in tokens needs the counts, and `claude -p` reports them only in "
            "its JSON result; remove one of the two")
    spend = _Spend(budgets={key: value for key, (_, value) in budgets.items()},
                   count_cli=cli in budgets or (cli in counting and counting[cli][1]))
    return models, limits, timeouts, openai, spend


def load_provider_limits(env: "dict | None" = None,
                         path: "str | None" = None) -> "dict[str, int | None]":
    """Per-provider concurrency ceilings from inference.toml; None = unbounded.

    A separate entry point rather than a second return value on load_routing, whose
    `dict[str, TaskRoute]` return type is indexed directly by callers and by ~14 tests.
    """
    env = os.environ if env is None else env
    data, path = _read_toml(env, path)
    return _parse_providers(data, path)[1]


def load_token_budgets(env: "dict | None" = None,
                       path: "str | None" = None) -> "dict[str, int]":
    """The daily token ceiling of every provider that has one (`daily_tokens` in its
    block), keyed as the concurrency budgets are (`inference_limits.budget_key`), so
    `claude-p` and `claude-cli` are one entry. A provider with no ceiling is not in it;
    the shipped routing sets none, so this is empty unless an operator wrote one."""
    env = os.environ if env is None else env
    data, path = _read_toml(env, path)
    return dict(_parse_providers(data, path)[4].budgets)


def counts_cli_tokens(env: "dict | None" = None, path: "str | None" = None) -> bool:
    """Whether the routed `claude -p` calls run with `--output-format json`, the mode in
    which the command reports its tokens: `count_tokens = true` in
    `[provider.claude-cli]`, or a `daily_tokens` there, which needs the counts. False by
    default: the calls run in text mode and are recorded with their tokens unknown."""
    env = os.environ if env is None else env
    data, path = _read_toml(env, path)
    return _parse_providers(data, path)[4].count_cli


def load_routing(env: "dict | None" = None,
                 path: "str | None" = None) -> "dict[str, TaskRoute]":
    """Parse + validate inference.toml. Complete-by-construction: errors name the file
    and the fix, and fire for a missing task, an unknown task, an unknown key, a bad
    provider, `embed` routed to a provider that only completes, a task routed to
    openai-compatible with no block for it or no model to ask it for, a model on
    [provider.local], or a timeout outside the claude-cli and agent tiers."""
    env = os.environ if env is None else env
    data, path = _read_toml(env, path)
    provider_defaults, _, provider_timeouts, openai, _ = _parse_providers(data, path)
    # KB_AGENT_JOB_TIMEOUT overrides the profile's [provider.agent] timeout (the
    # shipped tenant profile always sets one, so an override in build_inference_client's
    # `timeout is None` fallback never fired). Applied here, at the provider default, because
    # build_inference_client receives one merged timeout and cannot tell this default from
    # an explicit per-task one -- curate_parse's interactive 60 s stays the task's own.
    raw = (env.get("KB_AGENT_JOB_TIMEOUT") or "").strip()
    if raw:
        try:
            override = float(raw)
        except ValueError:
            override = 0.0
        if not override > 0:
            raise RoutingError(f"KB_AGENT_JOB_TIMEOUT must be a positive number of seconds "
                               f"(got {raw!r})")
        provider_timeouts["agent"] = override

    tasks = data.get("task") or {}
    missing = sorted(set(TASKS) - set(tasks))
    if missing:
        raise RoutingError(
            f"registered task(s) {missing} have no [task.<name>] entry in {path} — "
            "add one (provider = local | claude-cli | anthropic | agent | "
            "openai-compatible)")
    unknown_tasks = sorted(set(tasks) - set(TASKS))
    if unknown_tasks:
        raise RoutingError(
            f"[task.*] entries {unknown_tasks} in {path} are not registered tasks — "
            "register in kb_core.inference_routing.TASKS or remove")

    routes: "dict[str, TaskRoute]" = {}
    for name, block in tasks.items():
        unknown = set(block) - _TASK_KEYS
        if unknown:
            raise RoutingError(f"[task.{name}] in {path}: unknown key(s) "
                               f"{sorted(unknown)} (allowed: {sorted(_TASK_KEYS)})")
        provider = block.get("provider")
        if provider not in _PROVIDERS:
            raise RoutingError(f"[task.{name}] in {path}: provider must be one of "
                               f"{', '.join(_PROVIDERS)} (got {provider!r})")
        # The kind rule. Without it `embed` could name a provider with no embed method.
        # The message names the provider the task was routed to as well as the task, so
        # the line to change is identified without opening the file to see what it says.
        kind = TASKS[name].kind
        if kind == EMBED and provider not in EMBED_PROVIDERS:
            raise RoutingError(
                f"[task.{name}] in {path}: embed may route only to an embedding provider "
                f"({', '.join(EMBED_PROVIDERS)}); {provider} is a completion provider")
        if kind == COMPLETION and provider in EMBED_ONLY_PROVIDERS:
            raise RoutingError(
                f"[task.{name}] in {path}: {provider} is an embedding provider; a "
                "completion task cannot route to it")
        model = block.get("model") or provider_defaults.get(provider)
        if provider == _OPENAI:
            if openai is None:
                needs = (", ".join(("url", *_OPENAI_EMBED_REQUIRED)) if kind == EMBED
                         else "url, and completion_model unless the task names its model")
                raise RoutingError(
                    f"[task.{name}] in {path}: provider = \"{provider}\" needs a "
                    f"[provider.{provider}] block ({needs})")
            if kind == EMBED:
                if "model" in block:
                    # The provider block's model is the one recorded as having made the
                    # database's vectors; a second place to name it could only disagree.
                    raise RoutingError(
                        f"[task.{name}] in {path}: takes no model with provider = "
                        f"\"{provider}\" (the model is set once, in [provider.{provider}])")
                model = openai.embedder["model"]
            elif not isinstance(model, str) or not model.strip():
                # No model to send is a request the endpoint refuses for every note, so
                # it is refused here, by name, before a daemon starts.
                raise RoutingError(
                    f"[task.{name}] in {path}: a completion task routed to {provider} "
                    f"needs a model: set completion_model in [provider.{provider}], or "
                    "model on this task")
        if "timeout" in block and provider not in _TIMEOUT_PROVIDERS:
            raise RoutingError(
                f"[task.{name}] in {path}: timeout is only forwarded to the "
                "claude-cli and agent tiers (the local and openai-compatible clients "
                "read KB_INFERENCE_TIMEOUT; anthropic takes none) — remove it")
        effort = block.get("effort")
        if effort is not None:
            if provider not in _CLAUDE_CLI:
                raise RoutingError(
                    f"[task.{name}] in {path}: effort is only forwarded to the claude-cli "
                    "tier (`claude -p --effort`) — remove it")
            if effort not in _EFFORT_LEVELS:
                raise RoutingError(f"[task.{name}] in {path}: effort must be one of "
                                   f"{', '.join(_EFFORT_LEVELS)} (got {effort!r})")
        routes[name] = TaskRoute(
            provider=provider,
            model=model,
            timeout=block.get("timeout", provider_timeouts.get(provider)),
            effort=effort)
    return routes


def local_embedder_config() -> EmbedderConfig:
    """The embedder every install has unless its routing says otherwise: the local
    server, whose model is known only from its replies, with the instruction and the
    thresholds that were measured for that model."""
    # Imported here: the thresholds live beside the function that applies them, in a
    # module that loads the database driver, and importing this one must not.
    from kb_core.knowledge_base import LOCAL_CONFIDENCE
    return EmbedderConfig("local", None, EMBED_DIMENSIONS, QUERY_INSTRUCTION,
                          QUERY_INSTRUCTION_VERSION, LOCAL_CONFIDENCE)


def load_embedder_config(env: "dict | None" = None,
                         path: "str | None" = None) -> EmbedderConfig:
    """The embedder `[task.embed]` routes to, as one config. The whole file is validated
    first, exactly as load_routing does, so this never answers for a file a daemon would
    refuse to start with."""
    env = os.environ if env is None else env
    routes = load_routing(env, path)
    if routes["embed"].provider == "local":
        return local_embedder_config()
    data, path = _read_toml(env, path)
    return EmbedderConfig(
        **_parse_openai_provider(data["provider"][_OPENAI], path, embeds=True).embedder)


def load_openai_endpoint(env: "dict | None" = None,
                         path: "str | None" = None) -> "OpenAIEndpoint | None":
    """The address and the key reference of `[provider.openai-compatible]`, or None when
    the file has no such block. For a caller that must reach the endpoint whichever kind
    of task routes to it (a start-up check, a probe): load_embedder_config answers for
    the local embedder when `embed` is local, and knows nothing of completion routes.
    The whole file is validated first, as load_routing does."""
    env = os.environ if env is None else env
    load_routing(env, path)
    data, path = _read_toml(env, path)
    block = _parse_providers(data, path)[3]
    return None if block is None else block.endpoint


def build_embedding_client(env: "dict | None", config: EmbedderConfig, *,
                           timeout: "float | None" = None) -> EmbeddingClient:
    """The transport for `config`: the one place an embedding client is constructed from
    routing. It is the bare client; what guards a database (the vector's width, the stored
    identity) is wrapped around it by whoever binds it to one.

    `timeout` is the caller's limit for one request. Without one the local client keeps
    its own setting (KB_INFERENCE_TIMEOUT) and the remote client its built-in limit.
    """
    env = os.environ if env is None else env
    if config.provider == "local":
        return HTTPInferenceClient(env.get("KB_INFERENCE_URL", LOCAL_INFERENCE_URL),
                                   timeout=timeout, token=env.get("KB_INFERENCE_TOKEN"))
    if config.provider != _OPENAI:
        raise RoutingError(f"no embedding client for provider {config.provider!r} "
                           f"(one of {', '.join(EMBED_PROVIDERS)})")
    key = None
    if config.api_key is not None:
        # Read now, not when the file was loaded: the config stays a thing that can be
        # printed, and the key exists only inside the client that sends it.
        key = (config.api_key.resolve(env) or "").strip()
        if not key:
            raise RoutingError(
                f"[provider.openai-compatible] api_key: the environment variable "
                f"{config.api_key.env_name} is not set (it holds the key for the "
                "embedding endpoint; set it, or remove api_key if the endpoint needs none)")
    return OpenAICompatibleEmbeddingClient(
        config.url, config.model, api_key=key,
        dimensions=EMBED_DIMENSIONS if config.send_dimensions else None, timeout=timeout)


def build_completion_client(env: "dict | None", endpoint: OpenAIEndpoint, *, model: str,
                            timeout: "float | None" = None) -> InferenceClient:
    """The completion client for the OpenAI-compatible `endpoint`, asking it for `model`:
    the one place such a client is constructed from routing. Every other completion
    provider is built by `kb_core.ingest.inference.build_inference_client`, which is
    handed no provider block and so cannot build this one.

    The key is read from the variable the block names when the client is built, and an
    unset or blank one is a RoutingError that names the variable, never a value. `timeout`
    is the caller's limit for one request; without one it is KB_INFERENCE_TIMEOUT when
    that is set and 300 s otherwise, which is how the claude-cli client reads it.
    """
    env = os.environ if env is None else env
    key = None
    if endpoint.api_key is not None:
        key = (endpoint.api_key.resolve(env) or "").strip()
        if not key:
            raise RoutingError(
                f"[provider.openai-compatible] api_key: the environment variable "
                f"{endpoint.api_key.env_name} is not set (it holds the key for the "
                "endpoint; set it, or remove api_key if the endpoint needs none)")
    if timeout is None:
        # `or DEFAULT`, not `.get(key, DEFAULT)`: a launcher that forwards `${VAR:-}`
        # sets the variable to '' and float('') raises.
        timeout = float(env.get("KB_INFERENCE_TIMEOUT") or REMOTE_COMPLETION_TIMEOUT)
    return OpenAICompatibleCompletionClient(endpoint.url, model, api_key=key,
                                            timeout=timeout)


# What render_routing can write: the provider of every completion task, and of `embed`.
RENDER_COMPLETION = ("claude-cli", "anthropic", _OPENAI)
RENDER_EMBED = ("local", _OPENAI)


def _shipped_routing() -> str:
    """The path of the engine's own inference.toml: the copy packaged in an installed
    wheel, else the one at the root of a checkout. Never the working directory and never
    KB_INFERENCE_ROUTING: what is wanted is what the engine ships, whatever this install
    routes with. Both directories are looked up on every call (tests replace them)."""
    for root in (_defaults.packaged_dir(), _defaults.checkout_dir()):
        if root is not None and (root / "inference.toml").is_file():
            return str(root / "inference.toml")
    raise RoutingError("the inference.toml shipped with the engine is not found, in an "
                       "installed package or in a checkout")


def _toml_string(value: str) -> str:
    """`value` as a TOML basic string, whatever it holds: a quote, a backslash or a line
    break typed into an address must not end the string and start a key of its own."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def render_routing(*, completion: str, embed: str, url: "str | None" = None,
                   api_key_env: "str | None" = None,
                   completion_model: "str | None" = None,
                   embed_model: "str | None" = None,
                   query_instruction: "str | None" = None, passes_off: bool = False) -> str:
    """The text of a complete inference.toml: every task in TASKS, routed one of the few
    ways an install is offered. The one writer of the format, so a file made for an
    install is made by the module that reads it.

    `completion` is where every completion task goes:

      claude-cli         each task with the model and the effort the engine's shipped
                         routing gives it, under the shipped concurrency cap.
      anthropic          each task with the model the shipped routing resolves for it and
                         NO effort: `effort` is a `claude -p` flag, the loader refuses it
                         on any other provider and the Messages client sends none. A task
                         the shipped routing runs at an effort gets a comment saying that
                         it runs at the provider's default here.
      openai-compatible  one [provider.openai-compatible] block holding `completion_model`,
                         and no model on any task.

    `embed` is `local` or `openai-compatible`; the latter writes `model = embed_model` and
    `dimensions = 1024` (the width of every vector column) into the same block. `local`
    is the engine's own inference server, which an installed package does not bring, so
    its `[task.embed]` block gets a comment saying so, that the route is unused while
    `[embedding] enabled` is false, and how to name an endpoint instead. One block
    serves both kinds, so there is one `url` and one key. The key is written only as
    `api_key = { env = "<api_key_env>" }`, the name of a variable; with no name the block
    has no key line, for an endpoint that needs none.

    `query_instruction` is the string an `openai-compatible` embedder wraps a search
    query in, `{q}` standing for the query. It is a property of the embedding model, so
    whoever names the model gives it; without one the block has no such line and queries
    are embedded as typed.

    `passes_off` adds a comment saying that the completion routes are not used while
    `[enrichment] llm_passes` is false; the routes are written all the same, because a
    routing file must be complete.

    The Claude model names, the effort and the cap are read from the engine's shipped
    routing every time, so none is written down a second time here. Raises ValueError for
    an arrangement it cannot write (an unknown provider, no address or model for the
    endpoint, a key variable that is not the name of one); the message never repeats what
    was given as the variable's name, which may be a key typed in the wrong place.
    """
    if completion not in RENDER_COMPLETION:
        raise ValueError(f"completion must be one of {', '.join(RENDER_COMPLETION)}")
    if embed not in RENDER_EMBED:
        raise ValueError(f"embed must be one of {', '.join(RENDER_EMBED)}")
    remote = _OPENAI in (completion, embed)
    if remote and not (url and url.strip()):
        raise ValueError("an openai-compatible endpoint needs its url")
    if completion == _OPENAI and not (completion_model and completion_model.strip()):
        raise ValueError("completion tasks on an openai-compatible endpoint need "
                         "completion_model")
    if embed == _OPENAI and not (embed_model and embed_model.strip()):
        raise ValueError("embedding on an openai-compatible endpoint needs embed_model")
    if api_key_env is not None and not _ENV_NAME.fullmatch(api_key_env):
        raise ValueError("api_key_env must be the name of an environment variable "
                         "(letters, digits and underscores); the key itself is never "
                         "written into a routing file")

    shipped_path = _shipped_routing()
    shipped = load_routing({}, path=shipped_path)
    cap = load_provider_limits({}, path=shipped_path).get("claude-cli")

    lines = ["# Inference routing: which provider serves each task. Every task the engine",
             "# knows has its [task.<name>] block here, and a daemon refuses to start with",
             "# a file that leaves one out. Daemons read this at start."]
    if passes_off:
        lines += ["#",
                  "# The completion routes below are not used while [enrichment] llm_passes",
                  "# is false in kb.toml: no LLM pass runs, and nothing is asked of their",
                  "# provider. They are here because the file must name every task."]
    lines.append("")

    if completion == "claude-cli" and cap is not None:
        lines += ["[provider.claude-cli]",
                  f"concurrency = {cap}    # concurrent `claude -p` calls per process",
                  ""]
    if remote:
        lines += [f"# One endpoint for everything routed to {_OPENAI}. Note text and",
                  "# prompts are sent to it. The key is read from the variable named here",
                  "# and is never written in this file."]
        lines.append(f"[provider.{_OPENAI}]")
        lines.append(f"url = {_toml_string(url.strip())}")
        if api_key_env is not None:
            lines.append(f'api_key = {{ env = "{api_key_env}" }}')
        if completion == _OPENAI:
            lines.append(f"completion_model = {_toml_string(completion_model.strip())}")
        if embed == _OPENAI:
            lines.append(f"model = {_toml_string(embed_model.strip())}"
                         "    # the embedding model")
            lines.append(f"dimensions = {EMBED_DIMENSIONS}"
                         "    # the width of every vector column")
            if query_instruction:
                lines += ["# What this model is given for a search query, {q} being the "
                          "query. Notes",
                          "# are embedded as they are.",
                          f"query_instruction = {_toml_string(query_instruction)}"]
        lines.append("")

    for name, spec in TASKS.items():
        lines.append(f"[task.{name}]")
        if spec.kind == EMBED:
            if embed == "local":
                # Said in the file, where the reader who turns embedding on later will
                # look: this route leads to a server the package did not install.
                lines += [
                    "# The local inference server (KB_Inference, at KB_INFERENCE_URL),",
                    "# which is not part of an installed package. The route is not used",
                    "# while [embedding] enabled is false in kb.toml, and it is here",
                    "# because the file must name every task. To embed, name an endpoint",
                    "# instead: `kb init --embed openai-compatible` (with --url and",
                    "# --embed-model) writes this file with one."]
            lines.append(f'provider = "{embed}"')
            lines.append("")
            continue
        lines.append(f'provider = "{completion}"')
        route = shipped[name]
        # Only a Claude route's model means anything to a Claude provider; a shipped task
        # routed anywhere else brings no model, and the provider's own default serves it.
        claude_model = (route.model if route.provider in _CLAUDE_CLI + ("anthropic",)
                        else None)
        if completion != _OPENAI and claude_model:
            lines.append(f"model = {_toml_string(claude_model)}")
        if route.effort and route.provider in _CLAUDE_CLI:
            if completion == "claude-cli":
                lines.append(f'effort = "{route.effort}"')
            elif completion == "anthropic":
                lines += [f'# The routing shipped with the engine runs this task at effort '
                          f'"{route.effort}" on',
                          "# claude-cli. The anthropic provider takes no effort setting, so "
                          "here it runs",
                          "# at the provider's default."]
        lines.append("")
    return "\n".join(lines)


class InferenceRouter:
    """One per process. Resolves task -> client, lazily, sharing clients across tasks
    on the same (provider, model, timeout) -- except `agent`, keyed per task. Warns about retired routing env vars at
    construction so every process reports them with zero per-daemon wiring.

    `usage` is where the clients it builds record the tokens of each reply: anything
    with `record_llm_usage` (a `KnowledgeBase`, a tenant proxy). Without one it is the
    database behind `pool`; with neither, nothing is recorded, which is for a router
    that only reads the routing or has no database (see kb_core.llm_usage)."""

    def __init__(self, env: "dict | None" = None, path: "str | None" = None, *,
                 pool=None, usage=None) -> None:
        self._env = os.environ if env is None else env
        # `agent` clients use it (they enqueue llm_jobs rows); without one an `agent`
        # route fails loud at first use, in build_inference_client. It is also where
        # token counts go when no `usage` was given.
        self._pool = pool
        self._usage = usage if usage is not None else (
            llm_usage.PoolSink(pool) if pool is not None else None)
        self.routes = load_routing(self._env, path)
        self.limits = load_provider_limits(self._env, path)
        self.embedder_config = load_embedder_config(self._env, path)
        # The [provider.openai-compatible] block's address and key reference, read once:
        # what a completion client for it is built from. None when the file has no block.
        self.openai_endpoint = load_openai_endpoint(self._env, path)
        # The daily token ceilings, by budget key, and whether routed `claude -p` calls
        # ask for the JSON result that reports tokens. Both are off unless the file
        # sets them.
        self.token_budgets = load_token_budgets(self._env, path)
        self.counts_cli_tokens = counts_cli_tokens(self._env, path)
        # Registers the budgets process-wide. Safe to construct many routers: they share
        # one registry, which is the point (the ingest process builds three).
        self._limiter = ProviderLimiter(self.limits)
        self._cache: "dict[tuple, object]" = {}
        for var in _RETIRED_ENV:
            if self._env.get(var):
                _log.warning(f"WARNING: {var} is set but no longer read; routing lives in "
                             "inference.toml")

    def _client(self, route: TaskRoute, task: str):
        # `agent` clients carry the task name into the job row, so they are keyed per task;
        # every other tier shares one client per (provider, model, timeout) as before.
        key = (route.provider, route.model, route.timeout, route.effort,
               task if route.provider == "agent" else None)
        if key not in self._cache:
            if route.provider == _OPENAI:
                # Built here and not by build_inference_client, which is handed a
                # provider's name and no block: the address and the key are the block's.
                client = build_completion_client(
                    self._env, self.openai_endpoint, model=route.model,
                    timeout=route.timeout)
            else:
                # The `claude -p` tier reports tokens only in its JSON result, which is
                # asked for when the routing file switches counting on and never
                # otherwise: by default the command line is what it always was.
                client = build_inference_client(
                    self._env, provider=route.provider, model=route.model,
                    output_format=("json" if route.provider in _CLAUDE_CLI
                                   and self.counts_cli_tokens else None),
                    timeout=route.timeout, pool=self._pool, task=task, effort=route.effort)
            self._record_usage(client, route.provider)
            # Wrapped once, at cache-miss, so every consumer of this cache entry -- both
            # client_for() and embedder() -- inherits the cap with no call-site changes.
            # `local` has no budget by construction (config rejects the key), so
            # HTTPInferenceClient comes back bare and the daemons' isinstance/health()
            # preflight keeps working.
            self._cache[key] = self._limiter.wrap(route.provider, client)
        return self._cache[key]

    def _record_usage(self, client, provider: str, *, enforce: bool = True) -> None:
        """Tell `client` where its replies' token counts are recorded and what ceiling
        its provider has (kb_core.llm_usage.report reads the three attributes). Set on
        the bare client, before the limiter wraps it, so the limiter's proxy and every
        task that shares the client see one object. `enforce=False` marks a client a
        person waits for: its tokens are counted, and it never writes the pause."""
        client.usage_sink = self._usage
        client.usage_ceiling = self.token_budgets.get(budget_key(provider))
        client.usage_enforce = enforce

    def client_for(self, task: str) -> InferenceClient:
        spec = TASKS.get(task)
        if spec is None:
            raise RoutingError(f"unknown inference task {task!r} — register it in "
                               "kb_core.inference_routing.TASKS")
        if spec.kind != COMPLETION:
            raise RoutingError(f"{task!r} is kind={spec.kind}, not a completion task — "
                               "use embedder()")
        return self._client(self.routes[task], task)

    def embedder(self, *, timeout: "float | None" = None) -> EmbeddingClient:
        """The raw embedding client `[task.embed]` routes to. `timeout` is for a caller
        that must not wait as long as a daemon may (an interactive search)."""
        # The local embedder with no timeout shares the instance any local completion
        # task uses: HTTPInferenceClient implements both protocols. Every other case (a
        # caller's own timeout, the remote provider) is built by build_embedding_client
        # and is never wrapped by the limiter: the remote provider takes no
        # `concurrency`, and the limiter's proxy forwards completions only.
        config = self.embedder_config
        if config.provider == "local" and timeout is None:
            return self._client(self.routes["embed"], "embed")
        key = ("embed", timeout)
        if key not in self._cache:
            client = build_embedding_client(self._env, config, timeout=timeout)
            # A caller's own timeout is the mark of somebody waiting (a search): the
            # tokens are counted, and reaching the ceiling is left to a daemon's call.
            self._record_usage(client, config.provider, enforce=timeout is None)
            self._cache[key] = client
        return self._cache[key]

    def describe(self) -> str:
        """One startup-log line: 'task→provider[:model][ [≤cap]], …' sorted by task."""
        parts = []
        for task, route in sorted(self.routes.items()):
            cap = self.limits.get(route.provider)
            parts.append(f"{task}→{route.provider}"
                         + (f":{route.model}" if route.model else "")
                         + (f"@{route.effort}" if route.effort else "")
                         + (f" [≤{cap}]" if cap else ""))
        return ", ".join(parts)
