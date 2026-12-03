"""Single source of truth for which model tier serves each inference task.

The registration table is TASKS (static, so ANY process can validate the whole config);
the routing itself lives in `inference.toml` (path: KB_INFERENCE_ROUTING env, else
./inference.toml, else the copy shipped with the engine — the order kb_core.defaults.locate
gives, the same one enrichment.toml follows). The file must be COMPLETE:
every task here has a [task.<name>] block, every block names a task registered here, and
unknown keys are errors. Routing env vars (KB_INFERENCE_PROVIDER, KB_CONCEPT_LABEL_*,
KB_ANTHROPIC_MODEL, KB_CLAUDE_CLI_MODEL) are retired — set ones draw a startup warning.

A provider has a kind, as a task does, and the two must agree: `embed` routes only to an
embedding provider (`local`, or a remote `openai-compatible` endpoint) and a completion
task never routes to a provider that can only embed. The embedder's settings are read
through one object, EmbedderConfig (load_embedder_config), and its client is built in one
place, build_embedding_client.

Adding an inference task = one TASKS row + one [task.<name>] block + a row in
docs/llm-inference-map.md, all in the same change.
"""

import hashlib
import math
import os
import re
import tomllib
import urllib.parse
from dataclasses import dataclass

from kb_core.config import Secret
from kb_core.defaults import locate
from kb_core.embedding import (QUERY_INSTRUCTION, QUERY_INSTRUCTION_VERSION,
                               ConfidenceThresholds)
from kb_core.inference_limits import ProviderLimiter
from kb_core.ingest.inference import (LOCAL_INFERENCE_URL, EmbeddingClient,
                                      HTTPInferenceClient, InferenceClient,
                                      build_inference_client)
from kb_core.ingest.openai_embeddings import OpenAICompatibleEmbeddingClient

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

_PROVIDERS = ("local", "claude-cli", "claude-p", "anthropic", "agent", "openai-compatible")
# The kind rule's two lists. `local` serves both kinds, so it is in the first and not the
# second; every provider in neither list serves completions only.
EMBED_PROVIDERS = ("local", "openai-compatible")
EMBED_ONLY_PROVIDERS = ("openai-compatible",)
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
_PROVIDER_KEYS = {"model", "concurrency", "timeout"}
# [provider.openai-compatible] has its own keys. `concurrency` and `timeout` are not among
# them on purpose: the concurrency gate forwards completions only, so a capped embedding
# client would have no embed method, and the request timeout is the caller's to state.
_EMBED_PROVIDER_REQUIRED = ("url", "model", "dimensions")
_EMBED_PROVIDER_KEYS = set(_EMBED_PROVIDER_REQUIRED) | {
    "api_key", "query_instruction", "confidence_strong", "confidence_weak", "send_dimensions"}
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


def _parse_embed_provider(block: dict, path: str) -> dict:
    """Validate a [provider.openai-compatible] block -> the keyword arguments of its
    EmbedderConfig.

    One implementation, two consumers (_parse_providers, so every loader refuses a bad
    block whether or not `embed` routes to it, and load_embedder_config, which builds the
    config), so the two cannot disagree about which files are valid. No message repeats a
    value that may hold a credential: the `api_key` and the `url`.
    """
    where = f"[provider.openai-compatible] in {path}"
    if not isinstance(block, dict):
        raise RoutingError(f"{where}: must be a table of settings")
    unknown = set(block) - _EMBED_PROVIDER_KEYS
    if unknown:
        raise RoutingError(f"{where}: unknown key(s) {sorted(unknown)} "
                           f"(allowed: {sorted(_EMBED_PROVIDER_KEYS)})")
    missing = [key for key in _EMBED_PROVIDER_REQUIRED if key not in block]
    if missing:
        raise RoutingError(f"{where}: {', '.join(missing)} "
                           f"{'is' if len(missing) == 1 else 'are'} required")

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
        # The client appends /embeddings to this, so a query or fragment could not work;
        # and a credential belongs in api_key, where it is a reference and never printed.
        raise RoutingError(f"{where}: url takes no user name, password, query or fragment "
                           '(a credential goes in api_key = { env = "NAME" })')

    model = block["model"]
    if not isinstance(model, str) or not model.strip():
        raise RoutingError(f"{where}: model must be the name of the embedding model")

    dimensions = block["dimensions"]
    # type(), not isinstance: `dimensions = true` and `dimensions = 1024.0` both equal
    # 1024 to Python, and neither is the integer the columns are declared with.
    if type(dimensions) is not int or dimensions != EMBED_DIMENSIONS:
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

    return {"provider": "openai-compatible", "model": model.strip(),
            "dimensions": EMBED_DIMENSIONS, "query_instruction": instruction,
            "query_instruction_version": _instruction_version(instruction),
            "thresholds": thresholds, "url": url, "api_key": api_key,
            "send_dimensions": send_dimensions}


def _parse_providers(data: dict, path: str) -> "tuple[dict[str, str | None], dict[str, int | None], dict[str, float]]":
    """Validate every [provider.*] block once -> (default models, concurrency limits,
    default timeouts).

    One implementation, two consumers (load_routing wants the models and timeouts,
    load_provider_limits wants the limits), so the validation cannot drift between them.
    """
    models: "dict[str, str | None]" = {}
    limits: "dict[str, int | None]" = {}
    timeouts: "dict[str, float]" = {}
    for name, block in (data.get("provider") or {}).items():
        if name not in _PROVIDERS:
            raise RoutingError(f"[provider.{name}] in {path}: unknown provider "
                               f"(one of {', '.join(_PROVIDERS)})")
        if name in EMBED_ONLY_PROVIDERS:
            # Its own keys and rules. Only the model is wanted here (it is the route's
            # model, so the startup line names it); there is no cap and no timeout.
            models[name] = _parse_embed_provider(block, path)["model"]
            limits[name] = None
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
        models[name] = block.get("model")
        limits[name] = limit
    return models, limits, timeouts


def load_provider_limits(env: "dict | None" = None,
                         path: "str | None" = None) -> "dict[str, int | None]":
    """Per-provider concurrency ceilings from inference.toml; None = unbounded.

    A separate entry point rather than a second return value on load_routing, whose
    `dict[str, TaskRoute]` return type is indexed directly by callers and by ~14 tests.
    """
    env = os.environ if env is None else env
    data, path = _read_toml(env, path)
    return _parse_providers(data, path)[1]


def load_routing(env: "dict | None" = None,
                 path: "str | None" = None) -> "dict[str, TaskRoute]":
    """Parse + validate inference.toml. Complete-by-construction: errors name the file
    and the fix, and fire for a missing task, an unknown task, an unknown key, a bad
    provider, a task routed to a provider of the other kind (embed to a completion
    provider, or a completion task to an embedding-only one), a model on
    [provider.local], or a timeout outside the claude-cli and agent tiers."""
    env = os.environ if env is None else env
    data, path = _read_toml(env, path)
    provider_defaults, _, provider_timeouts = _parse_providers(data, path)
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
            "add one (provider = local | claude-cli | anthropic | agent)")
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
        # The kind rule, in both directions. Without the first half `embed` could name a
        # provider with no embed method; without the second a completion task could name
        # one with no complete method. Each message names the provider the task was routed
        # to as well as the task, so the line to change is identified without opening the
        # file to see what it says.
        if TASKS[name].kind == EMBED and provider not in EMBED_PROVIDERS:
            raise RoutingError(
                f"[task.{name}] in {path}: embed may route only to an embedding provider "
                f"({', '.join(EMBED_PROVIDERS)}); {provider} is a completion provider")
        if TASKS[name].kind == COMPLETION and provider in EMBED_ONLY_PROVIDERS:
            raise RoutingError(
                f"[task.{name}] in {path}: {provider} is an embedding provider; a "
                "completion task cannot route to it")
        if provider in EMBED_ONLY_PROVIDERS:
            if provider not in (data.get("provider") or {}):
                raise RoutingError(
                    f"[task.{name}] in {path}: provider = \"{provider}\" needs a "
                    f"[provider.{provider}] block ({', '.join(_EMBED_PROVIDER_REQUIRED)})")
            if "model" in block:
                # The provider block's model is the one recorded as having made the
                # database's vectors; a second place to name it could only disagree.
                raise RoutingError(
                    f"[task.{name}] in {path}: takes no model with provider = "
                    f"\"{provider}\" (the model is set once, in [provider.{provider}])")
        if "timeout" in block and provider not in _TIMEOUT_PROVIDERS:
            raise RoutingError(
                f"[task.{name}] in {path}: timeout is only forwarded to the "
                "claude-cli and agent tiers (HTTPInferenceClient reads "
                "KB_INFERENCE_TIMEOUT; anthropic takes none) — remove it")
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
            model=block.get("model") or provider_defaults.get(provider),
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
    return EmbedderConfig(**_parse_embed_provider(data["provider"]["openai-compatible"], path))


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
    if config.provider != "openai-compatible":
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


class InferenceRouter:
    """One per process. Resolves task -> client, lazily, sharing clients across tasks
    on the same (provider, model, timeout) -- except `agent`, keyed per task. Warns about retired routing env vars at
    construction so every process reports them with zero per-daemon wiring."""

    def __init__(self, env: "dict | None" = None, path: "str | None" = None, *,
                 pool=None) -> None:
        self._env = os.environ if env is None else env
        # Only `agent` clients use it (they enqueue llm_jobs rows); without one an `agent`
        # route fails loud at first use, in build_inference_client.
        self._pool = pool
        self.routes = load_routing(self._env, path)
        self.limits = load_provider_limits(self._env, path)
        self.embedder_config = load_embedder_config(self._env, path)
        # Registers the budgets process-wide. Safe to construct many routers: they share
        # one registry, which is the point (the ingest process builds three).
        self._limiter = ProviderLimiter(self.limits)
        self._cache: "dict[tuple, object]" = {}
        for var in _RETIRED_ENV:
            if self._env.get(var):
                print(f"WARNING: {var} is set but no longer read; routing lives in "
                      "inference.toml", flush=True)

    def _client(self, route: TaskRoute, task: str):
        # `agent` clients carry the task name into the job row, so they are keyed per task;
        # every other tier shares one client per (provider, model, timeout) as before.
        key = (route.provider, route.model, route.timeout, route.effort,
               task if route.provider == "agent" else None)
        if key not in self._cache:
            client = build_inference_client(
                self._env, provider=route.provider, model=route.model,
                timeout=route.timeout, pool=self._pool, task=task, effort=route.effort)
            # Wrapped once, at cache-miss, so every consumer of this cache entry -- both
            # client_for() and embedder() -- inherits the cap with no call-site changes.
            # `local` has no budget by construction (config rejects the key), so
            # HTTPInferenceClient comes back bare and the daemons' isinstance/health()
            # preflight keeps working.
            self._cache[key] = self._limiter.wrap(route.provider, client)
        return self._cache[key]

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
        # and is never wrapped by the limiter: an embedding provider takes no
        # `concurrency`, and the limiter's proxy forwards completions only.
        config = self.embedder_config
        if config.provider == "local" and timeout is None:
            return self._client(self.routes["embed"], "embed")
        key = ("embed", timeout)
        if key not in self._cache:
            self._cache[key] = build_embedding_client(self._env, config, timeout=timeout)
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
