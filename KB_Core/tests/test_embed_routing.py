"""Routing for the embedder: which providers `embed` may name, what the remote provider's
block must hold, and the one config object the rest of the engine reads its embedder from.

Nothing here talks to a server or a database. The remote endpoint is `example.com`, which
is never contacted: a client is built, never called.
"""
import hashlib
import inspect
import re
from pathlib import Path

import pytest

import kb_core.inference_routing
from kb_core.config import Secret
from kb_core.config.cli import main as config_main
from kb_core.config.legacy import LEGACY_SOURCE_VARIABLES
from kb_core.embedding import (QUERY_INSTRUCTION, ConfidenceThresholds, EmbeddingIdentity,
                               instruct_query)
from kb_core.inference_routing import (
    EMBED, EMBED_ONLY_PROVIDERS, EMBED_PROVIDERS, TASKS, EmbedderConfig, InferenceRouter,
    RoutingError, TaskRoute, build_embedding_client, load_embedder_config,
    load_provider_limits, load_routing, local_embedder_config,
)
from kb_core.ingest.inference import HTTPInferenceClient
from kb_core.ingest.openai_embeddings import OpenAICompatibleEmbeddingClient
from kb_core.knowledge_base import CONFIDENCE_STRONG, CONFIDENCE_WEAK, LOCAL_CONFIDENCE

KEY = "not-a-real-key"
SHIPPED = Path(__file__).resolve().parents[1] / "inference.toml"

REMOTE = ('[provider.openai-compatible]\n'
          'url = "https://example.com/v1"\n'
          'model = "example-embed"\n'
          'api_key = { env = "KB_EMBED_API_KEY" }\n'
          'dimensions = 1024\n')


def _file(tmp_path, embed_provider="openai-compatible", block=REMOTE, embed_extra="",
          **task_overrides) -> str:
    """Write an inference.toml and return its path: every completion task routes `local`
    (or the provider named in `task_overrides`), `[task.embed]` routes `embed_provider`
    with `embed_extra` (whole `key = value` lines) after it, and `block` is appended."""
    tasks = "".join(
        f'[task.{name}]\nprovider = "{task_overrides.get(name, "local")}"\n'
        for name, spec in TASKS.items() if spec.kind != EMBED)
    path = tmp_path / "inference.toml"
    path.write_text(f'{tasks}[task.embed]\nprovider = "{embed_provider}"\n{embed_extra}{block}')
    return str(path)


def _without(key: str) -> str:
    """REMOTE with the line that sets `key` taken out."""
    lines = [line for line in REMOTE.splitlines() if not line.startswith(f"{key} =")]
    assert len(lines) == len(REMOTE.splitlines()) - 1, key
    return "\n".join(lines) + "\n"


def _setting(key: str, value: str) -> str:
    """REMOTE with the line that sets `key` replaced by `key = <value>`."""
    return _without(key) + f"{key} = {value}\n"


# ---- the default ------------------------------------------------------------------------

def test_the_shipped_default_is_the_local_embedder():
    config = load_embedder_config({}, path=str(SHIPPED))
    assert config == local_embedder_config()
    assert (config.provider, config.model, config.dimensions) == ("local", None, 1024)
    assert config.query_instruction == QUERY_INSTRUCTION
    assert config.query_instruction_version == "instructed-v1"
    assert config.thresholds == ConfidenceThresholds(strong=0.556, weak=0.512)
    assert (config.url, config.api_key) == (None, None)


def test_local_instruct_is_byte_identical():
    config = local_embedder_config()
    for q in ("pgvector rebuild", "a {brace} and a }{", "   ", ""):
        assert config.instruct(q) == instruct_query(q)


def test_the_local_thresholds_are_the_calibrated_pair():
    assert LOCAL_CONFIDENCE == ConfidenceThresholds(strong=CONFIDENCE_STRONG,
                                                    weak=CONFIDENCE_WEAK)
    assert local_embedder_config().thresholds is LOCAL_CONFIDENCE


def test_the_identity_and_the_thresholds_are_plain_immutable_values():
    identity = EmbeddingIdentity(provider="local", model="example-embed", dimensions=1024,
                                 query_instruction="")
    assert identity == EmbeddingIdentity("local", "example-embed", 1024, "")
    assert identity != EmbeddingIdentity("local", "another-embed", 1024, "")
    with pytest.raises(AttributeError):
        identity.model = "another-embed"
    with pytest.raises(AttributeError):
        ConfidenceThresholds(strong=0.7, weak=0.6).weak = 0.1


# ---- the remote provider ----------------------------------------------------------------

def test_embed_routes_to_the_remote_provider(tmp_path):
    path = _file(tmp_path)
    config = load_embedder_config({}, path=path)
    assert config == EmbedderConfig(
        provider="openai-compatible", model="example-embed", dimensions=1024,
        query_instruction="", query_instruction_version=None, thresholds=None,
        url="https://example.com/v1", api_key=Secret.env("KB_EMBED_API_KEY"),
        send_dimensions=True)
    assert config.instruct("tide tables") == "tide tables" and config.instruct("  ") is None
    assert load_routing({}, path=path)["embed"] == TaskRoute(
        provider="openai-compatible", model="example-embed")


def test_the_provider_kinds_are_named_once():
    assert EMBED_PROVIDERS == ("local", "openai-compatible")
    assert EMBED_ONLY_PROVIDERS == ("openai-compatible",)


def test_no_completion_task_may_route_to_the_embedding_provider(tmp_path):
    with pytest.raises(RoutingError, match=r"task\.doc_kind.*embedding"):
        load_routing({}, path=_file(tmp_path, doc_kind="openai-compatible"))


@pytest.mark.parametrize("provider", ["claude-cli", "anthropic", "agent"])
def test_embed_may_not_route_to_a_completion_provider(tmp_path, provider):
    with pytest.raises(RoutingError, match=r"task\.embed"):
        load_routing({}, path=_file(tmp_path, embed_provider=provider))


# Both halves of the kind rule name the task and the provider it was routed to. The provider
# is looked for after the file's name, so a word in the path the test runner chose can never
# stand in for it.
@pytest.mark.parametrize("provider", ["claude-cli", "claude-p", "anthropic", "agent"])
def test_a_refused_embed_route_names_the_task_and_the_provider(tmp_path, provider):
    path = _file(tmp_path, embed_provider=provider)
    named = (r"\[task\.embed\] in .*inference\.toml: .*"
             + re.escape(f"{provider} is a completion provider"))
    with pytest.raises(RoutingError, match=named) as caught:
        load_routing({}, path=path)
    # Still says where `embed` may go, so the message carries its own fix.
    assert "(local, openai-compatible)" in str(caught.value)
    for load in (load_embedder_config, InferenceRouter):
        with pytest.raises(RoutingError, match=named):
            load({}, path=path)


def test_a_refused_completion_route_names_the_task_and_the_provider(tmp_path):
    path = _file(tmp_path, concept_label="openai-compatible")
    named = (r"\[task\.concept_label\] in .*inference\.toml: "
             r"openai-compatible is an embedding provider")
    for load in (load_routing, load_embedder_config, InferenceRouter):
        with pytest.raises(RoutingError, match=named):
            load({}, path=path)


def test_remote_embed_needs_its_provider_block(tmp_path):
    with pytest.raises(RoutingError, match=r"provider\.openai-compatible"):
        load_routing({}, path=_file(tmp_path, block=""))


def test_task_embed_takes_no_model_with_the_remote_provider(tmp_path):
    with pytest.raises(RoutingError, match=r"task\.embed.*model"):
        load_routing({}, path=_file(tmp_path, embed_extra='model = "other"\n'))


# `match` is looked for after the file's name, so a word that happens to be in the path the
# test runner chose can never satisfy it.
@pytest.mark.parametrize("block, match", [
    (_without("url"), "url"),
    (_setting("url", '"ftp://example.com"'), "http"),
    (_setting("url", '"https://"'), "url"),
    (_setting("url", '"https://user:word@example.com/v1"'), "url"),
    (_setting("url", '"https://example.com/v1?version=1"'), "url"),
    (_without("model"), "model"),
    (_setting("model", '""'), "model"),
    (_without("dimensions"), "dimensions"),
    (_setting("dimensions", "768"), "1024"),
    (_setting("dimensions", "true"), "1024"),
    (_setting("dimensions", "1024.0"), "1024"),
    (_setting("api_key", '{ env = "" }'), "api_key"),
    (_setting("api_key", '{ env = "A", other = "B" }'), "api_key"),
    (REMOTE + 'query_instruction = "no placeholder"\n', r"\{q\}"),
    (REMOTE + 'query_instruction = "{q} {other}"\n', r"\{q\}"),
    (REMOTE + 'query_instruction = "query: {{q}}"\n', r"\{q\}"),   # a literal brace pair
    (REMOTE + 'query_instruction = 7\n', "query_instruction"),
    (REMOTE + 'confidence_strong = 0.6\n', "confidence_weak"),
    (REMOTE + 'confidence_weak = 0.6\n', "confidence_strong"),
    (REMOTE + 'confidence_strong = 0.5\nconfidence_weak = 0.6\n', "confidence_weak"),
    (REMOTE + 'confidence_strong = 1.5\nconfidence_weak = 0.6\n', "confidence_strong"),
    (REMOTE + 'confidence_strong = 0.7\nconfidence_weak = 0\n', "confidence_weak"),
    (REMOTE + 'confidence_strong = true\nconfidence_weak = 0.6\n', "confidence_strong"),
    (REMOTE + 'send_dimensions = "yes"\n', "send_dimensions"),
    (REMOTE + 'concurrency = 4\n', "concurrency"),
    (REMOTE + 'timeout = 30\n', "timeout"),
])
def test_each_provider_key_is_validated(tmp_path, block, match):
    path = _file(tmp_path, block=block)
    after_the_path = r"inference\.toml: .*" + match
    for load in (load_embedder_config, load_provider_limits):
        with pytest.raises(RoutingError, match=after_the_path):
            load({}, path=path)


def test_a_url_holding_a_credential_is_refused_without_being_echoed(tmp_path):
    block = _setting("url", '"https://user:not-a-real-key@example.com/v1"')
    with pytest.raises(RoutingError) as caught:
        load_embedder_config({}, path=_file(tmp_path, block=block))
    assert KEY not in str(caught.value)


def test_remote_thresholds_and_instruction_are_carried(tmp_path):
    block = REMOTE + ('confidence_strong = 0.7\nconfidence_weak = 0.6\n'
                      'query_instruction = "query: {q}"\nsend_dimensions = false\n')
    config = load_embedder_config({}, path=_file(tmp_path, block=block))
    assert config.thresholds == ConfidenceThresholds(strong=0.7, weak=0.6)
    assert config.instruct("x") == "query: x"
    assert config.query_instruction_version == (
        "custom-" + hashlib.sha256(b"query: {q}").hexdigest()[:12])
    assert config.send_dimensions is False


def test_the_local_instruction_keeps_its_marker_on_a_remote_provider(tmp_path):
    """The marker names the instruction, whoever embeds with it: a trace reader maps
    `instructed-v1` back to exactly this string."""
    block = REMOTE + 'query_instruction = """' + QUERY_INSTRUCTION + '"""\n'
    config = load_embedder_config({}, path=_file(tmp_path, block=block))
    assert config.query_instruction == QUERY_INSTRUCTION
    assert config.query_instruction_version == "instructed-v1"
    assert config.instruct("tide tables") == instruct_query("tide tables")


def test_a_valid_remote_block_is_checked_even_when_embed_is_local(tmp_path):
    config = load_embedder_config({}, path=_file(tmp_path, embed_provider="local"))
    assert config == local_embedder_config()
    bad = _file(tmp_path, embed_provider="local", block=_setting("dimensions", "768"))
    with pytest.raises(RoutingError, match="1024"):
        load_embedder_config({}, path=bad)


def test_provider_limits_report_no_cap_for_the_remote_provider(tmp_path):
    assert load_provider_limits({}, path=_file(tmp_path))["openai-compatible"] is None


# ---- the key ----------------------------------------------------------------------------

def test_a_key_typed_into_the_file_is_refused_without_being_echoed(tmp_path):
    block = REMOTE.replace('{ env = "KB_EMBED_API_KEY" }', '"not-a-real-key"')
    with pytest.raises(RoutingError, match="env") as caught:
        load_embedder_config({}, path=_file(tmp_path, block=block))
    assert "not-a-real-key" not in str(caught.value)


@pytest.mark.parametrize("table", ['{ value = "not-a-real-key" }',
                                   '{ env = "not-a-real-key" }'])
def test_a_key_typed_inside_the_table_is_not_echoed_either(tmp_path, table):
    """Under another key, or pasted where the variable's name belongs: a key is not the
    name of a variable (this one has hyphens), so it is refused before it can be printed
    as a reference."""
    with pytest.raises(RoutingError, match="api_key") as caught:
        load_embedder_config({}, path=_file(tmp_path, block=_setting("api_key", table)))
    assert KEY not in str(caught.value)


def test_the_embedder_config_prints_a_reference_not_a_key(tmp_path):
    config = load_embedder_config({"KB_EMBED_API_KEY": "not-a-real-key"}, path=_file(tmp_path))
    assert "not-a-real-key" not in repr(config) and "<secret:env KB_EMBED_API_KEY>" in repr(config)


def test_a_missing_key_variable_is_named(tmp_path):
    router = InferenceRouter({}, path=_file(tmp_path))
    with pytest.raises(RoutingError, match="KB_EMBED_API_KEY"):
        router.embedder()
    blank = InferenceRouter({"KB_EMBED_API_KEY": "  "}, path=_file(tmp_path))
    with pytest.raises(RoutingError, match="KB_EMBED_API_KEY"):
        blank.embedder()


def test_a_remote_block_without_a_key_builds_a_client(tmp_path):
    router = InferenceRouter({}, path=_file(tmp_path, block=_without("api_key")))
    assert router.embedder_config.api_key is None
    assert isinstance(router.embedder(), OpenAICompatibleEmbeddingClient)


def test_config_show_never_prints_the_embedder_key(monkeypatch, tmp_path, capsys):
    """The config command reads no routing file and no variable a secret names. This pins
    that it stays so: nobody later teaches `show` to print the embedder's block with its
    key resolved."""
    for name in ("KB_TENANT", "KB_EMBED_ENABLED", "KB_POLICY_CONFIG", "KB_INFERENCE_ROUTING",
                 "KB_ENRICHMENT_CONFIG", "KB_TICK_SECONDS", "KB_INGEST_RECEIVER",
                 "KB_INGEST_HOST", "KB_INGEST_PORT", "KB_INGEST_SECRET", "KB_MCP_TRANSPORT",
                 "KB_MCP_HOST", "KB_MCP_PORT", *LEGACY_SOURCE_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    path = _file(tmp_path)
    config = tmp_path / "kb.toml"
    config.write_text(f'[database]\nschema = "public"\n[files]\ninference = "{path}"\n')
    monkeypatch.chdir(tmp_path)     # nothing in the package directory is picked up
    monkeypatch.setenv("KB_CONFIG", str(config))
    monkeypatch.setenv("KB_EMBED_API_KEY", KEY)
    monkeypatch.setenv("KB_DATABASE_URL", "postgresql://unused")
    for args in (["show"], ["show", "--json"], ["check"]):
        assert config_main(args) == 0
        captured = capsys.readouterr()
        assert KEY not in captured.out and KEY not in captured.err


# ---- the router and the client factory --------------------------------------------------

def test_the_router_hands_out_the_raw_remote_client(tmp_path):
    router = InferenceRouter({"KB_EMBED_API_KEY": KEY}, path=_file(tmp_path))
    client = router.embedder()
    assert isinstance(client, OpenAICompatibleEmbeddingClient)
    assert router.embedder() is client
    assert router.embedder(timeout=15.0) is not client
    assert router.embedder(timeout=15.0) is router.embedder(timeout=15.0)
    assert router.embedder_config.provider == "openai-compatible"
    assert "embed→openai-compatible:example-embed" in router.describe()
    assert KEY not in repr(client)


def test_the_remote_client_is_built_from_the_config(tmp_path):
    env = {"KB_EMBED_API_KEY": KEY}
    config = load_embedder_config(env, path=_file(tmp_path))
    client = build_embedding_client(env, config)
    assert (client.provider, client.embed_model) == ("openai-compatible", "example-embed")
    assert client._endpoint == "https://example.com/v1/embeddings"
    assert (client._dimensions, client._timeout) == (1024, 60.0)
    assert build_embedding_client(env, config, timeout=15.0)._timeout == 15.0
    quiet = load_embedder_config(
        env, path=_file(tmp_path, block=REMOTE + "send_dimensions = false\n"))
    assert build_embedding_client(env, quiet)._dimensions is None


def test_a_timeout_builds_a_separate_local_client(tmp_path):
    router = InferenceRouter({}, path=_file(tmp_path, embed_provider="local", block=""))
    timed = router.embedder(timeout=15.0)
    assert isinstance(timed, HTTPInferenceClient)
    assert timed._timeout == 15.0
    assert timed is not router.embedder()
    assert router.embedder() is router.client_for("doc_kind")   # today's shared instance
    assert router.embedder_config == local_embedder_config()


def test_the_local_client_is_built_from_the_environment_it_was_given():
    client = build_embedding_client({"KB_INFERENCE_URL": "http://127.0.0.1:9/"},
                                    local_embedder_config(), timeout=5.0)
    assert isinstance(client, HTTPInferenceClient)
    assert (client._base, client._timeout) == ("http://127.0.0.1:9", 5.0)


# ---- the shipped file and its messages --------------------------------------------------

def test_the_commented_example_in_the_shipped_file_loads(tmp_path):
    text = SHIPPED.read_text()
    lines = text.splitlines()
    start = lines.index("# [provider.openai-compatible]")
    example = []
    for line in lines[start:]:
        if not line.strip():
            break
        assert line.startswith("# "), line
        example.append(line[2:])
    routed, count = re.subn(r'(\[task\.embed\]\nprovider = )"local"',
                            r'\1"openai-compatible"', text)
    assert count == 1                           # other tasks may route `local` too
    path = tmp_path / "inference.toml"
    path.write_text(routed + "\n" + "\n".join(example) + "\n")
    config = load_embedder_config({}, path=str(path))
    assert config.provider == "openai-compatible"
    assert config.url == "https://example.com/v1"


def test_the_shipped_file_shows_no_key_value():
    text = SHIPPED.read_text()
    assert KEY not in text
    assert re.findall(r"api_key\s*=\s*(.*)", text) == ['{ env = "KB_EMBED_API_KEY" }']


def test_no_routing_message_sends_the_reader_to_the_backfill_tool():
    assert "kb-embed-backfill" not in inspect.getsource(kb_core.inference_routing)
    assert "kb-embed-backfill" not in SHIPPED.read_text()
