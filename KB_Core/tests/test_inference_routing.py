"""inference_routing: the task table, the toml loader's two-way validation, the router."""
import pytest

from kb_core.ingest.inference import HTTPInferenceClient, client_identity
import itertools
import re
import tomllib

from kb_core.inference_routing import (
    COMPLETION, EMBED, EMBED_DIMENSIONS, RENDER_COMPLETION, RENDER_EMBED, TASKS,
    InferenceRouter, RoutingError, load_embedder_config,
    load_openai_endpoint, load_provider_limits, load_routing, render_routing,
)


# A complete, valid file covering every registered task (helper for mutations below).
def _valid_toml() -> str:
    lines = ['[provider.claude-cli]\nmodel = "claude-sonnet-5"\n']
    for name, spec in TASKS.items():
        provider = "local" if (spec.kind == EMBED or name in
                               ("doc_kind", "describe_entity", "merge_judge")) else "claude-cli"
        lines.append(f"[task.{name}]\nprovider = \"{provider}\"\n")
    return "\n".join(lines)


def _write(tmp_path, text):
    p = tmp_path / "inference.toml"
    p.write_text(text)
    return str(p)


def test_table_has_the_eleven_known_tasks():
    assert set(TASKS) == {
        "entity_gate", "discover_classes", "classify_memory", "extract_entities",
        "doc_kind", "describe_entity", "merge_judge", "meaning_gate",
        "concept_label", "curate_parse", "embed"}
    assert TASKS["embed"].kind == EMBED
    assert not hasattr(TASKS["embed"], "must_be_local")
    assert all(s.kind == COMPLETION for n, s in TASKS.items() if n != "embed")


def test_load_routing_happy_path(tmp_path):
    routes = load_routing({}, path=_write(tmp_path, _valid_toml()))
    assert routes["extract_entities"].provider == "claude-cli"
    # provider-default model flows onto claude-cli tasks
    assert routes["extract_entities"].model == "claude-sonnet-5"
    assert routes["doc_kind"].provider == "local"
    assert routes["doc_kind"].model is None


def test_missing_task_fails_loud(tmp_path):
    bad = _valid_toml().replace('[task.merge_judge]\nprovider = "local"\n', "")
    with pytest.raises(RoutingError, match="merge_judge"):
        load_routing({}, path=_write(tmp_path, bad))


def test_unknown_task_fails_loud(tmp_path):
    bad = _valid_toml() + '\n[task.summarize_everything]\nprovider = "local"\n'
    with pytest.raises(RoutingError, match="summarize_everything"):
        load_routing({}, path=_write(tmp_path, bad))


def test_unknown_key_in_block_fails_loud(tmp_path):
    bad = _valid_toml().replace('[task.doc_kind]\nprovider = "local"',
                                '[task.doc_kind]\nprovider = "local"\nmodle = "x"')
    with pytest.raises(RoutingError, match="modle"):
        load_routing({}, path=_write(tmp_path, bad))


def test_bad_provider_fails_loud(tmp_path):
    bad = _valid_toml().replace('[task.doc_kind]\nprovider = "local"',
                                '[task.doc_kind]\nprovider = "gemini"')
    with pytest.raises(RoutingError, match="gemini"):
        load_routing({}, path=_write(tmp_path, bad))


def test_embed_may_route_only_to_an_embedding_provider(tmp_path):
    bad = _valid_toml().replace('[task.embed]\nprovider = "local"',
                                '[task.embed]\nprovider = "claude-cli"')
    with pytest.raises(RoutingError, match="embed") as caught:
        load_routing({}, path=_write(tmp_path, bad))
    # The message names the provider `embed` was routed to, not only the task.
    assert "claude-cli is a completion provider" in str(caught.value)


def test_timeout_only_on_claude_cli_tasks(tmp_path):
    bad = _valid_toml().replace('[task.doc_kind]\nprovider = "local"',
                                '[task.doc_kind]\nprovider = "local"\ntimeout = 45')
    with pytest.raises(RoutingError, match="timeout"):
        load_routing({}, path=_write(tmp_path, bad))
    ok = _valid_toml().replace('[task.curate_parse]\nprovider = "claude-cli"',
                               '[task.curate_parse]\nprovider = "claude-cli"\ntimeout = 45')
    assert load_routing({}, path=_write(tmp_path, ok))["curate_parse"].timeout == 45


def test_per_task_model_beats_provider_default(tmp_path):
    ok = _valid_toml().replace(
        '[task.concept_label]\nprovider = "claude-cli"',
        '[task.concept_label]\nprovider = "claude-cli"\nmodel = "claude-fable-5"')
    assert load_routing({}, path=_write(tmp_path, ok))["concept_label"].model == "claude-fable-5"


def test_local_provider_block_takes_no_model(tmp_path):
    bad = '[provider.local]\nmodel = "gemma4:26b"\n\n' + _valid_toml()
    with pytest.raises(RoutingError, match="local"):
        load_routing({}, path=_write(tmp_path, bad))


def test_missing_file_names_the_path(tmp_path):
    with pytest.raises(RoutingError, match="nowhere"):
        load_routing({}, path=str(tmp_path / "nowhere" / "inference.toml"))


def test_router_caches_clients_across_tasks(tmp_path):
    router = InferenceRouter({}, path=_write(tmp_path, _valid_toml()))
    a = router.client_for("entity_gate")       # claude-cli:claude-sonnet-5
    b = router.client_for("classify_memory")   # same tier -> same instance
    assert a is b
    local = router.client_for("doc_kind")
    assert isinstance(local, HTTPInferenceClient)
    assert local is not a
    assert router.embedder() is local          # embed is local too -> shared instance


def test_router_is_lazy(tmp_path):
    router = InferenceRouter({}, path=_write(tmp_path, _valid_toml()))
    assert router._cache == {}                 # nothing built until first client_for


def test_client_for_rejects_embed_and_unknown(tmp_path):
    router = InferenceRouter({}, path=_write(tmp_path, _valid_toml()))
    with pytest.raises(RoutingError, match="embed"):
        router.client_for("embed")
    with pytest.raises(RoutingError, match="no_such_task"):
        router.client_for("no_such_task")


def test_retired_env_vars_warn_once_each(tmp_path, engine_log):
    InferenceRouter({"KB_INFERENCE_PROVIDER": "claude-cli",
                     "KB_CONCEPT_LABEL_MODEL": "claude-sonnet-5"},
                    path=_write(tmp_path, _valid_toml()))
    assert sorted(engine_log("kb_core.inference_routing")) == [
        ("WARNING", f"WARNING: {variable} is set but no longer read; routing lives in "
                    "inference.toml")
        for variable in ("KB_CONCEPT_LABEL_MODEL", "KB_INFERENCE_PROVIDER")]


def test_describe_lists_every_task(tmp_path):
    router = InferenceRouter({}, path=_write(tmp_path, _valid_toml()))
    text = router.describe()
    for name in TASKS:
        assert name in text
    assert "extract_entities→claude-cli:claude-sonnet-5" in text


def test_repo_inference_toml_is_valid_and_complete():
    """The keystone: the COMMITTED file passes the full preflight, so CI pins the file
    and the TASKS table together — neither can drift without the other."""
    from pathlib import Path
    repo_file = Path(__file__).resolve().parents[1] / "inference.toml"
    routes = load_routing({}, path=str(repo_file))
    assert set(routes) == set(TASKS)
    assert routes["extract_entities"].provider == "claude-cli"   # routed off the local model
    assert routes["embed"].provider == "local"


# What the two routing files in this directory resolve to, written out. An install with no
# kb.toml reads the first as shipped in the wheel, and a tenant daemon reads the second,
# so a change to either file, or to how an unchanged file is parsed, changes what running
# installs do at their next upgrade. These literals make that a decision somebody takes
# here, in a diff, and never a side effect of work on the loader.
_SHIPPED_ROUTES = (
    "classify_memory→claude-cli:claude-haiku-4-5-20251001 [≤8], "
    "concept_label→claude-cli:claude-sonnet-5 [≤8], "
    "curate_parse→claude-cli:claude-haiku-4-5-20251001 [≤8], "
    "describe_entity→claude-cli:claude-haiku-5-5 [≤8], "
    "discover_classes→claude-cli:claude-haiku-4-5-20251001 [≤8], "
    "doc_kind→claude-cli:claude-haiku-5-5 [≤8], "
    "embed→local, "
    "entity_gate→claude-cli:claude-haiku-4-5-20251001 [≤8], "
    "extract_entities→claude-cli:claude-haiku-5-5@xhigh [≤8], "
    "meaning_gate→claude-cli:claude-haiku-5-5 [≤8], "
    "merge_judge→claude-cli:claude-haiku-5-5 [≤8]")
_TENANT_ROUTES = (
    "classify_memory→agent [≤8], concept_label→agent [≤8], curate_parse→agent [≤8], "
    "describe_entity→agent [≤8], discover_classes→agent [≤8], doc_kind→agent [≤8], "
    "embed→local, entity_gate→agent [≤8], extract_entities→agent [≤8], "
    "meaning_gate→agent [≤8], merge_judge→agent [≤8]")


def _beside_the_package(name: str) -> str:
    from pathlib import Path
    return str(Path(__file__).resolve().parents[1] / name)


def test_the_shipped_routing_resolves_to_exactly_what_it_did():
    path = _beside_the_package("inference.toml")
    assert InferenceRouter({}, path=path).describe() == _SHIPPED_ROUTES
    assert load_provider_limits({}, path) == {"claude-cli": 8, "anthropic": None}
    routes = load_routing({}, path=path)
    # No task of the shipped file states a time limit, and only one states an effort.
    assert {name: route.timeout for name, route in routes.items()} == dict.fromkeys(TASKS)
    assert ({name: route.effort for name, route in routes.items() if route.effort}
            == {"extract_entities": "xhigh"})


def test_the_tenant_routing_resolves_to_exactly_what_it_did():
    path = _beside_the_package("inference.tenant.toml")
    assert InferenceRouter({}, path=path).describe() == _TENANT_ROUTES
    assert load_provider_limits({}, path) == {"agent": 8}
    routes = load_routing({}, path=path)
    waits = dict.fromkeys((name for name in TASKS if name != "embed"), 600.0)
    waits["curate_parse"] = 60
    waits["embed"] = None
    assert {name: route.timeout for name, route in routes.items()} == waits
    assert all(route.model is None and route.effort is None for route in routes.values())


def _with_cap(text: str, cap: str) -> str:
    """Replace the [provider.claude-cli] block's body with a concurrency line added."""
    return text.replace('[provider.claude-cli]\nmodel = "claude-sonnet-5"\n',
                        f'[provider.claude-cli]\nmodel = "claude-sonnet-5"\n{cap}\n')


def test_provider_limits_absent_is_none(tmp_path):
    limits = load_provider_limits({}, path=_write(tmp_path, _valid_toml()))
    assert limits["claude-cli"] is None


def test_provider_limits_reads_concurrency(tmp_path):
    ok = _with_cap(_valid_toml(), "concurrency = 8")
    assert load_provider_limits({}, path=_write(tmp_path, ok))["claude-cli"] == 8


@pytest.mark.parametrize("value", ["0", "-1", '"eight"', "2.5", "true"])
def test_bad_concurrency_fails_loud(tmp_path, value):
    bad = _with_cap(_valid_toml(), f"concurrency = {value}")
    with pytest.raises(RoutingError, match="integer >= 1"):
        load_provider_limits({}, path=_write(tmp_path, bad))


def test_concurrency_on_local_fails_loud(tmp_path):
    bad = _valid_toml() + '\n[provider.local]\nconcurrency = 2\n'
    with pytest.raises(RoutingError, match="KB_INFERENCE_MAX_CONCURRENCY"):
        load_provider_limits({}, path=_write(tmp_path, bad))


def test_local_still_rejects_a_model(tmp_path):
    bad = _valid_toml() + '\n[provider.local]\nmodel = "gemma"\n'
    with pytest.raises(RoutingError, match="takes no model"):
        load_provider_limits({}, path=_write(tmp_path, bad))


def test_unknown_provider_key_still_fails_loud(tmp_path):
    bad = _with_cap(_valid_toml(), "concurency = 8")   # typo
    with pytest.raises(RoutingError, match="concurency"):
        load_provider_limits({}, path=_write(tmp_path, bad))


def test_load_routing_ignores_the_concurrency_key(tmp_path):
    """load_routing's contract is unchanged — same dict, same TaskRoute fields."""
    ok = _with_cap(_valid_toml(), "concurrency = 8")
    routes = load_routing({}, path=_write(tmp_path, ok))
    assert routes["extract_entities"].model == "claude-sonnet-5"
    assert set(routes) == set(TASKS)


def test_local_client_is_never_wrapped(tmp_path):
    """The health preflight in analysis/daemon.py and ingest/daemon.py branches on
    isinstance(c, HTTPInferenceClient); a proxy would silently disable it."""
    ok = _with_cap(_valid_toml(), "concurrency = 4")
    router = InferenceRouter({}, path=_write(tmp_path, ok))
    local = router.client_for("doc_kind")
    assert isinstance(local, HTTPInferenceClient)
    assert router.embedder() is local


def test_gated_claude_cli_client_is_wrapped(tmp_path):
    ok = _with_cap(_valid_toml(), "concurrency = 4")
    router = InferenceRouter({}, path=_write(tmp_path, ok))
    gated = router.client_for("extract_entities")
    assert not isinstance(gated, HTTPInferenceClient)
    assert hasattr(gated, "_sem")


def test_two_routers_in_one_process_share_one_budget(tmp_path):
    """The ingest daemon builds three routers; they must not each get their own cap."""
    path = _write(tmp_path, _with_cap(_valid_toml(), "concurrency = 4"))
    a = InferenceRouter({}, path=path).client_for("extract_entities")
    b = InferenceRouter({}, path=path).client_for("entity_gate")
    assert a._sem is b._sem


def test_two_models_on_one_provider_share_one_budget(tmp_path):
    """Sonnet and Haiku are different clients but one subscription."""
    ok = _with_cap(_valid_toml(), "concurrency = 4").replace(
        '[task.concept_label]\nprovider = "claude-cli"\n',
        '[task.concept_label]\nprovider = "claude-cli"\nmodel = "claude-haiku-4-5-20251001"\n')
    router = InferenceRouter({}, path=_write(tmp_path, ok))
    sonnet = router.client_for("extract_entities")
    haiku = router.client_for("concept_label")
    assert sonnet is not haiku          # different (provider, model) -> different clients
    assert sonnet._sem is haiku._sem    # ...one budget


def test_describe_shows_the_cap(tmp_path):
    ok = _with_cap(_valid_toml(), "concurrency = 8")
    text = InferenceRouter({}, path=_write(tmp_path, ok)).describe()
    assert "extract_entities→claude-cli:claude-sonnet-5 [≤8]" in text
    assert "doc_kind→local" in text and "doc_kind→local [≤" not in text


def test_gated_client_keeps_a_usable_identity(tmp_path):
    """_GatedClient must forward provider/model, or
    client_identity() -- the enrichment provenance read in ingest/inference.py, consumed
    by ingest/llm.py's `used` set for the enrichment_done ingest-log detail -- goes blank
    for every gated client, since every enrichment pass now routes through claude-cli."""
    ok = _with_cap(_valid_toml(), "concurrency = 4")
    router = InferenceRouter({}, path=_write(tmp_path, ok))
    gated = router.client_for("extract_entities")
    assert client_identity(gated) is not None
    assert client_identity(gated) == client_identity(gated._inner)


def test_gated_client_is_cached_not_rebuilt_per_call(tmp_path):
    """wrap() runs once at cache-miss inside _client(), not on
    every client_for() call. Two tasks sharing one (provider, model, timeout) route must
    get back the identical wrapped object -- if wrap() moved to run per return instead,
    every other test here would still pass (they don't check identity of a gated client
    across two client_for() calls on the same route)."""
    ok = _with_cap(_valid_toml(), "concurrency = 4")
    router = InferenceRouter({}, path=_write(tmp_path, ok))
    a = router.client_for("extract_entities")
    b = router.client_for("entity_gate")   # same route: claude-cli:claude-sonnet-5
    assert a is b


# --- per-task effort (claude-cli only) -------------------------------------------------

def test_effort_is_forwarded_only_on_claude_cli_tasks(tmp_path):
    bad = _valid_toml().replace('[task.doc_kind]\nprovider = "local"',
                                '[task.doc_kind]\nprovider = "local"\neffort = "high"')
    with pytest.raises(RoutingError, match="effort"):
        load_routing({}, path=_write(tmp_path, bad))
    ok = _valid_toml().replace('[task.extract_entities]\nprovider = "claude-cli"',
                               '[task.extract_entities]\nprovider = "claude-cli"\n'
                               'effort = "xhigh"')
    routes = load_routing({}, path=_write(tmp_path, ok))
    assert routes["extract_entities"].effort == "xhigh"
    assert routes["curate_parse"].effort is None


def test_effort_must_be_a_known_level(tmp_path):
    bad = _valid_toml().replace('[task.extract_entities]\nprovider = "claude-cli"',
                                '[task.extract_entities]\nprovider = "claude-cli"\n'
                                'effort = "enormous"')
    with pytest.raises(RoutingError, match="effort"):
        load_routing({}, path=_write(tmp_path, bad))


def test_tasks_with_different_effort_do_not_share_a_client(tmp_path):
    toml = _valid_toml().replace('[task.extract_entities]\nprovider = "claude-cli"',
                                 '[task.extract_entities]\nprovider = "claude-cli"\n'
                                 'effort = "xhigh"')
    router = InferenceRouter({}, path=_write(tmp_path, toml))
    assert router.client_for("extract_entities") is not router.client_for("curate_parse")
    assert "extract_entities→claude-cli:claude-sonnet-5@xhigh" in router.describe()


# ---- render_routing: the one writer of the format ---------------------------------------

_URL = "https://llm.example.com/v1"
_KEY_VARIABLE = "ORCHARD_LLM_API_KEY"
_COMPLETION_TASKS = tuple(name for name, spec in TASKS.items() if spec.kind == COMPLETION)

# Every arrangement the renderer writes: three places for the completion tasks, two for
# the embedder, with and without a key variable, with and without the passes-off note.
_RENDERINGS = [
    pytest.param(completion, embed, key, passes_off,
                 id=f"{completion}+{embed}{'+key' if key else ''}{'+off' if passes_off else ''}")
    for completion, embed, key, passes_off in itertools.product(
        RENDER_COMPLETION, RENDER_EMBED, (None, _KEY_VARIABLE), (False, True))
]


def _render(completion, embed, key=None, passes_off=False) -> str:
    remote = "openai-compatible" in (completion, embed)
    return render_routing(
        completion=completion, embed=embed, url=_URL if remote else None,
        api_key_env=key if remote else None,
        completion_model="example-chat" if completion == "openai-compatible" else None,
        embed_model="example-embed" if embed == "openai-compatible" else None,
        passes_off=passes_off)


def test_the_renderer_offers_three_completion_providers_and_two_embedders():
    assert RENDER_COMPLETION == ("claude-cli", "anthropic", "openai-compatible")
    assert RENDER_EMBED == ("local", "openai-compatible")
    assert len(_RENDERINGS) == 24


@pytest.mark.parametrize("completion,embed,key,passes_off", _RENDERINGS)
def test_every_rendering_loads_and_routes_every_task_as_asked(tmp_path, completion, embed,
                                                             key, passes_off):
    """What the renderer writes is read back by the loaders a daemon uses, from a file:
    every task has its block, each kind goes where it was sent, and the one endpoint
    block serves whichever kinds were sent to it."""
    text = _render(completion, embed, key, passes_off)
    path = _write(tmp_path, text)
    remote = "openai-compatible" in (completion, embed)
    env = {key: "fake-key-for-tests-0000"} if key and remote else {}

    routes = load_routing(env, path=path)
    assert set(routes) == set(TASKS)
    assert {routes[name].provider for name in _COMPLETION_TASKS} == {completion}
    assert routes["embed"].provider == embed
    assert all(route.timeout is None for route in routes.values())

    config = load_embedder_config(env, path)
    endpoint = load_openai_endpoint(env, path)
    if embed == "openai-compatible":
        assert (config.provider, config.url, config.model, config.dimensions) == (
            "openai-compatible", _URL, "example-embed", EMBED_DIMENSIONS)
        assert routes["embed"].model == "example-embed"
    else:
        # The local embedder, exactly as the shipped file configures it.
        assert config == load_embedder_config({}, _beside_the_package("inference.toml"))
        assert config.provider == "local" and routes["embed"].model is None
    if remote:
        assert endpoint.url == _URL
        assert (endpoint.api_key.env_name if endpoint.api_key else None) == key
    else:
        assert endpoint is None and "[provider.openai-compatible]" not in text
    if completion == "openai-compatible":
        assert endpoint.completion_model == "example-chat"
        assert {routes[name].model for name in _COMPLETION_TASKS} == {"example-chat"}
        assert {routes[name].effort for name in _COMPLETION_TASKS} == {None}

    # A router is built from it without a client being made or anything being asked.
    assert set(InferenceRouter(env, path=path).routes) == set(TASKS)
    # The note about the passes is a comment, and only where it was asked for.
    assert ("llm_passes" in text) is passes_off
    assert tomllib.loads(text) == tomllib.loads(_render(completion, embed, key))


@pytest.mark.parametrize("embed", RENDER_EMBED)
def test_the_claude_cli_rendering_is_the_shipped_routing_task_for_task(tmp_path, embed):
    """The models, the effort and the cap are read from the engine's shipped file, so a
    file rendered for the `claude` command-line tool routes every completion task exactly
    as the shipped one does."""
    shipped = _beside_the_package("inference.toml")
    path = _write(tmp_path, _render("claude-cli", embed))
    routes, shipped_routes = load_routing({}, path=path), load_routing({}, path=shipped)
    for name in _COMPLETION_TASKS:
        assert routes[name] == shipped_routes[name], name
    assert load_provider_limits({}, path)["claude-cli"] == 8 \
        == load_provider_limits({}, shipped)["claude-cli"]
    if embed == "local":
        assert InferenceRouter({}, path=path).describe() == \
            InferenceRouter({}, path=shipped).describe() == _SHIPPED_ROUTES


@pytest.mark.parametrize("embed", RENDER_EMBED)
def test_the_anthropic_rendering_holds_no_effort_and_says_so_on_the_task_that_had_one(
        tmp_path, embed):
    """`effort` is a flag of the `claude` command-line tool and the loader refuses it on
    any other provider, so the rendering for the API has none. The one shipped task that
    runs at an effort carries a comment saying what it runs at here."""
    text = _render("anthropic", embed)
    assert not re.search(r"^effort\s*=", text, flags=re.MULTILINE)
    data = tomllib.loads(text)
    assert all("effort" not in block for block in data["task"].values())
    assert "claude-cli" not in data.get("provider", {})

    blocks = {name: body for name, body in re.findall(
        r"^\[task\.(\w+)\]\n(.*?)(?=^\[|\Z)", text, flags=re.DOTALL | re.MULTILINE)}
    assert set(blocks) == set(TASKS)
    comment = ('# The routing shipped with the engine runs this task at effort "xhigh" on\n'
               "# claude-cli. The anthropic provider takes no effort setting, so here it runs\n"
               "# at the provider's default.\n")
    assert comment in blocks["extract_entities"]
    # The only other comment inside a block is the one a local embed route carries.
    assert [name for name, body in blocks.items() if "#" in body] == [
        "extract_entities", *(["embed"] if embed == "local" else [])]

    shipped = load_routing({}, path=_beside_the_package("inference.toml"))
    routes = load_routing({}, path=_write(tmp_path, text))
    for name in _COMPLETION_TASKS:
        assert (routes[name].provider, routes[name].model, routes[name].effort) == (
            "anthropic", shipped[name].model, None), name


@pytest.mark.parametrize("completion", RENDER_COMPLETION)
def test_a_local_embed_route_says_in_the_file_that_it_leads_to_no_installed_server(completion):
    """`kb init --embed none` writes `[task.embed] provider = "local"`, because the file
    must name every task. That is the engine's own inference server, which an installed
    package does not bring: the reader who later sets `[embedding] enabled = true` would
    get a route to a server they do not have. So the block carries a comment that says
    so, that the route is unused while embedding is off, and which command names an
    endpoint instead. A route to an endpoint carries no such comment."""
    text = _render(completion, "local")
    *said, route = text.split("[task.embed]\n")[1].strip().splitlines()
    assert route == 'provider = "local"'
    assert len(said) == 6 and all(line.startswith("# ") for line in said)
    said = " ".join(line[2:] for line in said)
    assert "not part of an installed package" in said
    assert "not used while [embedding] enabled is false in kb.toml" in said
    assert "`kb init --embed openai-compatible`" in said and "--embed-model" in said

    remote = _render(completion, "openai-compatible")
    assert "not part of an installed package" not in remote
    assert "[embedding] enabled" not in remote


def test_no_rendering_holds_a_key_value_and_a_key_is_never_taken_for_a_variable_name():
    """A routing file names the variable a key is read from. A value handed in the
    variable's place is refused, in a message that does not repeat it."""
    for completion, embed in itertools.product(RENDER_COMPLETION, RENDER_EMBED):
        text = _render(completion, embed, _KEY_VARIABLE)
        keys = re.findall(r"^api_key\s*=\s*(.*)$", text, flags=re.MULTILINE)
        remote = "openai-compatible" in (completion, embed)
        assert keys == (['{ env = "ORCHARD_LLM_API_KEY" }'] if remote else [])
        assert "api_key" not in _render(completion, embed)

    for typed in ("fake-key-for-tests-0000", "not a name", "", "A=B", 'X" }\nurl = "'):
        with pytest.raises(ValueError) as refused:
            render_routing(completion="openai-compatible", embed="local", url=_URL,
                           api_key_env=typed, completion_model="example-chat")
        assert "name of an environment variable" in str(refused.value)
        assert not typed or typed not in str(refused.value)


def test_the_renderer_refuses_an_arrangement_it_cannot_write():
    ok = dict(completion="openai-compatible", embed="openai-compatible", url=_URL,
              completion_model="example-chat", embed_model="example-embed")
    assert "[provider.openai-compatible]" in render_routing(**ok)
    for change, said in (({"completion": "local"}, "completion must be one of"),
                         ({"completion": "agent"}, "completion must be one of"),
                         ({"embed": "anthropic"}, "embed must be one of"),
                         ({"url": None}, "needs its url"),
                         ({"url": "  "}, "needs its url"),
                         ({"completion_model": None}, "need completion_model"),
                         ({"embed_model": ""}, "needs embed_model")):
        with pytest.raises(ValueError, match=said):
            render_routing(**{**ok, **change})
    # What a provider does not use is not asked for.
    assert "[provider.openai-compatible]" not in render_routing(
        completion="claude-cli", embed="local")
    assert "completion_model" not in render_routing(
        completion="anthropic", embed="openai-compatible", url=_URL, embed_model="example-embed")


def test_an_address_or_a_model_cannot_end_its_string_and_start_a_key(tmp_path):
    """A quote or a line break typed into an address stays inside the string."""
    odd = 'https://llm.example.com/v1"\napi_key = "typed'
    text = render_routing(completion="openai-compatible", embed="local", url=odd,
                          completion_model='chat"\n[task.nope]')
    block = tomllib.loads(text)["provider"]["openai-compatible"]
    assert block == {"url": odd, "completion_model": 'chat"\n[task.nope]'}
    assert set(tomllib.loads(text)["task"]) == set(TASKS)


def test_a_query_instruction_is_written_for_the_endpoint_and_reads_back_whole(tmp_path):
    """The engine's own instruction holds a line break and the placeholder: written into
    the endpoint's block it reads back byte for byte, and the loader knows it by its
    version. Without one the block has no such line, and an embedder that is not the
    endpoint is given none."""
    from kb_core.embedding import QUERY_INSTRUCTION, QUERY_INSTRUCTION_VERSION

    ok = dict(completion="claude-cli", embed="openai-compatible", url=_URL,
              embed_model="example-embed")
    for instruction in (QUERY_INSTRUCTION, 'A "quoted"\tline\n[task.nope]\n{q}'):
        path = _write(tmp_path, render_routing(**ok, query_instruction=instruction))
        config = load_embedder_config({}, path)
        assert config.query_instruction == instruction
        if instruction is QUERY_INSTRUCTION:
            assert config.query_instruction_version == QUERY_INSTRUCTION_VERSION
            assert config.thresholds is None

    assert "query_instruction" not in render_routing(**ok)
    assert "query_instruction" not in render_routing(
        completion="openai-compatible", embed="local", url=_URL,
        completion_model="example-chat", query_instruction=QUERY_INSTRUCTION)


def test_the_renderer_reads_the_engine_s_shipped_routing_and_no_other(tmp_path, monkeypatch):
    """Not the working directory's file and not the one `KB_INFERENCE_ROUTING` names: what
    is rendered is what the engine ships, whatever this install routes with."""
    from kb_core import defaults

    here = tmp_path / "here"
    here.mkdir()
    (here / "inference.toml").write_text(
        "".join(f'[task.{name}]\nprovider = "local"\n' for name in TASKS))
    monkeypatch.chdir(here)
    monkeypatch.setenv("KB_INFERENCE_ROUTING", str(here / "inference.toml"))
    assert 'model = "claude-haiku-5-5"\neffort = "xhigh"' in _render("claude-cli", "local")

    # The copy packaged in an installed wheel is the one read when there is one.
    packaged = tmp_path / "_defaults"
    packaged.mkdir()
    (packaged / "inference.toml").write_text(
        '[provider.claude-cli]\nconcurrency = 3\n'
        + "".join(f'[task.{name}]\nprovider = "{"local" if spec.kind == EMBED else "claude-cli"}"\n'
                  + ('model = "example-model"\n' if spec.kind == COMPLETION else "")
                  for name, spec in TASKS.items()))
    monkeypatch.setattr(defaults, "packaged_dir", lambda: packaged)
    text = _render("claude-cli", "local")
    assert "concurrency = 3" in text and text.count('model = "example-model"') == 10
    assert "effort" not in text

    monkeypatch.setattr(defaults, "packaged_dir", lambda: None)
    monkeypatch.setattr(defaults, "checkout_dir", lambda: None)
    with pytest.raises(RoutingError, match="shipped with the engine is not found"):
        _render("claude-cli", "local")
