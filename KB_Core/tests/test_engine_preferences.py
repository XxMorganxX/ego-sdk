"""How a config's preferences reach the engine, and what is refused on the way.

`Engine.kb` is the one place a config's `[preferences]` enter a process: it adds the
install's categories to the policy, checks that every set preference has a place to
render in the prompts this install will actually send, and builds the `KnowledgeBase`
with them. The daemons build their enrichment passes with the preferences of that same
`KnowledgeBase`, so one process never sends two versions of a prompt.

An engine with nothing set does none of this: it reads no enrichment or prompt file to
build its `KnowledgeBase` and passes the keywords it always passed.

Every test starts with the variables that feed a config removed and in an empty working
directory, so no `./policy.toml` is a developer's own."""
from __future__ import annotations

import ast
import builtins
import pathlib
from types import SimpleNamespace

import pytest

import kb_core.preferences as engine_preferences
from kb_core import engine as engine_module
from kb_core.analysis import daemon as analysis_daemon
from kb_core.config import Database, EngineConfig, Enrichment, Preferences, Secret
from kb_core.ingest import daemon as ingest_daemon
from kb_core.ingest.llm import load_passes
from kb_core.policy import DEFAULT_CATEGORIES, Policy, Taxonomy
from kb_core.preferences import (
    CONCEPT_FRAME,
    PreferenceError,
    effective_policy,
    render_examples_block,
)
from tests.conftest import TEST_DATABASE_URL
from tests.prompt_fixtures import (
    CLEANED_VARIABLES,
    EXAMPLE_PREFERENCES_TOML,
    OVERLAY_FILES,
    ROOT,
    example_preferences,
    recorded,
    write_overlay,
)
from tests.test_reanalysis_daemon import _FakeListener, _FakeWorker

Engine = engine_module.Engine

EMPHASIS = ("In this knowledge base these kinds of thing matter most: customer accounts, "
            "product features.")
INCIDENT_LINE = "  incident — a dated outage or service problem"
EXAMPLE_KINDS = "support ticket, call notes, runbook"


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    engine_module._REPORTED.clear()
    yield
    engine_module._REPORTED.clear()


# The hosts of these tests run the LLM passes, and a `kb.toml` has to say so: left out,
# the passes are off, and a preference then has nowhere to render.
_PASSES_ON = "[enrichment]\nllm_passes = true\n"


def _kb_toml(tmp_path, body: str, files: str = ""):
    """A `kb.toml` with the LLM passes on, unless `body` has an `[enrichment]` table of
    its own."""
    path = tmp_path / "kb.toml"
    switch = "" if "[enrichment]" in body else _PASSES_ON
    path.write_text('[database]\nschema = "public"\n' + files + switch + body,
                    encoding="utf-8")
    return path


def _open(tmp_path, pool, body: str, *, policy=None, files: str = "", env=None):
    path = _kb_toml(tmp_path, body, files)
    return Engine.open(pool=pool, policy=policy,
                       env={"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(path),
                            **(env or {})})


def _policy_file(tmp_path, text: str) -> str:
    """Write `policy.toml` and return the `[files]` text that names it."""
    (tmp_path / "policy.toml").write_text(text, encoding="utf-8")
    return '[files]\npolicy = "policy.toml"\n'


def _plain_engine(pool):
    return Engine.open(pool=pool, env={"KB_DATABASE_URL": TEST_DATABASE_URL})


def _by_name(passes) -> dict:
    return {p.name: p for p in passes}


# ---- the customised prompts ------------------------------------------------------------

def test_an_engine_opened_with_a_config_resolves_the_customised_concept_prompt(tmp_path, pool):
    engine = _open(tmp_path, pool, EXAMPLE_PREFERENCES_TOML)
    text = engine.kb.prompt("concept_judge.system.md")
    assert "name: 2-5 concrete words" in text
    assert "the customer problem and the product area involved" in text
    assert CONCEPT_FRAME in text
    assert engine.kb.preferences == example_preferences()
    assert engine.config_file == (tmp_path / "kb.toml").resolve()

    plain = _plain_engine(pool)
    assert plain.kb.prompt("concept_judge.system.md") == \
        recorded("prompt_texts.json")["files"]["plain"]["concept_judge.system.md"]
    assert plain.kb.preferences == Preferences()
    assert plain.config_file is None


def test_a_category_renders_in_extraction_and_gives_its_class_that_kind(tmp_path, pool, kb):
    engine = _open(tmp_path, pool, EXAMPLE_PREFERENCES_TOML)
    passes = _by_name(load_passes(engine.env, engine.kb.policy, engine.kb.preferences))
    system = passes["extract_entities"].system
    assert INCIDENT_LINE in system
    assert system.index(INCIDENT_LINE) > system.index("  system — ")
    assert engine.kb.policy.taxonomy.kind_for("incident") == "event"

    entity = engine.kb.upsert_entity_class("incident", active=True)
    with pool.connection() as conn:
        row = conn.execute("SELECT kind FROM entities WHERE node_id = %s",
                           (entity.node.id,)).fetchone()
    assert row["kind"] == "event"


# ---- the daemons -----------------------------------------------------------------------

def test_the_daemons_build_their_passes_with_the_kb_preferences(tmp_path, pool, routing_toml,
                                                                monkeypatch):
    monkeypatch.setattr(ingest_daemon, "_preflight_inference", lambda _client, _url: None)
    routing = {"KB_INFERENCE_ROUTING": routing_toml, "KB_INFERENCE_URL": "http://127.0.0.1:9"}

    engine = _open(tmp_path, pool, EXAMPLE_PREFERENCES_TOML, env=routing)
    kb = engine.kb
    enricher = ingest_daemon._build_enrichers(engine.env, phase="enrich", policy=kb.policy,
                                              pool=pool, kb=kb)[0]
    passes = _by_name(enricher._passes)
    assert EMPHASIS in passes["extract_entities"].system
    assert INCIDENT_LINE in passes["extract_entities"].system
    assert EXAMPLE_KINDS in passes["doc_kind"].system

    plain = Engine.open(pool=pool, env={"KB_DATABASE_URL": TEST_DATABASE_URL, **routing})
    plain_enricher = ingest_daemon._build_enrichers(
        plain.env, phase="enrich", policy=plain.kb.policy, pool=pool, kb=plain.kb)[0]
    expected = {p["name"]: p["system"] for p in recorded("prompt_texts.json")["passes"]["plain"]
                if p["phase"] == "enrich"}
    assert {p.name: p.system for p in plain_enricher._passes} == expected

    # The re-analysis daemon asks for its passes with the KnowledgeBase's own preferences.
    stand_in = SimpleNamespace(
        policy=effective_policy(Policy(), example_preferences()),
        preferences=example_preferences(),
        active_class_hash=lambda: "c", doc_kind_vocab_hash=lambda: "k",
        adopt_vocabulary_cursors=lambda **_kw: 0)
    environ = {"KB_DATABASE_URL": "postgresql://unused", "KB_REANALYZE_PERIOD": "0"}
    calls = []
    named = [SimpleNamespace(name=n) for n in ("entity_gate", "extract_entities", "doc_kind")]

    def recorder(*args):
        calls.append(args)
        return named

    monkeypatch.setattr(analysis_daemon.os, "environ", environ)
    monkeypatch.setattr(analysis_daemon.sys, "argv", ["kb-mcp-reanalyzed"])
    monkeypatch.setattr(engine_module, "open_pool", lambda _dsn: object())
    monkeypatch.setattr(engine_module, "migrate_pool", lambda _pool: None)
    monkeypatch.setattr(engine_module, "default_registry", lambda: object())
    monkeypatch.setattr(engine_module, "KnowledgeBase", lambda _pool, _registry, **_kw: stand_in)
    monkeypatch.setattr(analysis_daemon, "load_passes", recorder)
    monkeypatch.setattr(analysis_daemon, "passes_for_phase", lambda passes, _phase: passes)
    monkeypatch.setattr(analysis_daemon, "InferenceRouter",
                        lambda _env, pool=None: SimpleNamespace(describe=lambda: "test"))
    monkeypatch.setattr(analysis_daemon, "clients_for_passes", lambda _router, _passes: {})
    monkeypatch.setattr(analysis_daemon, "reanalysis_sources", lambda _env: ["agent"])
    monkeypatch.setattr(analysis_daemon, "LLMEnricher", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(analysis_daemon, "build_embedding_enricher", lambda _env, _kb=None: None)
    monkeypatch.setattr(analysis_daemon, "ReanalysisWorker",
                        lambda *_args, **_kwargs: _FakeWorker([]))
    monkeypatch.setattr(analysis_daemon.psycopg, "connect",
                        lambda *_args, **_kwargs: _FakeListener())
    monkeypatch.setattr(analysis_daemon.time, "sleep", lambda _seconds: None)
    analysis_daemon.main()

    assert len(calls) == 1
    env_arg, policy_arg, preferences_arg = calls[0]
    assert env_arg is environ
    assert policy_arg is stand_in.policy and preferences_arg is stand_in.preferences

    recrawl = _by_name(p for p in load_passes(
        {**env_arg, "KB_ENRICHMENT_CONFIG": str(ROOT / "enrichment.toml")},
        policy_arg, preferences_arg) if p.phase == "recrawl")
    assert EMPHASIS in recrawl["extract_entities"].system
    assert INCIDENT_LINE in recrawl["extract_entities"].system
    assert EXAMPLE_KINDS in recrawl["doc_kind"].system


# ---- default preferences read nothing --------------------------------------------------

def test_building_the_kb_with_default_preferences_reads_no_enrichment_or_prompt_file(
        tmp_path, pool, monkeypatch):
    read: list[str] = []
    keywords: list[set[str]] = []

    def recording(real, *, method: bool):
        if method:
            def wrapper(self, *args, **kwargs):
                read.append(str(self))
                return real(self, *args, **kwargs)
        else:
            def wrapper(file, *args, **kwargs):
                read.append(str(file))
                return real(file, *args, **kwargs)
        return wrapper

    real_kb = engine_module.KnowledgeBase

    def spy(*args, **kwargs):
        keywords.append(set(kwargs))
        return real_kb(*args, **kwargs)

    no_config = Engine.open(pool=pool, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    without = _open(tmp_path, pool, "")
    tenant = Engine.open(EngineConfig(database=Database(url=Secret.value(TEST_DATABASE_URL),
                                                        schema="public", mode="managed")),
                         pool=pool, policy=Policy(), env={})

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", recording(builtins.open, method=False))
        for name in ("open", "read_text", "read_bytes"):
            patch.setattr(pathlib.Path, name,
                          recording(getattr(pathlib.Path, name), method=True))
        patch.setattr(engine_preferences, "check_preferences",
                      lambda *a, **k: pytest.fail("the preflight ran"))
        patch.setattr(engine_preferences, "apply_preferences",
                      lambda *a, **k: pytest.fail("the preference path ran"))
        patch.setattr(engine_module, "KnowledgeBase", spy)
        for engine in (no_config, without, tenant):
            assert engine.kb.preferences == Preferences()

    assert len(keywords) == 3
    assert all("preferences" not in k for k in keywords)
    offending = [p for p in read
                 if p.endswith(("enrichment.toml", ".md")) or "prompts" in pathlib.Path(p).parts]
    assert offending == []


# ---- nowhere to render -----------------------------------------------------------------

def _enrichment(tmp_path, text: str, prompt: str | None = None) -> str:
    """An install's own enrichment file (and, optionally, its own doc_kind prompt beside
    it); returns the `[files]` text that names it."""
    host = tmp_path / "host"
    (host / "prompts").mkdir(parents=True, exist_ok=True)
    (host / "enrichment.toml").write_text(text, encoding="utf-8")
    if prompt is not None:
        (host / "prompts" / "doc_kind.system.md").write_text(prompt, encoding="utf-8")
    return f'[files]\nenrichment = "{host / "enrichment.toml"}"\n'


def _overlay_policy(tmp_path, overlay) -> str:
    return _policy_file(tmp_path, f'[prompts]\noverlay_dir = "{overlay}"\n')


ONE_CATEGORY = ('[preferences.entities]\ncategories = [{ name = "customer", '
                'kind = "organization", description = "a business that uses the product" }]\n')
EXAMPLES = ('[preferences.entities.examples]\ndurable = ["Orchard Pay"]\n'
            'local = ["tier two escalation"]\nnot_durable = ["weekly support sync"]\n')


def _case_whole_file_overlay(tmp_path):
    overlay = write_overlay(tmp_path / "overlay")
    return dict(files=_overlay_policy(tmp_path, overlay),
                body='[preferences.concepts]\nemphasize = "the customer problem"\n',
                leaf="preferences.concepts.emphasize",
                text=str(overlay / "concept_judge.system.md"))


def _case_inline_prompt(tmp_path):
    files = _enrichment(tmp_path, '[[pass]]\nname = "extract_entities"\nsystem = "Extract."\n'
                                  'user = "{content}"\n')
    return dict(files=files,
                body='[preferences.entities]\nprioritize = ["customer accounts"]\n',
                leaf="preferences.entities.prioritize",
                text=str(tmp_path / "host" / "enrichment.toml"))


def _case_own_prompt_file(tmp_path):
    files = _enrichment(
        tmp_path, '[[pass]]\nname = "doc_kind"\nsystem_file = "prompts/doc_kind.system.md"\n'
                  'user = "{content}"\n',
        prompt="Name the kind of this document in a few words.\n")
    return dict(files=files,
                body='[preferences.documents]\nkinds = ["support ticket", "call notes", '
                     '"runbook"]\n',
                leaf="preferences.documents.kinds",
                text=str(tmp_path / "host" / "prompts" / "doc_kind.system.md"))


def _case_no_extraction_pass(tmp_path):
    files = _enrichment(tmp_path, '[[pass]]\nname = "entity_gate"\nsystem = "Gate."\n'
                                  'user = "{content}"\n')
    return dict(files=files,
                body='[preferences.entities]\ndeprioritize = ["ticket numbers"]\n',
                leaf="preferences.entities.deprioritize",
                text="defines no extract_entities pass")


def _case_overlaid_examples(tmp_path):
    overlay = write_overlay(tmp_path / "overlay", only=["entities.confidence_examples.md"])
    return dict(files=_overlay_policy(tmp_path, overlay), body=EXAMPLES,
                leaf="preferences.entities.examples",
                text=str(overlay / "entities.confidence_examples.md"))


def _case_policy_taxonomy(tmp_path):
    files = _policy_file(tmp_path, '[taxonomy]\ncategories = [{ name = "vendor", '
                                   'kind = "organization", description = "a supplier" }]\n')
    return dict(files=files, body=ONE_CATEGORY, leaf="preferences.entities.categories",
                text=str((tmp_path / "policy.toml").resolve()))


def _case_policy_in_code(tmp_path):
    return dict(body=ONE_CATEGORY, leaf="preferences.entities.categories",
                text="passed in code", policy=Policy(taxonomy=Taxonomy(DEFAULT_CATEGORIES[:3])))


def _case_one_of_two_sites(tmp_path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "meaning_judge.system.md").write_text(
        'Decide whether a name from an orchard\'s notes is worth keeping. Answer strictly '
        'as JSON {"keep": bool, "reason": one short sentence}.\n', encoding="utf-8")
    return dict(files=_overlay_policy(tmp_path, overlay),
                body='[preferences.entities]\nprioritize = ["customer accounts"]\n',
                leaf="preferences.entities.prioritize",
                text=str(overlay / "meaning_judge.system.md"))


def _case_no_taxonomy_line(tmp_path):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "entities.system.md").write_text(
        "Extract the named things an orchard's notes mention. Reply ONLY with JSON matching "
        "the schema.\n", encoding="utf-8")
    return dict(files=_overlay_policy(tmp_path, overlay), body=ONE_CATEGORY,
                leaf="preferences.entities.categories",
                text=str(overlay / "entities.system.md"))


def _case_examples_in_a_renamed_prompt(tmp_path):
    # The install's examples replace the partial only in the extraction prompt loaded as
    # itself; a pass whose system prompt is another file that includes it sends the
    # shipped examples.
    files = _enrichment(tmp_path, '[[pass]]\nname = "extract_entities"\n'
                                  'system_file = "prompts/orchard_entities.system.md"\n'
                                  'user = "{content}"\n')
    prompt = tmp_path / "host" / "prompts" / "orchard_entities.system.md"
    prompt.write_text("Extract the named things an orchard's notes mention.\n"
                      "{{include:entities.confidence_examples.md}}\n", encoding="utf-8")
    return dict(files=files, body=EXAMPLES, leaf="preferences.entities.examples",
                text=str(prompt))


def _case_examples_in_a_nested_include(tmp_path):
    # An overlay extraction prompt that reaches the partial through a partial of its own:
    # the include is not the prompt's own, so the shipped examples would be sent.
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "entities.system.md").write_text(
        "Extract the named things an orchard's notes mention.\n"
        "{{include:orchard.confidence.md}}\n", encoding="utf-8")
    (overlay / "orchard.confidence.md").write_text(
        "{{include:entities.confidence_examples.md}}\n", encoding="utf-8")
    return dict(files=_overlay_policy(tmp_path, overlay), body=EXAMPLES,
                leaf="preferences.entities.examples",
                text=str(overlay / "entities.system.md"))


@pytest.mark.parametrize("case", [
    _case_whole_file_overlay, _case_inline_prompt, _case_own_prompt_file,
    _case_no_extraction_pass, _case_overlaid_examples, _case_policy_taxonomy,
    _case_policy_in_code, _case_one_of_two_sites, _case_no_taxonomy_line,
    _case_examples_in_a_renamed_prompt, _case_examples_in_a_nested_include,
], ids=lambda case: case.__name__.removeprefix("_case_"))
def test_a_preference_with_nowhere_to_render_is_refused(tmp_path, pool, case):
    spec = case(tmp_path)
    engine = _open(tmp_path, pool, spec["body"], files=spec.get("files", ""),
                   policy=spec.get("policy"))
    with pytest.raises(PreferenceError) as caught:
        engine.kb
    assert caught.value.leaf == spec["leaf"]
    assert str((tmp_path / "kb.toml").resolve()) in str(caught.value)
    assert spec["text"] in str(caught.value)
    with pytest.raises(PreferenceError):
        engine.kb


LLM_PASSES_OFF = "[enrichment]\nllm_passes = false\n"


@pytest.mark.parametrize("body,leaf", [
    ('[preferences]\ndomain = "Orchard support notes."\n', "preferences.domain"),
    ('[preferences.entities]\nprioritize = ["customer accounts"]\n',
     "preferences.entities.prioritize"),
    ("[preferences.descriptions]\nmax_chars = 100\n", "preferences.descriptions.max_chars"),
], ids=["a-concept-prompt", "a-pass", "the-describe-constant"])
def test_with_the_llm_passes_off_every_set_preference_has_nowhere_to_render(
        tmp_path, pool, monkeypatch, body, leaf):
    """An install that runs no LLM pass sends no prompt, so a preference it sets reaches
    nothing; the start-up rule for that case refuses it, and finds that out without
    reading the enrichment file or a prompt."""
    read: list[str] = []

    def recording(real, *, method: bool):
        def wrapper(first, *args, **kwargs):
            read.append(str(first))
            return real(first, *args, **kwargs)
        return wrapper

    engine = _open(tmp_path, pool, LLM_PASSES_OFF + body,
                   files='[files]\nenrichment = "enrichment.toml"\n')
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", recording(builtins.open, method=False))
        for name in ("open", "read_text", "read_bytes"):
            patch.setattr(pathlib.Path, name,
                          recording(getattr(pathlib.Path, name), method=True))
        with pytest.raises(PreferenceError) as caught:
            engine.kb
    assert caught.value.leaf == leaf
    assert "has nowhere to render" in str(caught.value)
    assert "[enrichment] llm_passes = false" in str(caught.value)
    assert str((tmp_path / "kb.toml").resolve()) in str(caught.value)
    assert [p for p in read if p.endswith(("enrichment.toml", ".md"))
            or "prompts" in pathlib.Path(p).parts] == []


def test_valid_preferences_beside_an_overlay_of_another_partial_start(tmp_path, pool):
    overlay = write_overlay(tmp_path / "overlay", only=["entities.symbol_examples.md"])
    engine = _open(tmp_path, pool, EXAMPLE_PREFERENCES_TOML,
                   files=_overlay_policy(tmp_path, overlay))
    kb = engine.kb
    system = _by_name(load_passes(engine.env, kb.policy, kb.preferences))[
        "extract_entities"].system
    assert OVERLAY_FILES["entities.symbol_examples.md"] in system
    assert render_examples_block(example_preferences()) in system


# ---- what is printed -------------------------------------------------------------------

def test_the_start_up_line_is_printed_once_with_the_file_and_the_count(
        tmp_path, pool, caplog, engine_log):
    path = _kb_toml(tmp_path, EXAMPLE_PREFERENCES_TOML)
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(path)}
    for _ in range(2):
        Engine.open(pool=pool, env=env).kb
    [(level, line)] = [(level, message) for level, message in engine_log("kb_core.engine")
                       if "preferences set" in message]
    assert level == "INFO"
    assert line.startswith(
        f"[kb] config: 10 preferences set in {path.resolve()}: domain, entities.categories, ")

    caplog.clear()
    _plain_engine(pool).kb
    _open(tmp_path, pool, "").kb
    assert not any("preferences set" in record.getMessage() for record in caplog.records)


def test_a_config_built_in_python_reaches_only_its_own_engine(pool, engine_log):
    # The passes are stated on: a config built in code has them off unless it says so,
    # and a preference then has no prompt to render in.
    config = EngineConfig(database=Database(schema="public"),
                          enrichment=Enrichment(llm_passes=True),
                          preferences=Preferences(domain="Orchard notes."))
    engine = Engine.open(config, pool=pool, env={"KB_DATABASE_URL": TEST_DATABASE_URL})
    assert engine.kb.preferences.domain == "Orchard notes."
    assert ("INFO", "[kb] config: 1 preference set in code: domain") in engine_log("kb_core.engine")

    beside = _plain_engine(pool)
    assert beside.kb.preferences == Preferences()
    assert beside.kb.prompt("concept_judge.system.md") == \
        recorded("prompt_texts.json")["files"]["plain"]["concept_judge.system.md"]


def test_a_tenant_process_skips_the_prompt_checks_and_still_adds_categories(monkeypatch):
    monkeypatch.setattr(engine_preferences, "check_preferences",
                        lambda *a, **k: pytest.fail("the preflight ran"))
    policy = engine_preferences.apply_preferences({"KB_TENANT": "a"}, example_preferences(), policy=Policy())
    assert len(policy.taxonomy.categories) == 10
    for env in ({"KB_TENANT": "owner"}, {}):
        with pytest.raises(pytest.fail.Exception):
            engine_preferences.apply_preferences(env, example_preferences(), policy=Policy())


def test_the_eval_harnesses_render_with_default_preferences():
    evals = ROOT.parent / "evals"
    if not evals.is_dir():
        pytest.skip("no evals directory beside this package")
    offending = []
    for path in sorted(evals.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "load_passes":
                continue
            if len(node.args) > 2 or any(k.arg == "preferences" for k in node.keywords):
                offending.append(f"{path}:{node.lineno}")
    assert offending == []
