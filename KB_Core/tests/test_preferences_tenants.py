"""The owner's preferences never reach a tenant, and a refused owner engine leaves nothing open.

A shared process told to read a `kb.toml` (the MCP server, the dashboard) holds the owner's
config, preferences included. A tenant's engine there is built from a config made in code
that names only its database, so it renders the shipped words, or its own overlay, exactly
as it did before preferences existed. A tenant daemon started from the owner's environment
never reads the owner's `kb.toml` at all. Both routes are checked with and without a tenant
overlay, and each against the same build with an owner file that sets no preferences.

Every test runs in an empty working directory, so no `./policy.toml` is a developer's own."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kb_core import engine as engine_module
from kb_core import tenancy
from kb_core.config import Preferences
from kb_core.ingest.llm import load_passes
from kb_core.preferences import PreferenceError
from kb_core.tenants import Registry, Tenant
from tests.conftest import TEST_DATABASE_URL, tenant_login
from tests.prompt_fixtures import (
    CLEANED_VARIABLES,
    EXAMPLE_PREFERENCES_TOML,
    ROOT,
    example_preferences,
    recorded,
    write_overlay,
)

DATABASE = TEST_DATABASE_URL.rsplit("/", 1)[1]
PROMPTS = ("concept_judge.system.md", "meaning_judge.system.md", "lobe_label.system.md")


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch, tmp_path):
    for name in CLEANED_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    engine_module._REPORTED.clear()
    yield
    engine_module._REPORTED.clear()


def _owner_file(tmp_path, body: str, files: str = ""):
    """The owner's `kb.toml`, with the LLM passes on: left out they are off, and the
    owner's preferences would then have nowhere to render."""
    path = tmp_path / "kb.toml"
    path.write_text('[database]\nschema = "public"\n' + files
                    + "[enrichment]\nllm_passes = true\n" + body, encoding="utf-8")
    return path


def _registry(overlay=None) -> Registry:
    owner = Tenant("owner", frozenset({"m@example.com"}), database=DATABASE)
    a = Tenant("a", frozenset({"a@example.com"}), database=DATABASE, agent_secret="a" * 64,
               prompts_overlay=overlay, **tenant_login())
    return Registry(owner, {"a": a}, env={"KB_DATABASE_URL": TEST_DATABASE_URL})


def _registry_file(tmp_path, overlay) -> str:
    """A registry as a tenant daemon reads it, from `KB_TENANTS_CONFIG`. A slug in a file
    is at least two characters, so the daemon's tenant is `alice`."""
    path = tmp_path / "tenants.toml"
    text = (f'[tenant.alice]\nemails = ["alice@example.com"]\nagent_secret = "{"a" * 64}"\n'
            f'db_password = "{"p" * 32}"\n')
    if overlay is not None:
        text += f'prompts_overlay = "{overlay}"\n'
    path.write_text(text, encoding="utf-8")
    return str(path)


def _sent(engine, kb) -> dict:
    """What the tenant's engine sends: its preferences, the three prompts read through the
    `KnowledgeBase`, and the texts of every enrichment pass."""
    passes = load_passes({**engine.env, "KB_ENRICHMENT_CONFIG": str(ROOT / "enrichment.toml")},
                         kb.policy, kb.preferences)
    return {"preferences": kb.preferences,
            "prompts": {name: kb.prompt(name) for name in PROMPTS},
            "passes": [{"name": p.name, "system": p.system, "user": p.user} for p in passes]}


def _tenant_build(tmp_path, pool, route: str, owner_kb_toml, overlay):
    if route == "pools":
        pools = tenancy.TenantPools(
            _registry(overlay), max_size=2,
            env={"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(owner_kb_toml)})
        try:
            ctx = pools.get_by_slug("a")
            sent = _sent(ctx.engine, ctx.kb)
            owner = pools.get_by_slug("owner").kb.preferences
        finally:
            pools.close()
        return sent, owner
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_TENANT": "alice",
           "KB_TENANTS_CONFIG": _registry_file(tmp_path, overlay),
           "KB_CONFIG": str(owner_kb_toml)}
    engine = engine_module.Engine.open(pool=pool, policy=tenancy.daemon_policy(env), env=env)
    return _sent(engine, engine.kb), None


@pytest.mark.parametrize("route", ["pools", "daemon"])
@pytest.mark.parametrize("overlay", [False, True], ids=["plain", "overlay"])
def test_a_tenant_engine_resolves_the_same_prompts_with_and_without_the_owners_preferences(
        tmp_path, pool, route, overlay):
    key = "overlay" if overlay else "plain"
    directory = write_overlay(tmp_path / "overlay") if overlay else None
    texts = recorded("prompt_texts.json")

    with_preferences = _owner_file(tmp_path, EXAMPLE_PREFERENCES_TOML)
    sent, owner = _tenant_build(tmp_path, pool, route, with_preferences, directory)
    assert sent["preferences"] == Preferences()
    for name in PROMPTS:
        assert sent["prompts"][name] == texts["files"][key][name]
    assert sent["passes"] == [{"name": p["name"], "system": p["system"], "user": p["user"]}
                              for p in texts["passes"][key]]
    if route == "pools":
        assert owner == example_preferences()

    without = _owner_file(tmp_path, "")
    assert _tenant_build(tmp_path, pool, route, without, directory)[0] == sent


def test_a_refused_engine_leaves_no_open_pool(tmp_path, monkeypatch):
    opened = []
    real_open = engine_module.open_pool

    def spy_open(*args, **kwargs):
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(engine_module, "open_pool", spy_open)
    (tmp_path / "policy.toml").write_text(
        '[taxonomy]\ncategories = [{ name = "vendor", kind = "organization", '
        'description = "a supplier" }]\n', encoding="utf-8")
    owner_file = _owner_file(
        tmp_path,
        '[preferences.entities]\ncategories = [{ name = "customer", kind = "organization", '
        'description = "a business that uses the product" }]\n',
        files='[files]\npolicy = "policy.toml"\n')
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(owner_file)}
    pools = tenancy.TenantPools(_registry(), max_size=2, env=env)
    try:
        # open_owner_engine checks the owner's preferences before any pool opens.
        for _ in range(2):
            with pytest.raises(PreferenceError):
                pools.get_by_slug("owner")
            assert opened == [] and pools.opened() == []

        # Behind that check, TenantPools.get still closes a pool whose KnowledgeBase is
        # refused: with the early check out of the way, Engine.kb refuses the same file.
        with monkeypatch.context() as patch:
            patch.setattr(tenancy, "preferences", SimpleNamespace(is_default=lambda _p: True))
            with pytest.raises(PreferenceError):
                pools.get_by_slug("owner")
            assert len(opened) == 1 and opened[0].closed
            assert pools.opened() == []

            with pytest.raises(PreferenceError):
                pools.get_by_slug("owner")
            assert len(opened) == 2 and opened[1].closed
            assert pools.opened() == []

        assert pools.get_by_slug("a").kb.preferences == Preferences()
        assert pools.opened() == ["a"]
    finally:
        pools.close()
