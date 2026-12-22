import os
import threading
import types

import pytest

from kb_core import engine as E
from kb_core import tenancy as Y
from kb_core.domain import NodeRecord
from kb_core.policy import Policy, PolicyError
from kb_core.tenants import Registry, Tenant
from tests.conftest import TEST_DATABASE_URL, tenant_login

URL_B = os.environ.get("KB_TEST_DATABASE_URL_B",
                       TEST_DATABASE_URL.rsplit("/", 1)[0] + "/" + TEST_DATABASE_URL.rsplit("/", 1)[1] + "2")


def _registry() -> Registry:
    owner = Tenant("owner", frozenset({"m@example.com"}), database=TEST_DATABASE_URL.rsplit("/", 1)[1])
    a = Tenant("a", frozenset({"a@example.com"}), database=TEST_DATABASE_URL.rsplit("/", 1)[1], agent_secret="a" * 64, **tenant_login())
    b = Tenant("b", frozenset({"b@example.com"}), database=URL_B.rsplit("/", 1)[1], agent_secret="b" * 64, **tenant_login())
    return Registry(owner, {"a": a, "b": b}, env={"KB_DATABASE_URL": TEST_DATABASE_URL})


def test_require_tenant_raises_when_unbound():
    with pytest.raises(Y.TenantUnresolved):
        Y.require_tenant()
    with pytest.raises(Y.TenantUnresolved):
        Y.TenantKBProxy().healthcheck()


def test_default_tenant_slug_reads_env(monkeypatch):
    monkeypatch.delenv("KB_TENANT", raising=False)
    assert Y.default_tenant_slug() == "owner"
    monkeypatch.setenv("KB_TENANT", "alice")
    assert Y.default_tenant_slug() == "alice"


def test_pools_open_lazily_and_proxy_forwards(kb):
    pools = Y.TenantPools(_registry(), max_size=2)
    try:
        assert pools.opened() == []
        ctx = pools.get_by_slug("a")
        assert pools.opened() == ["a"] and ctx.tenant.slug == "a"
        assert pools.get_by_slug("a") is ctx                  # cached
        proxy = Y.TenantKBProxy()
        with Y.tenant_scope(ctx):
            n = proxy.upsert(NodeRecord(source="agent", external_id="t1", type="note",
                                        content="hi", slug="t1"))
            assert proxy.get(n.id).content == "hi"
        with pytest.raises(Y.TenantUnresolved):
            proxy.get(n.id)                                    # scope ended
    finally:
        pools.close()


def test_tenant_pools_start_with_one_connection_owner_keeps_defaults(kb):
    pools = Y.TenantPools(_registry(), max_size=2)
    try:
        assert pools.get_by_slug("a").pool.min_size == 1      # no idle pinning per tenant
        assert pools.get_by_slug("owner").pool.min_size == 4  # owner: open_pool defaults
    finally:
        pools.close()


def test_scope_is_per_thread_context(kb):
    pools = Y.TenantPools(_registry(), max_size=2)
    seen: dict[str, str] = {}

    def worker(slug: str) -> None:
        with Y.tenant_scope(pools.get_by_slug(slug)):
            seen[slug] = Y.require_tenant().tenant.slug
    try:
        t = threading.Thread(target=worker, args=("a",))
        with Y.tenant_scope(pools.get_by_slug("owner")):
            t.start(); t.join()
            assert Y.require_tenant().tenant.slug == "owner"
        assert seen == {"a": "a"}
    finally:
        pools.close()


def test_second_tenant_database_is_separate(kb):
    import psycopg
    try:
        psycopg.connect(URL_B, connect_timeout=3).close()
    except Exception:
        pytest.skip("KB_TEST_DATABASE_URL_B unreachable")
    pools = Y.TenantPools(_registry(), max_size=2)
    try:
        a, b = pools.get_by_slug("a"), pools.get_by_slug("b")
        with b.pool.connection() as c:
            c.execute("TRUNCATE nodes CASCADE")
        a.kb.upsert(NodeRecord(source="agent", external_id="only-a", type="note", content="a", slug="only_a"))
        assert a.kb.get_by_path("only_a") is not None
        assert b.kb.get_by_path("only_a") is None
    finally:
        pools.close()


def test_policy_for_owner_uses_load_policy_and_tenant_defaults(tmp_path):
    owner = Tenant("owner", frozenset(), database="x")
    plain = Tenant("t", frozenset(), database="kb_t_t", agent_secret="s" * 64, **tenant_login())
    from kb_core.policy import Policy
    assert isinstance(Y.policy_for(owner, env={}), Policy)        # owner: today's load_policy path
    assert Y.policy_for(plain, env={}).prompts.overlay_dir is None
    overlay = Tenant("u", frozenset(), database="kb_t_u", agent_secret="s" * 64, **tenant_login(),
                     prompts_overlay=tmp_path / "ov")
    assert Y.policy_for(overlay, env={}).prompts.overlay_dir == str(tmp_path / "ov")


def test_failed_migration_closes_the_pool_and_caches_nothing(monkeypatch):
    opened = []
    real_open = E.open_pool

    def spy_open(*a, **kw):
        opened.append(real_open(*a, **kw))
        return opened[-1]

    def boom(pool):
        raise RuntimeError("migration failed")

    monkeypatch.setattr(E, "open_pool", spy_open)
    monkeypatch.setattr(E, "migrate_pool", boom)
    pools = Y.TenantPools(_registry(), max_size=2)
    with pytest.raises(RuntimeError, match="migration failed"):
        pools.get_by_slug("a")
    assert len(opened) == 1 and opened[0].closed
    assert pools.opened() == []


def test_tenant_engines_never_read_kb_toml(tmp_path, monkeypatch):
    """In a shared process that was told to read a kb.toml, the file is the owner's: a
    tenant's engine carries a source-less config built in code and the process environment
    unchanged, and its database URL is held as a secret."""
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[[source]]\nname = "tickets"\n'
                 'connector = "my_app.kb:Tickets"\n')
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(p)}
    pools = Y.TenantPools(_registry(), max_size=2, env=env)
    try:
        owner, tenant = pools.get_by_slug("owner"), pools.get_by_slug("a")
        assert [s.name for s in owner.engine.config.sources] == ["tickets"]
        assert tenant.engine.config.sources == ()
        assert tenant.engine.kb is tenant.kb and tenant.engine.pool is tenant.pool
        assert tenant.engine.env is env               # the process environment, nothing overlaid
        # A tenant embeds as the process environment says, whatever the owner's file
        # says: this file leaves the switch out, which is off for the owner.
        assert owner.engine.config.embedding.enabled is False
        assert tenant.engine.config.embedding.enabled is True
        # A tenant's passes run whatever the owner's file says: this file leaves the
        # switch out, which is off for the owner, and a tenant has no file to write it in.
        assert owner.engine.llm_passes is False
        assert tenant.engine.config.enrichment.llm_passes is True
        assert tenant.engine.llm_passes is True
        assert "postgresql://" not in repr(tenant.engine.config)   # the tenant DSN is a secret
        assert str(tenant.engine.config.database.url) == "<secret>"
    finally:
        pools.close()


def test_a_tenant_engine_keeps_the_process_embed_switch(kb):
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_EMBED_ENABLED": "0"}
    pools = Y.TenantPools(_registry(), max_size=2, env=env)
    try:
        tenant = pools.get_by_slug("a")
        assert tenant.engine.config.embedding.enabled is False and tenant.engine.env is env
    finally:
        pools.close()


def test_the_owner_policy_follows_kb_toml_files(tmp_path):
    pol = tmp_path / "policy.toml"
    pol.write_text("[importance]\nrecency_floor = 0.5\n")
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[files]\npolicy = "policy.toml"\n')
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(p)}
    pools = Y.TenantPools(_registry(), max_size=2, env=env)
    try:
        owner, tenant = pools.get_by_slug("owner"), pools.get_by_slug("a")
        assert owner.kb.policy.importance.recency_floor == 0.5   # [files] policy, as the daemons load it
        assert owner.kb.policy.source_path == str(pol.resolve())
        # Never the owner's file.
        assert tenant.kb.policy.importance.recency_floor == Policy().importance.recency_floor
        assert env == {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(p)}   # nothing written back
    finally:
        pools.close()


def test_the_owner_policy_is_resolved_as_before_without_a_kb_toml(monkeypatch):
    seen = []

    def spy(tenant, env=None):
        seen.append(env)
        raise PolicyError("stop here")

    monkeypatch.setattr(Y, "policy_for", spy)
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: pytest.fail("pool opened"))
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL}
    with pytest.raises(PolicyError):
        Y.TenantPools(_registry(), max_size=2, env=env).get_by_slug("owner")
    with pytest.raises(PolicyError):
        Y.TenantPools(_registry(), max_size=2).get_by_slug("owner")
    assert seen[0] is env and seen[1] is None         # the argument each site passes today


def _never_connect(monkeypatch):
    """Stand-ins that fail the test if the owner's engine gets as far as a pool."""
    monkeypatch.setattr(E, "open_pool", lambda *a, **k: pytest.fail("pool opened"))
    monkeypatch.setattr(E, "migrate_pool", lambda *a, **k: pytest.fail("database migrated"))
    for name in ("KB_POLICY_CONFIG", "KB_ENRICHMENT_CONFIG", "KB_TENANT"):
        monkeypatch.delenv(name, raising=False)


def test_a_missing_files_policy_is_blamed_on_the_kb_toml_before_a_pool_opens(tmp_path,
                                                                            monkeypatch):
    _never_connect(monkeypatch)
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[files]\npolicy = "gone.toml"\n')
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(p)}
    with pytest.raises(PolicyError) as e:
        Y.TenantPools(_registry(), max_size=2, env=env).get_by_slug("owner")
    assert f"[files] policy in {p.resolve()}" in str(e.value)
    assert "KB_POLICY_CONFIG" not in str(e.value)


def test_a_refused_owner_preference_stops_before_a_pool_opens(tmp_path, monkeypatch):
    """The owner's preferences are checked where its policy is resolved, before any pool
    opens or migration runs, as a policy file that does not load is."""
    from kb_core.preferences import PreferenceError
    _never_connect(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "policy.toml").write_text(
        '[taxonomy]\ncategories = [{ name = "vendor", kind = "organization", '
        'description = "a supplier" }]\n')
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nschema = "public"\n[files]\npolicy = "policy.toml"\n'
                 '[preferences.entities]\ncategories = [{ name = "customer", '
                 'kind = "organization", description = "a business that uses the product" }]\n')
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(p)}
    pools = Y.TenantPools(_registry(), max_size=2, env=env)
    for _ in range(2):                                   # nothing is cached: refused again
        with pytest.raises(PreferenceError) as e:
            pools.get_by_slug("owner")
        assert e.value.leaf == "preferences.entities.categories"
    assert pools.opened() == []


def test_a_bad_tenant_policy_fails_before_a_pool_opens(monkeypatch):
    opened = []
    monkeypatch.setattr(E, "open_pool",
                        lambda *a, **k: opened.append(a) or pytest.fail("pool opened"))
    monkeypatch.setattr(Y, "policy_for", lambda tenant, env=None: (_ for _ in ()).throw(
        PolicyError("unreadable")))
    with pytest.raises(PolicyError):
        Y.TenantPools(_registry(), max_size=2).get_by_slug("a")
    assert opened == []


def test_a_tenant_engine_stays_in_public_when_the_owners_kb_toml_names_another_schema(
        tmp_path, monkeypatch):
    """A kb.toml is the owner's. Its [database] schema and mode must not reach a tenant's
    pool: every tenant database keeps its tables in `public`."""
    seen = []

    def open_pool(dsn, **kwargs):
        seen.append(kwargs)
        return types.SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(E, "open_pool", open_pool)
    p = tmp_path / "kb.toml"
    p.write_text('[database]\nmode = "integrated"\n')            # schema left at its default, kb
    env = {"KB_DATABASE_URL": TEST_DATABASE_URL, "KB_CONFIG": str(p)}
    pools = Y.TenantPools(_registry(), max_size=2, env=env, migrate=False)
    owner, tenant = pools.get_by_slug("owner"), pools.get_by_slug("a")
    assert (owner.engine.schema, owner.engine.database_mode) == ("kb", "integrated")
    assert seen[0] == {"schema": "kb", "mode": "integrated"}
    assert (tenant.engine.schema, tenant.engine.database_mode) == ("public", "managed")
    assert seen[1] == {"max_size": 2, "min_size": 1}


def _url_of(conninfo: str) -> str:
    """The suite's URL, pointed at the database `conninfo` names: `Registry.dsn_for`
    builds a tenant's DSN out of a URL."""
    from tests.schema_db import database_name
    return TEST_DATABASE_URL.rsplit("/", 1)[0] + "/" + database_name(conninfo)


def test_under_manual_the_owner_is_refused_and_a_tenant_is_still_migrated(
        stale_db, stale_install, tmp_path):
    """`[database] migrate = "manual"` is the owner's setting, read from the owner's
    kb.toml. In a shared process the owner's engine applies nothing to a schema that lacks
    a migration and is refused, with nothing kept open; a tenant's engine never reads that
    file, so its database is migrated on first open exactly as before."""
    from kb_core.db import MigrationsPending, applied_versions, connect
    from tests.schema_db import clone_database, database_name

    def versions(url):
        with connect(url) as conn:
            return applied_versions(conn, "public")

    with clone_database(stale_install.name) as tenant_db:
        owner_url = _url_of(stale_db.url)
        owner = Tenant("owner", frozenset({"m@example.com"}), database=database_name(owner_url))
        a = Tenant("a", frozenset({"a@example.com"}), database=database_name(tenant_db),
                   agent_secret="a" * 64, **tenant_login())
        registry = Registry(owner, {"a": a}, env={"KB_DATABASE_URL": owner_url})
        before = versions(owner_url)
        config = tmp_path / "kb.toml"
        config.write_text('[database]\nschema = "public"\nmigrate = "manual"\n')
        env = {"KB_DATABASE_URL": owner_url, "KB_CONFIG": str(config)}

        pools = Y.TenantPools(registry, max_size=2, env=env)
        try:
            for _ in range(2):                    # refused again: nothing was cached
                with pytest.raises(MigrationsPending) as refused:
                    pools.get_by_slug("owner")
                assert list(refused.value.pending) == stale_db.missing
            assert pools.opened() == [] and versions(owner_url) == before

            tenant = pools.get_by_slug("a")
            assert pools.opened() == ["a"]
            assert versions(tenant_db) == before | set(stale_db.missing)
            assert tenant.engine.config.database.migrate == "auto"
            assert versions(owner_url) == before
        finally:
            pools.close()

        # The same owner, once its kb.toml no longer says manual: migrated on first open.
        config.write_text('[database]\nschema = "public"\n')
        pools = Y.TenantPools(registry, max_size=2, env=env)
        try:
            pools.get_by_slug("owner")
            assert versions(owner_url) == before | set(stale_db.missing)
        finally:
            pools.close()
