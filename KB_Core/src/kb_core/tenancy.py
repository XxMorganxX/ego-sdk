"""Request-scoped tenant context: which database this call touches.

A surface (MCP tool wrapper, dashboard middleware, gateway dependency, a daemon's main)
binds a TenantContext with `tenant_scope(ctx)` before any engine code runs; engine code
reaches the bound KnowledgeBase through `require_tenant().kb` or, with zero call-site
edits, through a `TenantKBProxy`. Unbound access raises — never a cross-tenant default.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass

from psycopg_pool import ConnectionPool

from kb_core import preferences
from kb_core.config import (Database, Embedding, EngineConfig, Enrichment, Secret,
                            config_path, load_config)
from kb_core.config.legacy import embedding_enabled
from kb_core.engine import Engine, engine_env, migrate_at_start, policy_error_for
from kb_core.knowledge_base import KnowledgeBase
from kb_core.policy import Policy, PolicyError, Prompts, load_policy
from kb_core.prompts import prompts_base_dir
from kb_core.tenants import OWNER_SLUG, Registry, RegistryError, Tenant, load_registry


class TenantUnresolved(RuntimeError):
    """A code path touched the database before any tenant was bound to this request."""


@dataclass
class TenantContext:
    tenant: Tenant
    pool: ConnectionPool | None
    kb: KnowledgeBase
    # The engine `pool` and `kb` came from, for a surface that needs its config or its
    # view of the environment. None where a context is assembled by hand around an
    # existing KnowledgeBase.
    engine: Engine | None = None


current_tenant: ContextVar[TenantContext | None] = ContextVar("kb_current_tenant", default=None)
current_principal: ContextVar[str | None] = ContextVar("kb_current_principal", default=None)


def require_tenant() -> TenantContext:
    ctx = current_tenant.get()
    if ctx is None:
        raise TenantUnresolved("no tenant bound to this request")
    return ctx


def default_tenant_slug(env=None) -> str:
    """The tenant an UNAUTHENTICATED surface serves: the local MCP listener, a dashboard
    with auth off, a daemon. KB_TENANT, default 'owner'."""
    env = os.environ if env is None else env
    return (env.get("KB_TENANT") or OWNER_SLUG).strip()


@contextmanager
def tenant_scope(ctx: TenantContext):
    token = current_tenant.set(ctx)
    try:
        yield ctx
    finally:
        current_tenant.reset(token)


def policy_for(tenant: Tenant, env=None) -> Policy:
    env = os.environ if env is None else env
    if tenant.policy_path is not None:
        # A non-owner tenant's file never inherits the owner's cwd-relative prompts.local.
        return load_policy(env, path=str(tenant.policy_path), tenant=not tenant.is_owner)
    if tenant.prompts_overlay is not None:
        return Policy(prompts=Prompts(overlay_dir=str(tenant.prompts_overlay)))
    if tenant.is_owner:
        return load_policy(env)          # today's behaviour: KB_POLICY_CONFIG / ./policy.toml
    return Policy()


def daemon_policy(env=None) -> Policy | None:
    """The policy a daemon main() builds its KnowledgeBase with. Owner (KB_TENANT unset or
    "owner"): None, so KnowledgeBase keeps today's load_policy(). Tenant: the registry's
    policy for that slug — the same policy_for the shared processes use, so a tenant's
    daemons and its MCP/dashboard agree, and the owner's ./policy.toml + prompts.local/
    are never read. An unknown slug is a RegistryError (fail loud, never the owner's)."""
    env = os.environ if env is None else env
    slug = default_tenant_slug(env)
    if slug == OWNER_SLUG:
        return None
    tenant = load_registry(env=env).by_slug(slug)
    if tenant is None:
        raise RegistryError(f"KB_TENANT={slug!r} is not in the tenant registry")
    return policy_for(tenant, env)


def open_owner_engine(tenant: Tenant, env: Mapping[str, str] | None = None, *,
                      dsn: str | None = None, pool: ConnectionPool | None = None,
                      max_size: int | None = None) -> Engine:
    """The owner's engine in a shared process (dashboard, gateway, MCP server). Opens it;
    never migrates.

    A shared process passes the engine an explicit policy (`policy_for`), and an explicit
    policy is used as given, so on its own this would skip a kb.toml's `[files] policy`
    while the daemons honour it. So when this process was told to read a kb.toml, the
    owner's policy is resolved against the engine's view of the environment. The order is
    then: the registry's own `[owner] policy` or prompts overlay, `[files] policy`,
    `KB_POLICY_CONFIG`, `./policy.toml`.

    With no kb.toml named nothing is read here, and `policy_for` gets `env` exactly as the
    caller gave it (None stays None). Either way the policy is resolved before any pool
    opens, so an unreadable policy file leaves nothing to close. A `[files] policy` that is
    not there is reported as named by the kb.toml, not by the variable that carries it in
    the engine's view.

    The kb.toml's `[preferences]`, when it sets any, are checked here too, before any pool
    opens, with the same policy, files and prompt directory `Engine.kb` will use: a
    preference with nowhere to render raises `PreferenceError` with nothing opened and
    nothing migrated, instead of after the pool and the migration on every request. The
    policy this check returns is discarded and the one resolved here is passed on, because
    `Engine.kb` applies the preferences itself and would otherwise add the categories
    twice."""
    process_env = os.environ if env is None else env
    # kb.toml only when this process was told to read one; otherwise nothing is read here.
    loaded = load_config(env=process_env) if config_path(process_env) is not None else None
    # The registry's own [owner] policy still wins inside policy_for. Below it, a kb.toml
    # boot sees [files] policy through the engine's view of the environment, as the daemons do.
    view = env if loaded is None else engine_env(loaded.config, process_env)
    try:
        policy = policy_for(tenant, view)
    except PolicyError as exc:
        blamed = exc if loaded is None else policy_error_for(exc, loaded.config,
                                                              process_env, loaded.path)
        if blamed is exc:
            raise
        raise blamed from None
    if loaded is not None and not preferences.is_default(loaded.config.preferences):
        # The LLM-pass switch is named only when off, as `Engine.kb` names it.
        switch = {} if loaded.config.enrichment.llm_passes else {"llm_passes": False}
        preferences.apply_preferences(
            view, loaded.config.preferences, policy=policy,
            source=None if loaded.path is None else str(loaded.path),
            prompts_dir=prompts_base_dir(view), **switch)
    return Engine.open(loaded, dsn=dsn, pool=pool, max_size=max_size, policy=policy, env=env)


class TenantPools:
    """One engine (its pool and its KnowledgeBase) per tenant, opened lazily and migrated
    on first open (idempotent: `kb-tenant create` runs every migration before a service
    can see the tenant). Tenant pools default to KB_TENANT_POOL_MAX (4); the owner may be
    larger. The owner's engine is the one exception to "migrated": when its `kb.toml`
    says `[database] migrate = "manual"` nothing is applied to it, and a schema that
    lacks a migration is refused with `kb_core.db.MigrationsPending`.

    A kb.toml, when the process was told to read one, is the owner's. Every other tenant's
    engine gets a config built here that names its database and nothing else: no sources,
    no relocated files, and the embed switch as the process environment has it. So the
    owner's `[preferences]` reach the owner's engine alone: a tenant's engine has none and
    sends the shipped prompts, or its own overlay of them, exactly as before.

    An engine whose `KnowledgeBase` cannot be built (the owner's preferences refused, a
    policy that does not load) is closed before the error is re-raised and is not kept, so
    no pool is left open and every later call is refused the same way."""

    def __init__(self, registry: Registry, *, max_size: int | None = None,
                 owner_max_size: int | None = None, env=None, migrate: bool = True) -> None:
        self.registry = registry
        # Forwarded as given: None lets dsn_for use the REGISTRY's env (a registry built
        # with its own env must not have it overridden by os.environ) and policy_for its own.
        self._env = env
        pool_env = os.environ if env is None else env
        self._max = max_size if max_size is not None else int(pool_env.get("KB_TENANT_POOL_MAX", "4"))
        self._owner_max = owner_max_size
        self._migrate = migrate
        self._ctx: dict[str, TenantContext] = {}
        self._lock = threading.Lock()

    def get(self, tenant: Tenant) -> TenantContext:
        ctx = self._ctx.get(tenant.slug)
        if ctx is not None:
            return ctx
        with self._lock:
            ctx = self._ctx.get(tenant.slug)
            if ctx is None:
                dsn = self.registry.dsn_for(tenant, self._env)
                # Either way the policy is resolved before the pool opens: an unreadable
                # policy file fails with nothing opened.
                if tenant.is_owner:
                    # The owner keeps today's pool: open_pool's defaults, or its own ceiling.
                    engine = open_owner_engine(tenant, self._env, dsn=dsn,
                                               max_size=self._owner_max or None)
                else:
                    policy = policy_for(tenant, self._env)
                    # Built in code, never loaded: a shared process with KB_CONFIG set must
                    # not hand the owner's kb.toml (its sources, its files) to a tenant.
                    # The DSN is held as a secret, so the config can be printed. The embed
                    # switch is the process's own, so the engine's view of the environment
                    # is the process environment unchanged. The LLM passes are stated,
                    # on: a tenant's passes are answered by the tenant's own agent, and a
                    # config built in code would otherwise take the model's default, off.
                    config = EngineConfig(
                        database=Database(url=Secret.value(dsn), schema="public", mode="managed"),
                        embedding=Embedding(enabled=embedding_enabled(
                            os.environ if self._env is None else self._env)),
                        enrichment=Enrichment(llm_passes=True))
                    # min_size=1: every shared process opens every tenant it serves, so an
                    # eager floor of 4 would pin 4 idle connections per tenant per process.
                    engine = Engine.open(config, dsn=dsn, max_size=self._max, min_size=1,
                                         policy=policy, env=self._env)
                if self._migrate:
                    # A failed first open must not leak a pool: the engine closes the one
                    # it opened before the migration error is re-raised. A tenant's
                    # config is built above and never says `manual`, so a tenant's
                    # database is migrated here whatever the owner's kb.toml says; the
                    # owner's engine under `[database] migrate = "manual"` applies
                    # nothing and is refused (`MigrationsPending`) on a stale schema.
                    migrate_at_start(engine)
                try:
                    kb = engine.kb
                except BaseException:
                    # A KnowledgeBase that cannot be built (a broken policy, a preference
                    # with nowhere to render) must not leak a pool either. The engine
                    # closes only a pool it opened; nothing is cached, so the next call
                    # tries again and is refused again.
                    with suppress(Exception):       # the build error stays the primary one
                        engine.close()
                    raise
                ctx = TenantContext(tenant=tenant, pool=engine.pool, kb=kb, engine=engine)
                self._ctx[tenant.slug] = ctx
        return ctx

    def get_by_slug(self, slug: str) -> TenantContext:
        t = self.registry.by_slug(slug)
        if t is None:
            raise LookupError(f"unknown tenant {slug!r}")
        return self.get(t)

    def opened(self) -> list[str]:
        return sorted(self._ctx)

    def close(self) -> None:
        with self._lock:
            for ctx in self._ctx.values():
                if ctx.pool is not None:
                    ctx.pool.close()
            self._ctx.clear()


class TenantKBProxy:
    """A KnowledgeBase-shaped object that forwards every attribute to the CURRENT tenant's
    KnowledgeBase. Code written as `kb.search(...)` serves many tenants with no per-call-
    site edit; the surface binds the tenant before the body runs. Unbound use raises."""

    def __getattr__(self, name: str):
        return getattr(require_tenant().kb, name)
