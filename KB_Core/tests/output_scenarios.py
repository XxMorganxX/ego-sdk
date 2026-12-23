"""The scenarios of the output goldens for this package's entry points, and the driver
that runs one of them: `python output_scenarios.py <scenario>`.

The test (`test_entry_point_output.py`) imports the table `SCENARIOS` and starts this file
as a process of its own for every capture; `output_harness.py` says what is captured, how
it is normalised and how a golden is recorded.

Every scenario runs a REAL entry point: a console script's `main()` as its stub calls it,
or a module as `python -m` runs it. The modules `kb serve` starts with `-m`
(`MODULES`) each have a scenario of both kinds, because a module run with `-m` is
`__main__` and one imported by a console script has its own name.

What a scenario replaces is around the entry point, never inside it. Under `-m` the
module is executed again as a new module, so a stand-in set on the daemon module's own
globals would not reach it: stand-ins are set on the modules a daemon imports from (the
engine, the scheduler, the clients) before it is imported.

**How a daemon ends.** By a clean exit raised from inside the process, never by a signal:

- `kb-mcp-ingestd` parks its main thread on `threading.Event().wait()`. The harness makes
  that wait run one round of every scheduler lane on the main thread and then raise
  `SystemExit(0)` (`output_harness.one_round_of_lanes`). With the push receiver on, the
  daemon serves instead of parking, and ends as the other servers do.
- `kb-mcp-reanalyzed`, `kb-mcp-entity-resolved` and `kb-mcp-consolidated` end on a
  `KeyboardInterrupt` raised by a stand-in where each already handles one (its wait
  between passes), so each prints its own "shutting down" line.
- A uvicorn server (`kb-agent-gateway`, `kb-dashboard-api`, the push receiver, the HTTP
  API) ends when a helper thread, having made the scenario's requests, sets `should_exit` on the server
  it captured (`output_harness.serve_until`). Each is given port 0 and binds a port of
  its own choosing, which the requests are sent to: a port chosen before the process
  starts could be taken by another socket first, and the server would then stop at
  start with status 1 and none of its lines.

`SURFACE_SCENARIOS` names the scenarios whose output follows the public surface by
design; only their goldens may be re-recorded, in the commit that changes the surface.
This package has none.

Everything here is invented: example.com addresses, placeholder names, files under the
run's own temporary directory.
"""
from __future__ import annotations

import os
import sys

try:                                       # imported by the test, as part of `tests`
    from tests import output_harness as H
except ImportError:                        # run as the driver, from its own directory
    import output_harness as H

Scenario = H.Scenario

# The modules `kb serve` starts with `python -m`: each needs a scenario started as a
# module and one started through main(). kb_mcp.server's are in the sibling package.
MODULES = ("kb_core.ingest.daemon", "kb_core.analysis.daemon",
           "kb_core.entity_resolve_daemon", "kb_core.consolidate_daemon",
           "kb_core.httpapi")

SURFACE_SCENARIOS: tuple[str, ...] = ()

SCENARIOS: dict[str, Scenario] = {}


def scenario(name: str, **settings):
    def register(run):
        SCENARIOS[name] = Scenario(run=run, **settings)
        return run
    return register


# ---- fixtures a scenario writes into its temporary directory -------------------------------

REGISTRY = '''[owner]
emails = ["owner@example.com"]
database = "kb_example"

[tenant.acme]
emails = ["ada@example.com"]
database = "kb_t_acme"
agent_secret = "{secret}"
db_password = "{password}"
vault_layer = "Notes"
policy = "tenants/acme/policy.toml"
'''
# Plainly not credentials, and of no shape a secret scanner looks for.
AGENT_SECRET = "a" * 64
DB_PASSWORD = "p" * 40


def registry_env(context: H.Context) -> dict:
    """A tenant registry with the owner and one tenant, `acme`, in the run's directory."""
    path = context.tmp / "tenants.toml"
    path.write_text(REGISTRY.format(secret=AGENT_SECRET, password=DB_PASSWORD))
    policy = context.tmp / "tenants" / "acme" / "policy.toml"
    policy.parent.mkdir(parents=True, exist_ok=True)
    policy.write_text("")
    return {"KB_TENANTS_CONFIG": str(path), "KB_DATABASE_URL":
            "postgresql://kb_app:example@db.example.com:5432/kb_example"}


def no_registry(context: H.Context) -> dict:
    """No tenant registry: the variable names a file that is not there, so no scenario
    reads the one a checkout may hold."""
    return {"KB_TENANTS_CONFIG": str(context.tmp / "tenants.toml")}


# ---- commands: the cheapest real run of each ------------------------------------------------

@scenario("tenants_env", env=registry_env, module="kb_core.tenants", starts="module")
def tenants_env():
    """`python -m kb_core.tenants env <slug>`: a service script evaluates this stdout in a
    shell, so it must never gain a byte."""
    H.run_module("kb_core.tenants", "env", "acme")


@scenario("tenants_usage", env=no_registry)
def tenants_usage():
    H.run_module("kb_core.tenants")


@scenario("tenant_list", env=registry_env)
def tenant_list():
    H.run_main("kb_core.tenant_cli", "list", name="kb-tenant")


@scenario("policy_show", env=no_registry)
def policy_show():
    """`kb-policy show` with no policy file: the policy loader's "shipped defaults" line
    on stderr, then the command's own answer on stdout."""
    H.run_main("kb_core.policy", "show", name="kb-policy")


@scenario("config_check", env=no_registry)
def config_check():
    H.run_module("kb_core.config", "check")


@scenario("library_status", env=no_registry)
def library_status():
    H.run_main("kb_core.library_client", "status", name="kb-library")


@scenario("entity_hygiene_refusal", env=no_registry)
def entity_hygiene_refusal():
    H.run_main("kb_core.entity_hygiene", name="kb-entity-hygiene")


@scenario("reset_entities_help", env=no_registry, argparse=True)
def reset_entities_help():
    H.run_main("kb_core.reset_entities", "--help", name="kb-reset-entities")


@scenario("prune_instances_usage", env=no_registry, argparse=True)
def prune_instances_usage():
    H.run_main("kb_core.prune_instances", name="kb-prune-instances")


@scenario("denoise_instances_help", env=no_registry, argparse=True)
def denoise_instances_help():
    H.run_main("kb_core.denoise_instances", "--help", name="kb-denoise-instances")


@scenario("consolidate_help", env=no_registry, argparse=True)
def consolidate_help():
    H.run_main("kb_core.consolidate_cli", "--help", name="kb-consolidate")


# A pg_dump and an age that write a file and nothing else, so `kb-backup` runs for real
# against nothing: the tenant `acme`'s dump fails when `FAIL_DUMP` is set.
_STUB_PG_DUMP = """#!/bin/sh
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --file) out="$2"; shift ;;
    --dbname) case "$2" in *kb_t_acme*) [ -n "$FAIL_DUMP" ] && exit 3 ;; esac; shift ;;
  esac
  shift
done
echo dump > "$out"
"""
_STUB_AGE = """#!/bin/sh
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in --output) out="$2"; shift ;; esac
  shift
done
echo encrypted > "$out"
"""


def backup_env(fail: bool):
    def env(context: H.Context) -> dict:
        bin_dir = context.tmp / "bin"
        bin_dir.mkdir(exist_ok=True)
        for name, text in (("pg_dump", _STUB_PG_DUMP), ("age", _STUB_AGE)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        return {**registry_env(context), "KB_PG_BIN": str(bin_dir),
                "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                "KB_BACKUP_DIR": str(context.tmp / "backups"),
                "KB_BACKUP_AGE_RECIPIENT": "age1examplerecipient", **({"FAIL_DUMP": "1"} if fail else {})}
    return env


@scenario("backup_run", env=backup_env(False))
def backup_run():
    """`kb-backup` for real, as the service script runs it, against stub dump tools."""
    H.run_main("kb_core.backup", "run", name="kb-backup")


@scenario("backup_failure", env=backup_env(True))
def backup_failure():
    """One database's dump fails: its FAILED line, the summary line and exit status 1."""
    H.run_main("kb_core.backup", "run", name="kb-backup")


@scenario("backup_usage", env=no_registry, argparse=True)
def backup_usage():
    H.run_main("kb_core.backup", name="kb-backup")


@scenario("run_help", env=no_registry, argparse=True)
def run_help():
    """`kb-run --help`, never a bare `kb-run`: in a checkout that starts the services."""
    H.run_main("kb_core.run_stack", "--help", name="kb-run")


@scenario("turns_rebuild_usage", env=no_registry, argparse=True)
def turns_rebuild_usage():
    H.run_main("kb_core.turns_rebuild", name="kb-turns-rebuild")


@scenario("embed_backfill_usage", env=no_registry, argparse=True)
def embed_backfill_usage():
    H.run_main("kb_core.embed_backfill", name="kb-embed-backfill")


# ---- what the daemon scenarios share --------------------------------------------------------

# A routing file of the run's own: every completion task on claude-cli, capped, and the
# two tasks the shipped file keeps on the local server. No client built from it is ever
# called by a scenario that names it, unless the scenario says so.
ROUTING = '[provider.claude-cli]\nmodel = "example-model"\nconcurrency = 2\n' + "".join(
    f'[task.{task}]\nprovider = "{provider}"\n' for task, provider in (
        ("entity_gate", "claude-cli"), ("discover_classes", "claude-cli"),
        ("classify_memory", "claude-cli"), ("extract_entities", "claude-cli"),
        ("doc_kind", "local"), ("describe_entity", "claude-cli"),
        ("merge_judge", "claude-cli"), ("meaning_gate", "claude-cli"),
        ("concept_label", "claude-cli"), ("curate_parse", "claude-cli"),
        ("embed", "local")))

SOURCES = """[obsidian]
enabled = true
is_enrichable = true
period_seconds = 0

[webhook]
enabled = true
is_enrichable = false
period_seconds = 60
"""


def daemon_env(context: H.Context, **more: str) -> dict:
    """What every daemon scenario runs with: no kb.toml (as an install that names none),
    its own routing and sources files, no tenant registry, one retired routing variable
    (so the router's warning about it is in the capture), and a database address that is
    never dialled unless the scenario has a database."""
    routing = context.tmp / "inference.toml"
    routing.write_text(ROUTING)
    sources = context.tmp / "sources.toml"
    sources.write_text(SOURCES)
    env = {**no_registry(context), "KB_INFERENCE_ROUTING": str(routing),
           "KB_SOURCES_CONFIG": str(sources), "KB_INFERENCE_PROVIDER": "anthropic"}
    if context.dsn is None:
        env["KB_DATABASE_URL"] = "postgresql://kb_app:example@db.example.com:5432/kb_example"
    env.update(more)
    return env


def stand_in_engine(kb) -> None:
    """Give every engine this process opens the stand-in `kb` and no database: the pool,
    the migration run and the type registry are replaced on kb_core.engine, as this
    package's daemon tests replace them."""
    import kb_core.engine as engine

    engine.open_pool = lambda *args, **kwargs: _NoPool()
    engine.migrate_pool = lambda *args, **kwargs: []
    engine.default_registry = lambda: object()
    engine.KnowledgeBase = lambda *args, **kwargs: kb


class _NoPool:
    def close(self):
        pass


class _Listener:
    """Stands where a daemon opens its LISTEN connection. `script` is one step per wait:
    a list of payloads to deliver, or an exception to raise."""
    closed = False
    script: list = []

    def execute(self, _sql):
        return None

    def notifies(self, *, timeout=None):
        import types

        step = _Listener.script.pop(0) if _Listener.script else KeyboardInterrupt()
        if isinstance(step, BaseException):
            raise step
        return iter([types.SimpleNamespace(payload=payload) for payload in step])

    def close(self):
        self.closed = True


def stand_in_listener(*script) -> None:
    """Replace kb_core.db.connect (the daemons' LISTEN connection) and make sleeping
    instant. When the script runs out the wait raises KeyboardInterrupt, which each
    daemon handles by printing its "shutting down" line."""
    import time

    import kb_core.db as db

    _Listener.script = list(script)
    db.connect = lambda *args, **kwargs: _Listener()
    time.sleep = H.on_main_thread(lambda _seconds: None, time.sleep)


def stub_inference(**settings) -> None:
    """Start the stand-in inference server and point this process's daemons at it."""
    os.environ["KB_INFERENCE_URL"] = H.StubInference(**settings).url


# ---- kb-mcp-reanalyzed ----------------------------------------------------------------------

NODE_A = "00000000-0000-4000-8000-00000000000a"
NODE_B = "00000000-0000-4000-8000-00000000000b"
NODE_C = "00000000-0000-4000-8000-00000000000c"
NODE_D = "00000000-0000-4000-8000-00000000000d"


class _ReanalysisKB:
    """The KnowledgeBase the re-analysis daemon and its worker see: three nodes due, a
    dependency hash that fails on its first and third reading, and a provider pause that
    is in force once a pass has reported its provider unavailable."""

    def __init__(self, *, failing_reads=(1, 3)):
        from datetime import datetime, timezone

        from kb_core.policy import DEFAULT_POLICY

        self.policy = DEFAULT_POLICY
        self.preferences = None
        self._failing_reads = failing_reads
        self._hash_calls = 0
        self._paused = None
        self._drained = False
        self.until = datetime(2031, 1, 1, tzinfo=timezone.utc)

    def active_class_hash(self):
        self._hash_calls += 1
        if self._hash_calls in self._failing_reads:
            raise RuntimeError("database unavailable")
        return "classes"

    def doc_kind_vocab_hash(self):
        return "kinds"

    def adopt_vocabulary_cursors(self, *, class_hash, kind_hash):
        return 42

    def provider_paused(self, provider):
        return self.until if provider == self._paused else None

    def pause_provider(self, provider, *, until, reason):
        self._paused = provider

    def due_for_reanalysis(self, sources, *, class_hash, kind_hash, limit):
        import types
        from uuid import UUID

        reasons = types.SimpleNamespace(due_gate=True, due_class=True, due_kind=True)
        return [(types.SimpleNamespace(id=UUID(node), source="obsidian"), reasons)
                for node in (NODE_A, NODE_B, NODE_C)]

    def due_for_backfill(self, sources, *, before, limit):
        import types
        from uuid import UUID

        if self._drained:
            return []
        self._drained = True
        return [types.SimpleNamespace(id=UUID(NODE_D), source="obsidian")]

    def crawlable_node(self, node_id, sources):
        import types

        return types.SimpleNamespace(id=node_id, source="obsidian")

    def recrawl_fingerprint(self, node_id):
        return ()

    def mark_analyzed(self, node_id, **cursors):
        pass

    def mark_analysis_failed(self, node_id, **cursors):
        pass


class _RecrawlEnricher:
    """Stands where the daemon builds its LLMEnricher: each node meets a different end."""

    def __init__(self, *args, **kwargs):
        pass

    def enrich(self, node, kb, only=None):
        from kb_core.ingest.inference import ProviderUnavailable
        from kb_core.reply import MalformedReply

        if str(node.id) == NODE_A:
            raise RuntimeError("the model process ended")
        if str(node.id) == NODE_B:
            bad = MalformedReply("entities[0].types", "a list of strings")
            bad.call, bad.route = "extract_entities", "claude-cli:example-model"
            raise bad
        if str(node.id) == NODE_C:
            raise ProviderUnavailable("session limit reached", provider="claude-cli",
                                      until=kb.until)
        return {"passes": ["entity_gate", "extract_entities", "doc_kind"]}


class _RecrawlEmbedder:
    provider = "local"

    def enrich(self, node, kb, only=None):
        return None


def _reanalysis_stand_ins(kb) -> None:
    import kb_core.ingest.embedding as embedding
    import kb_core.ingest.llm as llm

    stand_in_engine(kb)
    llm.LLMEnricher = _RecrawlEnricher
    embedding.build_embedding_enricher = lambda env, kb=None: _RecrawlEmbedder()
    stub_inference()


class _Pool:
    """A pool for the one statement the backfill asks before it starts."""

    def connection(self):
        import contextlib
        import types
        from datetime import datetime, timezone

        now = {"now": datetime(2031, 1, 1, tzinfo=timezone.utc)}
        conn = types.SimpleNamespace(
            execute=lambda _sql: types.SimpleNamespace(fetchone=lambda: now))
        return contextlib.nullcontext(conn)

    def close(self):
        pass


def _reanalyzed(how: str) -> None:
    import psycopg

    _reanalysis_stand_ins(_ReanalysisKB())
    stand_in_listener([],                                   # after the failed tick
                      ["not-a-node-id", NODE_D],            # two manual re-crawl requests
                      psycopg.OperationalError("the connection is lost"))
    H.start("kb_core.analysis.daemon", how, name="kb-mcp-reanalyzed")


@scenario("reanalyzed", env=lambda c: daemon_env(c, KB_REANALYZE_PERIOD="0"),
          module="kb_core.analysis.daemon", starts="module")
def reanalyzed():
    """`python -m kb_core.analysis.daemon`, as `kb serve` starts it: the start lines, a
    cursor adoption that fails once (a traceback on stderr), a tick whose dependency hash
    fails (another), a tick where one node fails with a traceback, one has a bad reply
    and one meets an unavailable provider, the pause that follows, two manual re-crawl
    requests, a dropped wake channel, and the shutdown."""
    _reanalyzed("module")


@scenario("reanalyzed_main", env=lambda c: daemon_env(c, KB_REANALYZE_PERIOD="0"),
          module="kb_core.analysis.daemon", starts="main")
def reanalyzed_main():
    """The same run started as the console script starts it."""
    _reanalyzed("main")


@scenario("reanalyzed_adopt_only", env=daemon_env,
          module="kb_core.analysis.daemon", starts="main")
def reanalyzed_adopt_only():
    """`kb-mcp-reanalyzed --adopt-only`: the service that adopts the vocabulary cursors
    before any other service starts, and exits."""
    _reanalysis_stand_ins(_ReanalysisKB(failing_reads=()))
    H.run_main("kb_core.analysis.daemon", "--adopt-only", name="kb-mcp-reanalyzed")


@scenario("reanalyzed_backfill", env=daemon_env,
          module="kb_core.analysis.daemon", starts="main")
def reanalyzed_backfill():
    """`kb-mcp-reanalyzed --backfill`: one node analysed, the progress line, and done."""
    import kb_core.engine as engine

    _reanalysis_stand_ins(_ReanalysisKB(failing_reads=()))
    engine.open_pool = lambda *args, **kwargs: _Pool()
    H.run_main("kb_core.analysis.daemon", "--backfill", name="kb-mcp-reanalyzed")


# ---- kb-mcp-entity-resolved -----------------------------------------------------------------

def _scripted(*steps):
    """A callable that plays `steps` in order, one per call: a value is returned, an
    exception is raised. Called once more than it has steps, it raises
    KeyboardInterrupt."""
    left = list(steps)

    def play(*args, **kwargs):
        step = left.pop(0) if left else KeyboardInterrupt()
        if isinstance(step, BaseException):
            raise step
        return step
    return play


def _entity_resolved(how: str) -> None:
    import time

    import kb_core.entity_resolve as entity_resolve
    from kb_core.ingest.inference import ProviderUnavailable

    stand_in_engine(object())
    entity_resolve.run_once = _scripted(
        {"described": 4, "reembedded": 3, "candidates": 2, "staged": 1, "blocked": 1},
        {"described": 0, "reembedded": 3, "candidates": 0, "staged": 0, "blocked": 0,
         "paused": {"describe": "claude-cli", "judge": "claude-cli"}},
        ProviderUnavailable("no agent answered", provider="agent", until=None),
        RuntimeError("the candidate scan was cancelled"))
    # One sleep per pass: the fifth wait is the interrupt the daemon shuts down on.
    time.sleep = H.on_main_thread(_scripted(None, None, None, None), time.sleep)
    H.start("kb_core.entity_resolve_daemon", how, name="kb-mcp-entity-resolved")


@scenario("entity_resolved", env=daemon_env,
          module="kb_core.entity_resolve_daemon", starts="module")
def entity_resolved():
    """`python -m kb_core.entity_resolve_daemon`: the start lines, a pass, a pass with
    paused roles, an unavailable provider, a failed pass, and the shutdown."""
    _entity_resolved("module")


@scenario("entity_resolved_main", env=daemon_env,
          module="kb_core.entity_resolve_daemon", starts="main")
def entity_resolved_main():
    """The same run started as the console script starts it."""
    _entity_resolved("main")


def tenant_daemon_env(context: H.Context) -> dict:
    """A tenant's daemon, as a service script starts one: KB_TENANT, the registry, and
    the tenant's policy file. KB_CONFIG is set as well, which a tenant process ignores
    and says so; embedding is off."""
    ignored = context.tmp / "kb.toml"
    ignored.write_text("")
    return {**daemon_env(context), **registry_env(context), "KB_TENANT": "acme",
            "KB_POLICY_CONFIG": str(context.tmp / "tenants" / "acme" / "policy.toml"),
            "KB_CONFIG": str(ignored), "KB_EMBED_ENABLED": "0"}


@scenario("entity_resolved_tenant", env=tenant_daemon_env)
def entity_resolved_tenant():
    """A tenant's entity-resolution daemon (KB_TENANT set): the engine's notice that
    KB_CONFIG is ignored, on stderr, the "embedding is off" line, one pass, shutdown."""
    import time

    import kb_core.entity_resolve as entity_resolve

    stand_in_engine(object())
    entity_resolve.run_once = _scripted(
        {"described": 1, "reembedded": 0, "candidates": 0, "staged": 0, "blocked": 0})
    time.sleep = H.on_main_thread(_scripted(), time.sleep)
    H.run_main("kb_core.entity_resolve_daemon", name="kb-mcp-entity-resolved")


# ---- kb-mcp-consolidated --------------------------------------------------------------------

class _ConsolidationKB:
    """The KnowledgeBase the consolidation daemon sees: two orphaned runs to sweep, one
    manual request on the second poll, and a labelling provider paused on the fourth."""

    def __init__(self):
        from datetime import datetime, timezone

        self._polls = 0
        self._until = datetime(2031, 1, 1, tzinfo=timezone.utc)

    def prompt(self, name):
        return "a prompt"

    def sweep_orphaned_concept_runs(self):
        return 2

    def claim_consolidation_requests(self):
        self._polls += 1
        return [7] if self._polls == 2 else []

    def release_consolidation_requests(self, ids):
        pass

    def finish_consolidation_requests(self, ids, run_id, error):
        pass

    def consolidation_signal(self):
        return {}

    def provider_paused(self, provider):
        return self._until if self._polls == 4 else None


_RUN = {"run_id": 11, "communities": 9, "kept": 6, "created": 2, "updated": 4, "retired": 1,
        "discarded": 3, "hub_dropped": 1, "concepts_revived": 0, "labels_reused": 4,
        "label_calls": 2, "held_incoherent": 0, "concept_strikes": 1, "struck_out": 0,
        "partition_kept": True}


def _consolidated(how: str) -> None:
    import types

    import psycopg

    import kb_core.consolidate as consolidate
    from kb_core.ingest.inference import ProviderUnavailable
    from kb_core.knowledge_base import ConsolidationBusy

    stand_in_engine(_ConsolidationKB())
    consolidate.build_consolidation_clients = lambda env, pool=None, kb=None: (
        types.SimpleNamespace(provider="claude-cli"), object())
    # One answer per poll that asks the churn gate (the second poll is a manual request).
    consolidate.should_consolidate = _scripted(
        (True, "churn"), (False, "quiet: a write 12s ago"), (True, "backstop"),
        (True, "churn"), (True, "churn"), (True, "churn"), (False, "idle"))
    consolidate.run_once = _scripted(
        {**_RUN, "label_failures": 2, "label_error": "TimeoutError", "embed_failures": 1,
         "embed_error": "HTTP 404 from http://127.0.0.1:8001/embed",
         "lobe_error": "no lobe has three concepts"},
        {**_RUN, "run_id": 12, "lobes": 3, "lobes_new": 1, "lobes_retired": 0,
         "lobes_rejected": 0, "concepts_unassigned": 1, "lobes_revived": 0,
         "lobe_reclustered": False, "lobe_drift": 0.02, "lobes_placed": 5},
        ConsolidationBusy("a kb-consolidate --apply pass holds the lock"),
        ProviderUnavailable("session limit reached", provider="claude-cli", until=None),
        RuntimeError("the graph could not be built"))
    stand_in_listener([], [], [], [], [], [], psycopg.OperationalError("the connection is lost"))
    H.start("kb_core.consolidate_daemon", how, name="kb-mcp-consolidated")


@scenario("consolidated", env=daemon_env, module="kb_core.consolidate_daemon", starts="module")
def consolidated():
    """`python -m kb_core.consolidate_daemon`: the sweep and start lines, a run with all
    three warnings, a manual run with its lobe line, two holds (quiet, provider paused), a
    deferral, an unavailable provider, a failed pass, a dropped wake channel, shutdown."""
    _consolidated("module")


@scenario("consolidated_main", env=daemon_env,
          module="kb_core.consolidate_daemon", starts="main")
def consolidated_main():
    """The same run started as the console script starts it."""
    _consolidated("main")


# ---- kb-mcp-ingestd -------------------------------------------------------------------------

# Not a credential: long enough and varied enough for the receiver to accept as a key.
INGEST_KEY = "fake-ingest-key-for-output-goldens-0000"

NOTES = {"alpha.md": "# Alpha\n\nThe orchard gate is painted green.\n",
         "beta.md": "# Beta\n\nThe cider press is cleaned on Fridays.\n"}


def ingest_env(context: H.Context, **more: str) -> dict:
    """The ingest daemon on an install with no kb.toml: a notes folder of two notes for
    the `obsidian` source, the `webhook` push source, the receiver off."""
    vault = context.tmp / "vault"
    vault.mkdir(exist_ok=True)
    for name, text in NOTES.items():
        (vault / name).write_text(text)
    return daemon_env(context, **{"KB_OBSIDIAN_VAULT": str(vault), "KB_INGEST_RECEIVER": "0",
                                  "KB_OBSIDIAN_STAMP": "0", **more})


class _QuietEnricher:
    """Stands where the daemon builds its LLMEnricher: no model is called."""

    def __init__(self, *args, **kwargs):
        pass

    def enrich(self, node, kb, only=None):
        return None


def _no_model_calls() -> None:
    import kb_core.ingest.llm as llm

    llm.LLMEnricher = _QuietEnricher


def _seed_tick(context: H.Context, kb) -> None:
    """One pushed event waiting in the inbox for the drain."""
    from kb_core.ingest.inbox import Inbox

    Inbox(kb._pool).append("webhook", external_id="evt-1", event_type="note.created",
                           payload={"external_id": "evt-1", "title": "Pushed",
                                    "content": "The ladder is in the barn."})


@scenario("ingestd", env=ingest_env, seed=_seed_tick, database=True,
          module="kb_core.ingest.daemon", starts="main",
          subs=((r"due in \d+s", "due in <n>s"),))
def ingestd():
    """`kb-mcp-ingestd` as its console script starts it, on a real database: the start
    lines (routing, the inference server found, embedding on, scheduler up, receiver
    disabled), then one round of each lane: a pull of two notes and a drain of one pushed
    event (the lines build_jobs writes through its `log`), an enrichment batch during
    which the pause check fails once (the worker's "proceeding as not paused" line) and
    whose first embedding records this database's embedder (a notice on stderr), a
    promotion sweep, and the tick line of each lane."""
    from kb_core.knowledge_base import KnowledgeBase

    _no_model_calls()
    stub_inference()
    real = KnowledgeBase.provider_paused
    failed = []

    def provider_paused(self, provider):
        frame = sys._getframe(1)
        for _ in range(3):                 # the worker asks from inside a generator
            if frame is not None and frame.f_code.co_name == "_held" and not failed:
                failed.append(provider)
                raise RuntimeError("the connection is lost")
            frame = frame.f_back if frame is not None else None
        return real(self, provider)

    KnowledgeBase.provider_paused = provider_paused
    H.one_round_of_lanes()
    H.run_main("kb_core.ingest.daemon", name="kb-mcp-ingestd")


def _seed_trouble(context: H.Context, kb) -> None:
    """A note left at 'processing' by a daemon that stopped mid-batch, and a paused
    provider."""
    from datetime import datetime, timezone

    from kb_core.domain import NodeRecord

    node = kb.upsert(NodeRecord(source="agent", external_id="stranded", type="note",
                                content="The well cover is loose.", slug="stranded",
                                parent_path=""))
    with kb._pool.connection() as conn:
        conn.execute("UPDATE nodes SET enrichment_status = 'processing' WHERE id = %s",
                     (node.id,))
    kb.pause_provider("claude-cli", until=datetime(2031, 1, 1, tzinfo=timezone.utc),
                      reason="session limit reached")


@scenario("ingestd_trouble", env=ingest_env, seed=_seed_trouble, database=True,
          module="kb_core.ingest.daemon", starts="module",
          subs=((r"due in \d+s", "due in <n>s"),))
def ingestd_trouble():
    """`python -m kb_core.ingest.daemon`, as `kb serve` starts it, when things are wrong:
    the inference server answers but has no model (a WARNING line), a note is requeued
    from 'processing', enrichment is paused by a provider pause, and the promotion job
    fails (the scheduler's "job failed" line)."""
    import kb_core.ingest.promotion as promotion

    _no_model_calls()
    stub_inference(health={"ollama": "up", "model": "example-model",
                           "model_available": False})

    def run(self):
        raise RuntimeError("the candidate table is locked")

    promotion.EntityPromotionWorker.run = run
    H.one_round_of_lanes()
    H.run_module("kb_core.ingest.daemon", name="kb-mcp-ingestd")


REFUSED_CONFIG = """[database]
url = { env = "KB_DATABASE_URL" }
schema = "public"

[[source]]
name = "orders"
connector = "example_orders.connectors:OrdersDecoder"

[ingest]
receiver = { enabled = false }
"""


def _refused_config(context: H.Context) -> dict:
    config = context.tmp / "kb.toml"
    config.write_text(REFUSED_CONFIG)
    return {**no_registry(context), "KB_CONFIG": str(config)}


@scenario("ingestd_config_refusal", database=True, env=_refused_config)
def ingestd_config_refusal():
    """A kb.toml whose source names a connector that does not import: the daemon stops
    with one line on stderr and exit status 1, before anything is migrated."""
    H.run_main("kb_core.ingest.daemon", name="kb-mcp-ingestd")


def _unsigned_push(server) -> None:
    H.request("POST", "/ingest/webhook", body=b"{}",
              headers={"Content-Type": "application/json"})


@scenario("ingestd_receiver", database=True, drop=H.UVICORN_LINES,
          env=lambda c: ingest_env(c, KB_INGEST_RECEIVER="1", KB_INGEST_SECRET=INGEST_KEY,
                                   KB_INGEST_PORT="0"))
def ingestd_receiver():
    """The ingest daemon with its push receiver on: the start lines, then one unsigned
    push, which the receiver refuses and logs. The scheduler's lanes are held and never
    run here; the server ends when the request has been answered."""
    _no_model_calls()
    stub_inference()
    H.one_round_of_lanes()
    H.serve_until(_unsigned_push)
    H.run_main("kb_core.ingest.daemon", name="kb-mcp-ingestd")



@scenario("reanalyzed_tenant", env=lambda c: tenant_daemon_env(c),
          module="kb_core.analysis.daemon", starts="main")
def reanalyzed_tenant():
    """A tenant's re-analysis daemon running a backfill: the engine resolves its config,
    so its notice that KB_CONFIG is ignored in a tenant process is on stderr. Another
    part of the process registered a different concurrency cap for claude-cli first, so
    the limiter's "first registration wins" warning is in the capture too."""
    import kb_core.engine as engine
    from kb_core.inference_limits import ProviderLimiter

    ProviderLimiter({"claude-cli": 5})
    _reanalysis_stand_ins(_ReanalysisKB(failing_reads=()))
    engine.open_pool = lambda *args, **kwargs: _Pool()
    H.run_main("kb_core.analysis.daemon", "--backfill", name="kb-mcp-reanalyzed")


class _FailingJudge:
    """A completion client whose every call times out."""
    provider = "claude-cli"
    model = "example-model"

    def complete(self, *args, **kwargs):
        raise TimeoutError("no reply within 120 seconds")


def _seed_lookalikes(context: H.Context, kb) -> None:
    """Two entities whose names are near enough for the scan to pair them."""
    kb.upsert_entity("Orchard Press")
    kb.upsert_entity("Orchard Presse")


@scenario("entity_resolved_judge_fails", env=lambda c: daemon_env(c, KB_EMBED_ENABLED="0"),
          seed=_seed_lookalikes, database=True)
def entity_resolved_judge_fails():
    """One real pass of the entity-resolution daemon on a real database, with embedding
    off and a model that never answers: the pass pairs two look-alike entities by name,
    the merge judge fails on the pair, and the engine says once how many pairs it skipped
    ("merge judge: skipped", on stderr)."""
    import time

    from kb_core.inference_routing import InferenceRouter

    InferenceRouter.client_for = lambda self, task: _FailingJudge()
    time.sleep = H.on_main_thread(_scripted(), time.sleep)
    H.run_main("kb_core.entity_resolve_daemon", name="kb-mcp-entity-resolved")


# ---- kb-agent-gateway -----------------------------------------------------------------------

def _gateway_client(server) -> None:
    """One request that names the tenant and carries nothing else (refused, and logged
    through the gateway's logger); the registry file is then broken, so the next request
    meets a registry that cannot be reloaded (the registry's own WARNING, on stderr); and
    one INFO record through the gateway module's logger, as its routes write one."""
    import kb_core.gateway.app as gateway

    headers = {"x-kb-tenant": "acme", "Content-Type": "application/json"}
    H.request("POST", "/v1/notes", body=b"{}", headers=headers)
    registry = H.tmp() / "tenants.toml"
    registry.write_text("[tenant.acme]\nemails = []\n")
    later = registry.stat().st_mtime + 5
    os.utime(registry, (later, later))
    H.request("POST", "/v1/notes", body=b"{}", headers=headers)
    gateway.log.info("manifest tenant=%s generation=%d ids=%d", "acme", 3, 0)


@scenario("agent_gateway", drop=H.UVICORN_LINES,
          env=lambda c: {**registry_env(c), "KB_GATEWAY_PORT": "0"})
def agent_gateway():
    """`kb-agent-gateway` with its real logging setup (time, logger, level, message):
    see `_gateway_client` for what is asked of it. No tenant database is opened: the INFO
    line is written through the module's own logger, not by an authenticated request."""
    import kb_core.tenants as tenants

    tenants._RELOAD_CHECK_S = 0.0
    H.serve_until(_gateway_client)
    H.run_main("kb_core.gateway.app", name="kb-agent-gateway")


# ---- the HTTP API (python -m kb_core.httpapi) -----------------------------------------------

# Plainly not a credential: it is long enough for the strength rule and says what it is.
HTTP_SECRET = "fake-http-secret-for-output-goldens-0000"
HTTP_CONFIG = """[database]
schema = "public"

[http]
enabled = {enabled}
host = "{host}"
port = {port}
{secret}"""


def http_env(context: H.Context, *, enabled: bool = True, host: str = "127.0.0.1",
             secret: bool = True) -> dict:
    """A kb.toml with an `[http]` table, on an install with embedding off. The listener
    is told port 0 in the file, so it binds a port of its own choosing; the variable
    that says so here is read by nothing but the harness's port rule."""
    port = "0"
    config = context.tmp / "kb.toml"
    config.write_text(HTTP_CONFIG.format(
        enabled=str(enabled).lower(), host=host, port=port,
        secret='secret = { env = "ORCHARD_HTTP_SECRET" }\n' if secret else ""))
    env = {**no_registry(context), "KB_CONFIG": str(config), "KB_EMBED_ENABLED": "0",
           "KB_OUTPUT_HTTP_PORT": port, "ORCHARD_HTTP_SECRET": HTTP_SECRET}
    if context.dsn is None:
        env["KB_DATABASE_URL"] = "postgresql://kb_app:example@db.example.com:5432/kb_example"
    return env


def _http_client(server) -> None:
    """The health check, a search with no credential (denied, and said once on the
    listener's logger), the same search with it, and a write that has no route."""
    search = {"Content-Type": "application/json"}
    body = b'{"query": "orchard gate"}'
    with_secret = {**search, "Authorization": f"Bearer {HTTP_SECRET}"}
    answers = [H.request("GET", "/healthz"),
               H.request("POST", "/v1/search", body=body, headers=search),
               H.request("POST", "/v1/search", body=body, headers=with_secret),
               H.request("POST", "/v1/memories", body=b"{}", headers=with_secret)]
    statuses = [status for status, _headers, _body in answers]
    assert statuses == [200, 401, 200, 405], statuses


def _http_api(how: str) -> None:
    H.serve_until(_http_client)
    H.start("kb_core.httpapi" if how == "module" else "kb_core.httpapi.__main__", how)


@scenario("httpapi", env=http_env, database=True, drop=H.UVICORN_LINES,
          module="kb_core.httpapi", starts="module")
def httpapi():
    """`python -m kb_core.httpapi`, as `kb serve` starts it, on a real database with a
    secret: the policy line, and the one line a denied request leaves on stderr. The
    line the listener writes for every request is at INFO, which a default run does not
    print."""
    _http_api("module")


@scenario("httpapi_main", env=http_env, database=True, drop=H.UVICORN_LINES,
          module="kb_core.httpapi", starts="main")
def httpapi_main():
    """The same listener started by calling its `main()`: the same lines."""
    _http_api("main")


@scenario("httpapi_off", env=lambda c: http_env(c, enabled=False))
def httpapi_off():
    """A config that leaves the listener off: one line on stderr and exit status 1,
    before a database is opened."""
    H.run_module("kb_core.httpapi")


@scenario("httpapi_open_refusal", env=lambda c: http_env(c, host="0.0.0.0", secret=False))
def httpapi_open_refusal():
    """A host off loopback with no secret: one line on stderr naming the setting, and
    exit status 1. Nothing is bound and no database is opened."""
    H.run_module("kb_core.httpapi")


# ---- kb-dashboard-api -----------------------------------------------------------------------

@scenario("dashboard_refusal", env=lambda c: {**no_registry(c), "KB_DASHBOARD_AUTH": "sso"})
def dashboard_refusal():
    """An auth mode the dashboard API does not know: one line on stderr, exit status 1."""
    H.run_main("dashboard.api.app", name="kb-dashboard-api")


def _healthz(server) -> None:
    H.request("GET", "/healthz")


@scenario("dashboard", database=True, drop=H.UVICORN_LINES,
          env=lambda c: daemon_env(c, KB_DASHBOARD_PORT="0",
                                   KB_DB_VIEWER_PASSWORD="password"))
def dashboard():
    """`kb-dashboard-api` on a real database: the start-up notice about a weak database
    browser password, then one /healthz while the inference server answers 500, which the
    API logs as a warning with its traceback (the logger has no handler of its own, so
    the line reaches stderr through Python's last-resort handler)."""
    stub_inference(health=500)
    H.serve_until(_healthz)
    H.run_main("dashboard.api.app", name="kb-dashboard-api")


# ---- kb-healthcheck, kb-mcp-sync, kb-embed-backfill ------------------------------------------

LOCAL_ROUTING = "".join(f'[task.{task}]\nprovider = "local"\n' for task in (
    "entity_gate", "discover_classes", "classify_memory", "extract_entities", "doc_kind",
    "describe_entity", "merge_judge", "meaning_gate", "concept_label", "curate_parse",
    "embed"))


def local_env(context: H.Context, **more: str) -> dict:
    """An install whose every task is on the local inference server: nothing in the run
    looks for a `claude` command."""
    routing = context.tmp / "inference.toml"
    routing.write_text(LOCAL_ROUTING)
    return {**no_registry(context), "KB_INFERENCE_ROUTING": str(routing),
            "KB_SUPERVISOR": "none", **more}


def _healthcheck() -> None:
    """Run the real probe with the two things it does outside the process taken away:
    the desktop notification, and any command it would run."""
    import subprocess

    import kb_core.healthcheck as healthcheck

    def refuse(*args, **kwargs):
        raise AssertionError(f"the health check ran a command: {args!r}")

    healthcheck._notify = lambda title, message: None
    subprocess.run = refuse
    stub_inference()
    H.run_main("kb_core.healthcheck", name="kb-healthcheck")


@scenario("healthcheck", env=local_env, database=True)
def healthcheck():
    """`kb-healthcheck` on a healthy, empty database: its "ok" line."""
    _healthcheck()


def _seed_pause(context: H.Context, kb) -> None:
    from datetime import datetime, timezone

    kb.pause_provider("claude-cli", until=datetime(2031, 1, 1, tzinfo=timezone.utc),
                      reason="session limit reached")


@scenario("healthcheck_paused", env=local_env, seed=_seed_pause, database=True)
def healthcheck_paused():
    """`kb-healthcheck` while a provider is paused: the warning block, then "ok"."""
    _healthcheck()


def _vault_env(context: H.Context) -> dict:
    return {key: value for key, value in ingest_env(context).items()
            if key != "KB_INGEST_RECEIVER"}


@scenario("sync", env=_vault_env, database=True)
def sync():
    """`kb-mcp-sync` of the notes folder: the policy line on stderr, the result line on
    stdout."""
    H.run_main("kb_core.cli", name="kb-mcp-sync")


def _seed_unembedded(context: H.Context, kb) -> None:
    from kb_core.domain import NodeRecord

    kb.upsert(NodeRecord(source="agent", external_id="gate", type="note", slug="gate",
                         content="The orchard gate is painted green.", parent_path=""))


@scenario("embed_backfill_width", env=local_env, seed=_seed_unembedded, database=True)
def embed_backfill_width():
    """`kb-embed-backfill` against an embedder that answers vectors of the wrong width:
    the embedder's refusal, once, on stderr, and the command's own report."""
    stub_inference(width=3)
    H.run_main("kb_core.embed_backfill", name="kb-embed-backfill")


def _seed_other_embedder(context: H.Context, kb) -> None:
    _seed_unembedded(context, kb)
    with kb._pool.connection() as conn:
        conn.execute("INSERT INTO embedding_identity (provider, model, dimensions, "
                     "query_instruction, adopted) VALUES "
                     "('openai-compatible', 'example-other-embed', 1024, '', false)")


@scenario("embed_backfill_identity", env=local_env, seed=_seed_other_embedder, database=True)
def embed_backfill_identity():
    """`kb-embed-backfill` on a database whose vectors another embedder made: the
    engine's refusal, once, on stderr, and the command's own report."""
    stub_inference()
    H.run_main("kb_core.embed_backfill", name="kb-embed-backfill")


if __name__ == "__main__":
    os.chdir(H.tmp())
    H.track_pools()
    try:
        SCENARIOS[sys.argv[1]].run()
    finally:
        H.close_pools()
