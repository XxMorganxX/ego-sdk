"""The files an invented host application supplies: its connector and its `kb.toml`.

The host is a support desk for a payments product, Orchard Pay. It has one pull source,
`tickets`, whose connector lives in a module of the host's own (`host_connectors`), the
way a real host's would: outside every ego-OS package, named in the config by import
path, and importable only because the host put its directory on the path.

A test that loads the connector in its own process calls
`monkeypatch.syspath_prepend(str(directory))`; a test that starts a process passes
`PYTHONPATH=str(directory)` in that process's environment.

`write_host` writes the whole directory such a host runs `kb serve` in and returns the
environment its process is started with. That host can add a push source, `orders`; it
keeps the engine in a schema of its own and, unless the test says otherwise, has the LLM
passes and embedding on (both written out: a `kb.toml` that leaves either switch out has
it off), brings an enrichment file with no passes and embeds what it stores.

Both configs can say `[database] migrate`, and `migrate_as_an_older_engine` leaves a
database the way an earlier version of the engine would have: lacking the newest
migrations.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from tests.processes import clean_env

# The receiver's key in every test: long and varied enough for the receiver to accept,
# and plainly not a credential.
SECRET = "abcd" * 16

# The host's connector module, as the host would write it against the public contract.
_CONNECTOR = '''\
"""The support desk's tickets, as a pull source."""
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

from kb_core.connectors import Record

_TICKETS = (
    ("refund-window", "Refund window",
     "Orchard Pay refunds are accepted for thirty days after a sale."),
    ("card-reader", "Card reader",
     "The card reader pairs with the till over the counter network."),
)


class Tickets:
    """Two tickets of one project. Each record carries `self.source`, the name the source
    is configured under, never a literal."""

    class Options(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")
        project: str

    source = "tickets"

    def __init__(self, options: "Tickets.Options") -> None:
        self.options = options

    def fetch(self) -> Iterator[Record]:
        for key, title, content in _TICKETS:
            external_id = f"{self.options.project}-{key}"
            yield Record(source=self.source, external_id=external_id, type="note",
                         parent_path="", slug=external_id.replace("-", "_"),
                         title=title, content=content)
'''

_CONFIG = '''\
[database]
url = { env = "HOST_DATABASE_URL" }
schema = "public"

[[source]]
name = "tickets"
connector = "host_connectors:Tickets"
every = "tick"
enrich = false
[source.options]
project = "orchard"

# Written out: a `kb.toml` that leaves the switch out has the LLM passes off, and this
# host is the one whose `kb serve` would start every service.
[enrichment]
llm_passes = true
'''


def write_connector(directory: Path) -> Path:
    """Write the host's connector module, `host_connectors.py`, into `directory` and
    return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "host_connectors.py"
    path.write_text(_CONNECTOR, encoding="utf-8")
    return path


def _with_migrate(config: str, migrate: str | None) -> str:
    """`config` with `migrate = "<migrate>"` as the last key of its `[database]` table,
    which is the first table of both configs written here. None writes no key."""
    if migrate is None:
        return config
    table, blank, rest = config.partition("\n\n")
    return f'{table}\nmigrate = "{migrate}"{blank}{rest}'


def write_config(directory: Path, *, migrate: str | None = None) -> Path:
    """Write the host's `kb.toml` into `directory`, with the connector it names beside
    it, and return the config's path.

    The database URL is read from `HOST_DATABASE_URL`, a variable of the host's own and
    not the engine's `KB_DATABASE_URL`: what a command does with a config that names
    another variable is part of what these tests are about. `migrate` is written as
    `[database] migrate` when given. The config turns the LLM passes on, as `write_host`
    does; its one source is not enrichable, so nothing it syncs is sent to a model."""
    write_connector(directory)
    path = directory / "kb.toml"
    path.write_text(_with_migrate(_CONFIG, migrate), encoding="utf-8")
    return path


def migrate_as_an_older_engine(database: str, directory: Path, *, schema: str = "public",
                               lacking: int = 2) -> list[str]:
    """Migrate `database` the way an earlier version of the engine would have: with every
    migration file but the newest `lacking`. Returns the versions it lacks, in the order
    they would be applied.

    Really migrated with only the older files, copied into `directory`, and never by
    deleting rows from `schema_migrations`: applying the newest migrations again to a
    database that already ran them would run a data migration twice. The engine's own
    files are put back before this returns, so a process started afterwards, and the rest
    of this one, see every migration."""
    import kb_core.db as db

    files = sorted(db.MIGRATIONS_DIR.glob("*.sql"))
    directory.mkdir(parents=True, exist_ok=True)
    for path in files[:-lacking]:
        shutil.copy(path, directory / path.name)
    shipped = db.MIGRATIONS_DIR
    db.MIGRATIONS_DIR = directory
    try:
        with db.connect(database, schema=schema) as conn:
            db.migrate(conn, schema=schema)
    finally:
        db.MIGRATIONS_DIR = shipped
    return [path.stem for path in files[-lacking:]]


def applied_versions(database: str, schema: str = "public") -> set[str]:
    """The versions `database` records for the engine in `schema`; empty when the engine
    was never installed there."""
    import kb_core.db as db

    with db.connect(database, schema=schema) as conn:
        return db.applied_versions(conn, schema)


def every_version() -> list[str]:
    """Every migration this engine ships, in the order it is applied."""
    import kb_core.db as db

    return [path.stem for path in sorted(db.MIGRATIONS_DIR.glob("*.sql"))]


# What `write_host` writes for each source it knows. Both run on every heartbeat and both
# are enrichable, so a stored record is queued for embedding.
_HOST_SOURCES = {
    "tickets": '''\
[[source]]
name = "tickets"
connector = "host_connectors:Tickets"
every = "tick"
enrich = true
[source.options]
project = "orchard"
''',
    "orders": '''\
[[source]]
name = "orders"
connector = "kb_core.connectors:RecordDecoder"
every = "tick"
enrich = true
''',
}

# An enrichment file that declares no pass: what the host stores is embedded and nothing
# else is run on it, so the host needs no model that completes text.
_NO_PASSES = "# No enrichment passes: this host only embeds what it stores.\n"


def write_host(directory: Path, database: str, *, mcp_port: int,
               receiver_port: int | None = None, sources: tuple[str, ...] = (),
               enrich: bool = True, own_enrichment: bool = True,
               extra: str = "", migrate: str | None = None,
               **extra_env: str) -> dict[str, str]:
    """Write everything a host that runs `kb serve` supplies into `directory`, and return
    the environment to start its process with. The process is started with
    `cwd=directory`.

    The directory gets a `kb.toml`, the connector module it names and an `enrichment.toml`
    with no passes. The config puts the engine in a schema of its own, `kb`, reads the
    database URL from `HOST_DATABASE_URL`, ticks once a second and names both ports, so a
    command under test never tries a default port that a running install may hold.

    - `sources` picks from `tickets` (the pull source of `write_connector`) and `orders`
      (a push source decoded by the engine's own record decoder).
    - `enrich=False` writes every source with `enrich = false`: its records are stored
      and never queued for a model.
    - `own_enrichment=False` leaves the `[files]` table and the enrichment file out, so
      the host runs on the enrichment passes shipped with the engine.
    - `receiver_port` switches the push receiver on, on that port, and puts its key
      (`SECRET`) in the environment unless the caller passed `KB_INGEST_SECRET` itself.
    - The config says `[enrichment] llm_passes = true`, because this host's processes
      are the ones an install with the passes on starts, and a `kb.toml` that leaves the
      key out has them off. A caller whose `extra` has an `[enrichment]` table of its own
      decides the switch itself, and nothing is written here.
    - The config says `[embedding] enabled = true` for the same reason: this host embeds
      what it stores, with the embedder its routing names (the local inference server at
      `KB_INFERENCE_URL` unless the test wrote another routing), and a `kb.toml` that
      leaves the key out has no embedder. A caller whose `extra` has an `[embedding]`
      table of its own decides the switch itself.
    - `extra` is appended to the config as written.
    - `migrate` is written as `[database] migrate`; left out, the config has no such key.
    - `extra_env` is laid over the returned environment.

    The environment is `clean_env`'s, built from nothing, with its home directory inside
    `directory`. The meaning gate is left as the engine ships it, on: its prompt is not
    beside this host's enrichment file, and the daemon reads the one shipped with the
    engine."""
    unknown = [name for name in sources if name not in _HOST_SOURCES]
    if unknown:
        raise ValueError(f"write_host knows the sources {sorted(_HOST_SOURCES)}, not {unknown}")
    directory.mkdir(parents=True, exist_ok=True)
    receiver = ("" if receiver_port is None else
                f'receiver = {{ enabled = true, host = "127.0.0.1", port = {receiver_port} }}\n')
    setting = f"enrich = {str(enrich).lower()}"
    config = (
        '[database]\n'
        'url = { env = "HOST_DATABASE_URL" }\n'
        'schema = "kb"\n'
        'mode = "managed"\n\n'
        + "".join(_HOST_SOURCES[name].replace("enrich = true", setting) + "\n"
                  for name in sources)
        + '[ingest]\n'
        'tick = "1s"\n'
        + receiver
        + '\n[mcp]\n'
        'host = "127.0.0.1"\n'
        f'port = {mcp_port}\n\n'
        + ("" if "[enrichment]" in extra else "[enrichment]\nllm_passes = true\n\n")
        + ("" if "[embedding]" in extra else "[embedding]\nenabled = true\n\n")
        + ('[files]\nenrichment = "enrichment.toml"\n' if own_enrichment else "")
        + extra)
    (directory / "kb.toml").write_text(_with_migrate(config, migrate), encoding="utf-8")
    if own_enrichment:
        (directory / "enrichment.toml").write_text(_NO_PASSES, encoding="utf-8")
    write_connector(directory)

    env = clean_env(directory / "home", HOST_DATABASE_URL=database,
                    PYTHONPATH=str(directory), **extra_env)
    if receiver_port is not None:
        env.setdefault("KB_INGEST_SECRET", SECRET)
    return env
