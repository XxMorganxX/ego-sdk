"""The connector contract: what a source must provide for the engine to ingest it.

A connector is a class that translates one external source into `Record`s (`NodeRecord`,
the engine's universal record). There are two kinds, and which one a class is follows
from what it defines:

  * A **pull** connector (`Adapter`) has `source` and `fetch()`. The engine calls
    `fetch()` on a schedule and it yields a record for everything in the source right
    now. Because it sees the whole source, what it no longer yields can be pruned.
  * A **push** connector (`PushDecoder`) has `source` and `decode(payload)`. The receiver
    stages each pushed payload and the engine decodes it when it drains the inbox. It
    sees deltas, so nothing is pruned on its account.

**Naming.** `source` is the name stored on every node a source produces, and a node's id
is derived from it. The engine sets `source` on the connector *instance* from the name
the source is configured under, for adapters and decoders alike, so one class can serve
two sources. A connector must therefore build its records with `self.source`, never with
a literal: pruning, deletes and the sync watermark address the configured name, and
records carrying any other name would be stored under one name and maintained under
another. The class attribute is only the default for an instance built by hand.

**Options.** A connector that can be configured declares a nested `Options` model: a
frozen Pydantic model with unknown keys forbidden, so a misspelt option is named instead
of ignored. The engine validates a source's options against it and builds the connector
as `cls(options)`; a class whose constructor already has another shape defines
`from_options(options)` and is built through that instead. A class with no `Options`
takes none and is built as `cls()`. A credential is typed as `kb_core.config.Secret`, a
reference to where the value lives, so it is never written into the config and never
printed.

**Optional hooks, read on the pull path only.** An adapter may also have:

  * `ingestor`: an `Ingestor` that overrides how its records are persisted (the default
    is a plain upsert, `DEFAULT_INGESTOR`).
  * `prepare(kb)`: called once before `fetch()` on a run that writes, for work that must
    reach the source's own store first.
  * `errors`: a list of what could not be read. A read error reported in `errors`
    suppresses that run's prune: a source that was not fully observed cannot say what
    has been deleted from it.

A decoder that declares any of the three has them ignored.

**What may touch the KnowledgeBase.** `fetch()` and `decode()` translate and never touch
the database. Outside `prepare` and an `Ingestor`, a connector never touches the
`KnowledgeBase`: those two hooks are handed it by the engine, and nothing else in a
connector may reach for it, open a connection or compute a node id.

**This package imports no database driver, and must stay that way.** `Pipeline` and
`IngestContext` are re-exported from `kb_core.ingest.pipeline`, which names the
`KnowledgeBase` for type checkers only. A process that runs with no driver installed (the
tenant-side agent) imports connectors through this package, so one import here that
reaches the pool would break it.

`RecordDecoder` is the one connector the core ships: the wire form of `Record` itself,
for a push source whose sender can already say what a record is.
"""

from kb_core.connectors.base import (
    DEFAULT_INGESTOR,
    Adapter,
    DefaultIngestor,
    Ingestor,
    PushDecoder,
    SyncResult,
    write_counter,
)
from kb_core.connectors.identity import (
    FrontmatterIdentity,
    IdentityStrategy,
    Observation,
    PathIdentity,
)
from kb_core.connectors.record import RecordDecoder
from kb_core.domain import NodeRecord
from kb_core.ingest.pipeline import IngestContext, Pipeline

# The contract's name for the engine's universal record. One class under two names: a
# connector author reads `Record`, the engine's own code says `NodeRecord`.
Record = NodeRecord

__all__ = [
    "Adapter",
    "PushDecoder",
    "Ingestor",
    "DefaultIngestor",
    "DEFAULT_INGESTOR",
    "SyncResult",
    "write_counter",
    "Pipeline",
    "IngestContext",
    "NodeRecord",
    "Record",
    "Observation",
    "IdentityStrategy",
    "PathIdentity",
    "FrontmatterIdentity",
    "RecordDecoder",
]
