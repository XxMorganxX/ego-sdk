"""`SourceConfig`: one source as the scheduler runs it.

A source is declared in config (a `[[source]]` table in `kb.toml`, or for an install
without one the `sources.toml` toggles and the environment, which `kb_core.config.legacy`
translates into the same declarations). `kb_core.ingest.sources` turns each declaration
into a `SourceConfig`: the connector instance, the period, whether the source prunes and
whether its nodes are enriched, and the transform pipeline composed from those settings
(`is_enrichable` gates the enrichment-flagging stage).

Nothing here reads a file or the environment.
"""

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal

from kb_core.connectors import Adapter, PushDecoder
from kb_core.ingest.pipeline import Pipeline
from kb_core.ingest.transforms import default_pipeline


@dataclass
class SourceConfig:
    source: str
    mode: Literal["pull", "push"]
    period: timedelta
    prune: bool = True
    is_enrichable: bool = True          # run new/changed nodes through enrichment
    # The per-source transform pipeline — a source's separable ingestion transformation.
    pipeline: Pipeline = field(default_factory=default_pipeline)
    adapter: Adapter | None = None      # pull sources supply an Adapter (fetch())
    decoder: PushDecoder | None = None  # push sources supply a PushDecoder (decode())
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.mode == "push":
            self.prune = False              # push sees deltas; pruning would mass-delete
