"""Embedding enrichment: turn each node's text into a vector with the install's embedder.

Implements the Enricher protocol so it slots into EnrichmentWorker / ReanalysisWorker with no
worker changes. It embeds the node's summary (its distilled signal) when present, else the raw
content, prefixed with the title. A content_hash of that exact text (stored as embedded_hash)
lets it skip nodes whose embed-text is unchanged — so it is cheap to run in both the enrich and
recrawl phases, and picks up summaries that drift on re-analysis.

The embedder is whichever one `inference.toml [task.embed]` routes to (the local
KB_Inference `/embed` as shipped, or a remote endpoint), built by
`kb_core.embedder.build_embedder` and so guarded: a vector of the wrong width, or one from
an embedder that is not the one this database records, is refused. Such a refusal is about
the install's settings, never about the node, so the node is left without a vector and
nothing is failed (see `EmbeddingEnricher`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from kb_core.config.legacy import embedding_enabled
from kb_core.domain import Node
from kb_core.identity import content_hash
from kb_core.ingest.inference import EmbedderConfigError, EmbeddingClient

if TYPE_CHECKING:
    from kb_core.knowledge_base import KnowledgeBase


def _embed_text(title: str | None, base: str) -> str:
    """The text handed to the model: title prefixed to the body when there is a title."""
    return f"{title}\n{base}" if title else base


# Chunking: the embedder clips input (~6000 chars), so a long note's tail never
# reaches the model, and even a fully-embedded long note averages many passages into
# one vector. Notes longer than CHUNK_MIN_TEXT also get overlapping-window chunk
# vectors (search scores a note by its best vector). CHUNK_MAX bounds runaway notes.
CHUNK_SIZE = 1500
CHUNK_STEP = 1200            # 300-char overlap so a passage never straddles a cut
CHUNK_MIN_TEXT = 2000
CHUNK_MAX = 20


def _chunk_spans(text: str) -> "list[tuple[int, int]]":
    if len(text) <= CHUNK_MIN_TEXT:
        return []
    spans = []
    for start in range(0, len(text), CHUNK_STEP):
        spans.append((start, min(start + CHUNK_SIZE, len(text))))
        if len(spans) >= CHUNK_MAX or spans[-1][1] >= len(text):
            break
    return spans


def _embed_input(node: Node) -> "tuple[str, str, list[tuple[int, int]]]":
    """The hash, the text and the chunk spans a node is embedded from: its summary when it
    has one, else its content, with the title in front."""
    summary = node.summary
    base = summary if (summary and summary.strip()) else node.content
    text = _embed_text(node.title, base)
    return content_hash(node.title, base), text, _chunk_spans(text)


def _is_current(node: Node, kb: "KnowledgeBase", h: str,
                spans: "list[tuple[int, int]]") -> bool:
    # The hash gates BOTH vectors; "long text but no chunks yet" re-runs a node
    # embedded before chunking existed (the backfill path is just: run me again).
    return h == node.embedded_hash and not (spans and kb.chunk_count(node.id) == 0)


class EmbeddingEnricher:
    """Stores a per-node embedding (+ chunk vectors for long notes), skipping nodes
    whose embed-text is unchanged.

    When the embedder refuses to serve this database (`EmbedderConfigError`: it is not the
    embedder the database records, or it answers with the wrong width) the node is skipped:
    `enrich` returns None, the node finishes enrichment without a vector, and nothing is
    marked failed. The same refusal would meet every node, and it says nothing about any of
    them. Once the setting is put right the missing vectors are filled by
    `kb-embed-backfill --enriched-only`, or by re-analysis when it next visits the node.
    (Without that flag the command embeds every node that has no vector, folders and
    entity nodes included, which is more than was skipped here.)

    A node that already had a vector and whose text changed while the embedder was refused
    keeps its previous vector, and its previous `embedded_hash`: nothing was stored, so
    search still compares queries with the old text. The bare backfill and
    `--enriched-only` do not touch it, because they fill missing vectors only.
    `kb-embed-backfill --stale` does, and so does re-analysis when it next visits the node
    with the embedder accepted: the hash gate sees the text moved and embeds it again.

    `strict=True` re-raises the refusal instead. It is for a caller that loops until no
    node is left without a vector: skipping would hand it the same nodes for ever.
    """
    name = "embedding"

    def __init__(self, client: EmbeddingClient, *, strict: bool = False) -> None:
        self._client = client
        self._strict = strict

    def is_current(self, node: Node, kb: "KnowledgeBase") -> bool:
        """Whether `enrich` would leave `node` as it is: its vectors were made from the
        text it has now. The very check `enrich` applies, for a caller that must know
        which nodes it is about to embed again (`kb-embed-backfill --stale`)."""
        node = kb.get(node.id) or node
        h, _text, spans = _embed_input(node)
        return _is_current(node, kb, h, spans)

    @property
    def provider(self) -> "str | None":
        """The provider this enricher embeds through, as its client names it, or None for
        a client that names none. An outage gate reads it to know which pause holds the
        embedding step."""
        return getattr(self._client, "provider", None)

    def enrich(self, node: Node, kb: "KnowledgeBase", *,
               only: "set[str] | None" = None) -> "dict | None":
        # `only` names LLM passes; embedding has none and always re-embeds when its
        # text hash moved, so the filter does not apply here.
        # Re-read: the summary may have been written by LLMEnricher earlier in this same batch,
        # so the in-memory node handed to us by claim_enrichment can be stale.
        node = kb.get(node.id) or node
        h, text, spans = _embed_input(node)
        if _is_current(node, kb, h, spans):
            return None                  # embed-text unchanged -> no model call
        try:
            # A refusal of the first call means nothing was stored. A refusal of the chunk
            # call (a second reply of another width, say) comes after the whole-note vector
            # and its hash were stored: the node keeps those, and because it then has long
            # text and no chunks, the gate above runs it again on the next pass.
            vector = self._client.embed([text])[0]
            kb.set_embedding(node.id, vector, embedded_hash=h)
            chunk_vecs = self._client.embed([text[s:e] for s, e in spans]) if spans else []
            kb.set_chunk_embeddings(
                node.id, [(s, e, v) for (s, e), v in zip(spans, chunk_vecs)])
        except EmbedderConfigError:
            # The embedder is wrong for this database, not this node: no vector, no
            # failure. Whoever refused has already said why, once, on stderr.
            if self._strict:
                raise
            return None
        # Provenance: the served embed model is stashed on the client by the call above.
        provider = self.provider
        if not provider:
            return None
        model = getattr(self._client, "embed_model", None) or "?"
        return {"providers": [f"{provider}:{model}"]}


def build_embedding_enricher(env: dict, kb: "KnowledgeBase | None" = None,
                             ) -> "EmbeddingEnricher | None":
    """Construct the embedding enricher unless disabled via KB_EMBED_ENABLED (default on).

    Set KB_EMBED_ENABLED to 0/false/no to skip embedding without removing other config.
    `kb` is the database the vectors are stored in: the embedder is checked against the one
    that database records, and may be recorded as it. Every shipped caller passes it;
    without one only the width of a vector is checked. Nothing is contacted here, so a
    process starts while its embedder is unreachable.
    """
    if not embedding_enabled(env):
        return None
    # Deferred: an install with embedding off never reads a routing file for this.
    from kb_core.embedder import build_embedder
    return EmbeddingEnricher(build_embedder(env, kb))
