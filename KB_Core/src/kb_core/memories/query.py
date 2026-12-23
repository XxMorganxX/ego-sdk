"""The query-vector recipe a search uses, and the size cap on a note's body and summary.

Moved verbatim from the MCP server, which imports these names under its own
(`kb_mcp.server.make_query_embedders`, `QueryVectors`, `NO_VECTORS`, `EMBED_CLIP`,
`MAX_CONTENT_BYTES`, `_check_size`), plus `query_embedders`: the embedder of a read path,
built by the engine's one factory for a database, which the MCP server's
`embedders_from_env` wraps.

Every embedding made here goes through the client the factory builds, so it is counted
in the database it was built for (`kb_core.llm_usage`) and reported to telemetry
(`kb.llm.calls`) by that client, as every other embedding is. Nothing here logs or prints.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from kb_core.config.legacy import embedding_enabled
from kb_core.embedder import build_embedder
from kb_core.embedding import ConfidenceThresholds
from kb_core.inference_routing import load_routing, local_embedder_config
from kb_core.ingest.inference import InferenceError
from kb_core.knowledge_base import LOCAL_CONFIDENCE

# Largest note body or summary a write tool accepts, in UTF-8 bytes: the same ceiling as
# the agent gateway's MAX_TEXT and the vault decoder's MAX_TEXT_BYTES, so no path admits
# a note the others refuse. Every write runs the enrichment passes over the full body.
MAX_CONTENT_BYTES = 1024 * 1024


def check_size(field: str, value: str | None) -> None:
    if value is not None and len(value.encode("utf-8")) > MAX_CONTENT_BYTES:
        raise ValueError(f"{field} is larger than {MAX_CONTENT_BYTES} bytes; "
                         f"split it into several memories")


# Embed-text cap: the same clip EmbeddingEnricher and KB_Inference apply.
EMBED_CLIP = 6000


@dataclass(frozen=True)
class QueryVectors:
    """A search call's query vectors.

    `retrieval` feeds every query-vs-document consumer (kNN legs, similarity_for,
    bridge_frontier); `label` feeds the label/symmetric matchers (concept label routing,
    find_entities). `version` names the instruction `retrieval` was embedded with -- None
    for a bare vector or no vector. On any embed failure BOTH are None: a tool never
    mixes an instructed scale with a bare one.

    `thresholds` are the similarity scores that count as a strong and a weak match for the
    model that made `retrieval`. They travel with the vector because they were measured on
    that model: None means none were measured for it, and the confidence level is then
    'uncalibrated', never a judgement made with another model's numbers. The default is
    the local embedder's pair, which is what every caller that injects its own vectors
    has always been judged with."""
    retrieval: "list[float] | None" = None
    label: "list[float] | None" = None
    version: "str | None" = None
    thresholds: "ConfidenceThresholds | None" = LOCAL_CONFIDENCE


NO_VECTORS = QueryVectors()


def make_query_embedders(client):
    """(embedder, query_embedder) over one embedder.

    embedder(text) -> the BARE vector (find_entity). query_embedder(text, want_label) ->
    QueryVectors with the INSTRUCTED retrieval vector and, when want_label, the bare label
    vector from the SAME embed batch. A blank query embeds nothing (the instruction of a
    blank is None). An error, or a reply that is not one non-empty vector per input, yields
    NO_VECTORS so the tool degrades to keyword-only. That includes an embedder that is not
    the one the database's vectors were made with: its refusal is an InferenceError.

    The instruction, the trace marker that names it and the confidence thresholds are the
    embedder's own (`client.config`). A client that carries no config is taken to be the
    local embedder. With no instruction the retrieval text is the bare query, so one input
    is embedded and its vector serves both roles."""
    config = getattr(client, "config", None) or local_embedder_config()

    def embedder(text: str) -> "list[float] | None":
        try:
            return client.embed([text[:EMBED_CLIP]])[0]
        except (InferenceError, IndexError):
            return None

    def query_embedder(text: str, want_label: bool = False) -> QueryVectors:
        instructed = config.instruct(text)
        if instructed is None:
            return NO_VECTORS
        # The label vector is the bare query's. When the instructed text IS the bare
        # query there is nothing second to embed.
        separate_label = want_label and instructed != text
        texts = [instructed[:EMBED_CLIP]] + ([text[:EMBED_CLIP]] if separate_label else [])
        try:
            vecs = client.embed(texts)
        except (InferenceError, IndexError):
            return NO_VECTORS
        if (not isinstance(vecs, list) or len(vecs) != len(texts)
                or not all(isinstance(v, list) and v for v in vecs)):
            return NO_VECTORS
        return QueryVectors(retrieval=vecs[0],
                            label=vecs[-1] if want_label else None,
                            version=config.query_instruction_version,
                            thresholds=config.thresholds)

    return embedder, query_embedder


def query_embedders(env: "Mapping[str, str]", kb, *, timeout: float):
    """(embedder, query_embedder) for a read path, over the embedder the inference routing
    in `env` names, built by the engine's one factory for the database behind `kb`.

    Both are None when embedding is off in `env` (`KB_EMBED_ENABLED`, which is how
    `[embedding] enabled = false` arrives in the engine's view of the environment): no
    embedder is built and a remote one's key variable is never read, but the routing file
    is still read once, so one no engine process would start with is refused here too.
    Both are None as well when the routed embedder is the local one and no
    `KB_INFERENCE_URL` is set: this process then has no embedder and searches by words.

    `kb` is a KnowledgeBase, or a tenant proxy so that each call is compared with the
    database of the tenant it serves. The embedder never writes that database's embedder
    record (`writes=False`); each embedding it makes is counted there. `timeout` is the
    limit on one request, in seconds.

    Raises RoutingError for a routing file no engine process would start with."""
    if not embedding_enabled(env):
        load_routing(env)
        return None, None
    # build_embedder reads the routing itself (once, so a retired variable is reported
    # once); a second read here would repeat that report.
    embedder = build_embedder(env, kb, timeout=timeout, writes=False,
                              require_local_url=True)
    if embedder is None:
        return None, None
    return make_query_embedders(embedder)
