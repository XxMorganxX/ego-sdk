"""`Embedder` and `build_embedder`: the embedder a shipped process embeds with.

The rule this file exists for: **every embedder a shipped process uses is built here**, by
`build_embedder`, so the two guards below cannot be bypassed by a new caller.

The routing layer (`kb_core.inference_routing`) answers "which provider, which model" and
builds the bare transport. That transport will happily return a vector of any width from
any model. An `Embedder` wraps it and adds what protects a database:

- **The width guard.** Every vector column is 1024 wide. A reply of any other width is
  refused in Python, before anything is stored, with an error that says which setting to
  look at. The refusal latches for the life of the object: a model that answers with the
  wrong width does so for every text, so later calls raise without calling the provider.
- **The identity guard.** Vectors from two embedders cannot be compared, so a database
  records the embedder that made its vectors (`KnowledgeBase.check_embedding_identity`)
  and every embed is checked against that record. When this embedder's identity is known
  before the call, the check runs first, so a known mismatch sends no text anywhere. A
  remote embedder's identity is its configuration and is always known. The local model's
  name is known only from a reply, so its first call is made and then checked; from then
  on it is checked before the call like any other. Only a write path records an identity,
  and only after a reply of the right width; a read path compares and never writes.

It also carries what travels with the model: the query instruction, the trace marker that
names it, and the confidence thresholds measured on that model's similarity scores.

Both guards raise an `EmbedderConfigError` (an `InferenceError`): the embedder is set up
wrongly for this database, which is never a reason to mark a document failed.

`InferenceRouter` is imported here by name and looked up through this module at call
time: it is the point a test replaces.
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Mapping

from kb_core.embedding import ConfidenceThresholds, EmbeddingIdentity
from kb_core.inference_routing import EMBED_DIMENSIONS, EmbedderConfig, InferenceRouter
from kb_core.ingest.inference import EmbeddingDimensionError, InferenceError

_log = logging.getLogger(__name__)

__all__ = ["EMBED_DIMENSIONS", "Embedder", "build_embedder"]


class Embedder:
    """A routed embedding client bound to its config and, usually, to a database.

    It satisfies the `EmbeddingClient` protocol, so it goes wherever a raw client went.
    `kb` is the `KnowledgeBase` whose stored vectors this embedder's must be comparable
    with, or a `TenantKBProxy`, in which case each call is checked against the database
    the calling thread is serving. With no `kb` only the width is guarded. `writes` says
    whether the vectors are stored (an ingest or backfill path) or only compared with
    stored ones (a search): a writer may record this embedder as the database's own, a
    reader never does.

    Deliberately neither sized nor falsy: callers choose a client with `embedder or
    fallback`, and an embedder is always the one to use. Safe to share between threads.
    """

    def __init__(self, client, config: EmbedderConfig, kb=None, *, writes: bool = True) -> None:
        self.client = client
        self.config = config
        self._kb = kb
        self._writes = writes
        # The width refusal, once a reply has earned it. Guarded by the lock so that two
        # threads meeting the first bad reply log it once between them.
        self._refused: str | None = None
        self._lock = threading.Lock()

    @property
    def provider(self) -> str:
        """The routed provider. The config's, never the client's: it is what the outage
        gates and the stored identity are keyed by, and a client need not carry one."""
        return self.config.provider

    @property
    def embed_model(self) -> str | None:
        """The model the client last embedded with, as the client reports it: None for the
        local client until its first reply, and for a client that reports nothing."""
        return getattr(self.client, "embed_model", None)

    @property
    def thresholds(self) -> ConfidenceThresholds | None:
        """The similarity scores that count as a strong and a weak match for this model,
        or None when none were measured for it."""
        return self.config.thresholds

    @property
    def query_instruction_version(self) -> str | None:
        """The marker a search trace carries for a query embedded through `instruct`; None
        when the query is embedded bare."""
        return self.config.query_instruction_version

    def instruct(self, q: str) -> str | None:
        """The text to embed for the search query `q` (None for a blank query)."""
        return self.config.instruct(q)

    def identity(self) -> EmbeddingIdentity | None:
        """What a database records about this embedder, or None while that is not yet
        known. The configured model when the config names one (an endpoint may echo an
        alias that changes); otherwise the name the client learned from a reply, which the
        local client has only after its first call."""
        model = self.config.model or self.embed_model
        if not model:
            return None
        return EmbeddingIdentity(self.config.provider, model, EMBED_DIMENSIONS,
                                 self.config.query_instruction)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order, each exactly 1024 wide and made by the embedder
        the database records. `texts` goes to the routed client unchanged.

        Raises `EmbeddingIdentityMismatch` when this is not the database's embedder
        (before the call when that can be known, so no text is sent),
        `EmbeddingDimensionError` for a reply of another width (now and on every later
        call), `InferenceError` for a reply that is not one vector per text, and whatever
        the client raises."""
        with self._lock:
            refused = self._refused
        if refused is not None:
            raise EmbeddingDimensionError(refused)

        kb = self._kb
        # `is not None`, never truthiness: a tenant proxy forwards every attribute read
        # to the current tenant's KnowledgeBase and is always "set".
        checked = self.identity() if kb is not None else None
        if checked is not None:
            # Compare only. Nothing is recorded for a vector that does not exist yet.
            kb.check_embedding_identity(checked, record=False)

        vectors = self.client.embed(texts)

        if not isinstance(vectors, (list, tuple)):
            raise InferenceError(
                f"the embedder returned no list of vectors for {len(texts)} input(s)")
        if len(vectors) != len(texts):
            raise InferenceError(
                f"the embedder returned {len(vectors)} vector(s) for {len(texts)} input(s)")
        for vector in vectors:
            if not isinstance(vector, (list, tuple)):
                # A garbled reply, not a setting: the next call may be fine, so no latch.
                raise InferenceError("the embedder returned an item that is not a vector")
            if len(vector) != EMBED_DIMENSIONS:
                raise self._refuse_width(len(vector))

        # No vectors came back, so there is nothing whose maker could be recorded.
        if kb is not None and vectors:
            identity = self.identity()
            # A reader that was already compared with this same identity before the call
            # is not looked up twice. A writer always is: this is the call that records.
            if identity is not None and (self._writes or identity != checked):
                kb.check_embedding_identity(identity, record=self._writes)
        return vectors

    def _refuse_width(self, width: int) -> EmbeddingDimensionError:
        """Latch the refusal of a `width`-wide reply, log it once, and return the error
        to raise."""
        name = f"{self.config.provider}:{self.config.model or self.embed_model or '?'}"
        if self.config.provider == "local":
            remedy = ("The local model must return its native width: leave "
                      "OLLAMA_EMBED_DIMENSIONS unset on the inference server.")
        else:
            remedy = (f"Route `embed` to a model that returns {EMBED_DIMENSIONS} values "
                      f"(`send_dimensions` asks the endpoint for that width).")
        message = (f"the embedder {name} returned a vector of {width} values, and every "
                   f"vector column is {EMBED_DIMENSIONS} wide, so nothing was stored. "
                   f"{remedy}")
        with self._lock:
            first = self._refused is None
            if first:
                self._refused = message
            message = self._refused
        if first:
            # A command writes this record to stderr: several daemons' stdout is read as
            # their report.
            _log.error(f"[kb] embedding: {message}")
        return EmbeddingDimensionError(message)


def build_embedder(env: Mapping[str, str] | None, kb, timeout: float | None = None, *,
                   writes: bool = True, require_local_url: bool = False,
                   router: InferenceRouter | None = None) -> Embedder | None:
    """The embedder `[task.embed]` routes to, guarded for the database behind `kb`.

    `env` is the environment mapping the routing is read from (None: the process's own).
    `kb` is a `KnowledgeBase`, a `TenantKBProxy`, or None for an embedder with no database
    to answer to. `timeout` is the caller's limit for one request; without one each client
    keeps its own. `writes` is False for a read path (see `Embedder`). `router` is for a
    caller that already built an `InferenceRouter` over the same `env`, so the routing
    file is not parsed, and its warnings not printed, a second time. A router built
    here records the tokens of each embedding in the database behind `kb`
    (`kb_core.llm_usage`), which for a tenant proxy is the database the calling thread
    serves; with no `kb` there is no database and nothing is recorded.

    `require_local_url` returns None, meaning "this process has no embedder", when the
    routed embedder is the local one and `KB_INFERENCE_URL` is unset or empty. It is for a
    process that treats an unset URL as "embedding is not configured" instead of trying
    the default address. It never applies to a remote embedder, whose address is in the
    routing file.

    Nothing is contacted: the local server may be down and the process still starts.
    `KB_EMBED_ENABLED` is not read here; whoever owns that switch decides whether to call
    this at all. Raises `RoutingError` for a routing file no process would start with, or
    for a remote embedder whose key variable is unset."""
    env = os.environ if env is None else env
    if router is None:
        router = InferenceRouter(env, usage=kb)
    config = router.embedder_config
    if require_local_url and config.provider == "local" and not env.get("KB_INFERENCE_URL"):
        return None
    return Embedder(router.embedder(timeout=timeout), config, kb, writes=writes)
