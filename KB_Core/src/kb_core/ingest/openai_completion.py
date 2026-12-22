"""Client for a remote OpenAI-compatible chat endpoint (`POST <url>/chat/completions`).

The completion transport for the `openai-compatible` provider, beside the embedding one
in `kb_core.ingest.openai_embeddings`. It satisfies the same `InferenceClient.complete()`
contract as the other completion clients, so every enrichment pass can be served by any
endpoint that speaks this wire shape, with one API key or none. Transport only, stdlib
urllib: it sends through the embedding client's own `_post`, so the two share one set of
rules about the key, redirects and how a failure is told apart.

Note text and prompts leave this machine when this client is used. As for embeddings:

  * the API key goes to the configured endpoint and nowhere else: not into an error message
    (even when the server repeats it back), not into a repr, and not to another address by
    way of a redirect;
  * no error carries the request, its headers, either prompt or the reply.

The request is the smallest one every such server accepts: `{"model", "messages"}`, the
system prompt first and the user prompt second. Nothing asks for structured output or
caps the reply's length, because servers disagree about the name and the form of both.
A reply schema travels inside the system prompt instead, in the sentence the claude-cli
and anthropic clients use (`system_with_schema`), and the caller still checks the reply
against it (`kb_core.reply.parse_reply`).
"""

import urllib.request

from kb_core import llm_usage
from kb_core.ingest.claude_cli_client import system_with_schema
from kb_core.ingest.inference import InferenceError
from kb_core.ingest.openai_embeddings import (NOT_JSON, _decoded, _Key, _NoRedirect, _post,
                                              _printable)

# Seconds one completion may take when neither the caller nor KB_INFERENCE_TIMEOUT states
# a limit: the same figure the other completion clients wait.
REMOTE_COMPLETION_TIMEOUT = 300.0


class OpenAICompatibleCompletionClient:
    """One `complete()` is one stateless `POST <url>/chat/completions` with the body
    `{"model", "messages": [system, user]}` and an optional bearer key.

    Failures, as the enrichment workers need them told apart:
      * the host cannot be reached, or it answers 503 or 429: ProviderUnavailable, paused
        for the stated Retry-After (clamped; 60 s when none is given);
      * it answers 401 or 403: ProviderUnavailable, paused 15 minutes;
      * a timeout, any other status (a redirect among them, never followed), or a body
        that holds no text reply: InferenceError;
      * with a schema, a reply the endpoint says it cut at its length limit
        (`finish_reason == "length"`): `MalformedReply.cut()`, which is not retried.

    The provider's name is the embedding client's too, so a pause raised here also pauses
    embedding through the same endpoint, and the other way round: both are one endpoint
    and one key.
    """

    provider = "openai-compatible"
    # Where `llm_usage.report` records this client's replies; the router sets it on the
    # clients it builds. None: nothing is recorded.
    usage_sink = None

    def __init__(self, url: str, model: str, *, api_key: "str | None" = None,
                 timeout: "float | None" = None) -> None:
        self._endpoint = url.rstrip("/") + "/chat/completions"
        # The configured name, not whatever a reply echoes: it is what provenance records.
        self.model = model
        self._timeout = timeout if timeout is not None else REMOTE_COMPLETION_TIMEOUT
        key = (api_key or "").strip()
        self.__key = _Key(key) if key else None
        self._opener = urllib.request.build_opener(_NoRedirect)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(endpoint={self._where()!r}, "
                f"model={self.model!r}, api_key={self.__key!r})")

    def complete(self, system_prompt: str, user_prompt: str, *,
                 schema: "dict | None" = None) -> str:
        """One stateless LLM turn: system + user prompt -> reply text.

        With a `schema`, the JSON shape is appended to the system prompt, in the words the
        claude-cli and anthropic clients use, and a reply cut at the length limit is refused as
        `MalformedReply.cut()`: it is incomplete JSON, and asking again sends the same
        input and is cut the same way. Without one the text is returned as it came.

        The reply's `usage` object (`prompt_tokens`, `completion_tokens`) is reported to
        `kb_core.llm_usage.report` as soon as the answer is in hand, before a cut-off
        reply or one with no text is refused: it was billed. A reply with no usage that
        can be read is recorded as a call of unknown cost and returned all the same."""
        body = {"model": self.model,
                "messages": [{"role": "system",
                              "content": system_with_schema(system_prompt, schema)},
                             {"role": "user", "content": user_prompt}]}
        raw = _post(self._opener, self._endpoint, body, self.__key, self._timeout,
                    provider=self.provider, kind="completion", call="completion")
        data = _decoded(raw)
        llm_usage.report(self, kind=llm_usage.COMPLETION, usage=llm_usage.from_openai(
            data.get("usage") if isinstance(data, dict) else None))
        content, finish = self._reply(data)
        if schema is not None and finish == "length":
            from kb_core.reply import MalformedReply   # kb_core.reply imports the inference module
            raise MalformedReply.cut()
        if content is None:
            raise self._malformed('the first choice has no text "content"')
        return content.strip()

    def _reply(self, data: object) -> "tuple[str | None, object]":
        """(the first choice's text or None, its finish reason), from the body as
        `_decoded` read it. The messages describe the shape and never quote the body: it
        is the model's words about a note."""
        if data is NOT_JSON:
            raise self._malformed("the body is not JSON")
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise self._malformed('no "choices" list with a choice in it')
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            raise self._malformed('the first choice has no "message"')
        content = message.get("content")
        return (content if isinstance(content, str) else None), choice.get("finish_reason")

    def _malformed(self, why: str) -> InferenceError:
        return InferenceError(
            f"completion call to {self._where()} returned a malformed reply: {why}")

    def _where(self) -> str:
        """The endpoint as an error or a repr may show it."""
        return _printable(self._endpoint, self.__key)
