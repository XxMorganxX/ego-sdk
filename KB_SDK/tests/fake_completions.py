"""A loopback stand-in for one OpenAI-compatible endpoint that completes and embeds.

`FakeEndpoint` is `tests.fake_embeddings.FakeEmbeddings` with one more route, so a single
server on a single 127.0.0.1 port answers everything an install can ask of a model:

  POST /v1/chat/completions  {"model", "messages": [system, user]} -> one choice whose
                             content is the canned reply for the schema the system
                             prompt ends with (`tests.canned_replies`)
  POST /v1/embeddings        as the parent answers it
  GET  /v1/models            as the parent answers it (the start-up probe)

It never contacts anything. Every request is recorded by the parent, with its headers, so
a test can say which routes were asked and which key each request carried: `paths()`,
`authorizations()` and `completions()` read that record.

A completion whose schema the table does not hold is answered 400 and kept in
`unanswered`, so a test finds out that the engine asked for a shape nobody prepared a
reply for, and does not pass on a reply the engine could not have used.
"""
import json
from contextlib import contextmanager

from tests.canned_replies import reply_for
from tests.fake_embeddings import FakeEmbeddings

COMPLETIONS = "/v1/chat/completions"


class FakeEndpoint(FakeEmbeddings):
    """The running fake. Besides the parent's settings:

      chat_model     the model a completion reply names
      finish_reason  the `finish_reason` of the one choice ("stop"; "length" is a reply
                     cut short)
      chat_usage     the `usage` object of a completion reply, sent as it is given; None
                     (the default) sends no `usage` key. The parent's `usage` is the one
                     an embeddings reply carries.
    """

    def __init__(self, **settings) -> None:
        self.chat_model = "example-chat"
        self.finish_reason = "stop"
        self.chat_usage: "dict | None" = None
        self.unanswered: "list[dict]" = []
        super().__init__(**settings)

    def _reply(self, path: str, headers, body) -> "tuple[int, bytes]":
        if path != COMPLETIONS or self.raw_body is not None or self.status != 200:
            return super()._reply(path, headers, body)
        messages = body.get("messages") if isinstance(body, dict) else None
        try:
            system = next(m["content"] for m in messages if m["role"] == "system")
        except (TypeError, KeyError, StopIteration):
            return 400, json.dumps({"error": {"message": "no system message"}}).encode()
        content = reply_for(system)
        if content is None:
            self.unanswered.append(body)
            return 400, json.dumps(
                {"error": {"message": "no canned reply for this schema"}}).encode()
        reply = {
            "id": "chatcmpl-fake", "object": "chat.completion", "model": self.chat_model,
            "choices": [{"index": 0, "finish_reason": self.finish_reason,
                         "message": {"role": "assistant", "content": content}}],
        }
        if self.chat_usage is not None:
            reply["usage"] = self.chat_usage
        return 200, json.dumps(reply).encode()

    def paths(self) -> "set[str]":
        """Every path that was asked, by POST or GET."""
        return {request["path"] for request in self.requests}

    def authorizations(self) -> "set[str | None]":
        """The Authorization header of every request; None stands for a request that
        carried none."""
        return {request["headers"].get("Authorization") for request in self.requests}

    def completions(self) -> "list[dict]":
        """The body of every completion request, in the order they arrived."""
        return [request["body"] for request in self.requests
                if request["path"] == COMPLETIONS and "method" not in request]


@contextmanager
def fake_endpoint(**settings):
    """A started `FakeEndpoint`, closed on exit."""
    server = FakeEndpoint(**settings).start()
    try:
        yield server
    finally:
        server.close()
