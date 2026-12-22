# The third copy of KB_Core/tests/fake_embeddings.py (KB_MCP/tests holds the second). It alone
# adds the two GET routes named below; a change to the shared part is made in all three.
"""A loopback stand-in for the two embedding endpoints the engine can talk to.

One server on one 127.0.0.1 port answers both wire shapes, so a test can point the remote
client or the local client at it and read back exactly what was sent:

  POST /v1/embeddings  the OpenAI-compatible shape:
                       {"object": "list", "model", "data": [{"object", "index", "embedding"}]}
  POST /embed          the local inference server's shape:
                       {"model", "dim", "count", "embeddings"}

It also answers the two questions a start-up probe asks, neither of which has a body:

  GET /health          the local inference server's health report, always healthy
  GET /v1/models       an OpenAI-compatible model list, always empty

It never contacts anything and never binds another interface. Vectors come from `vector_for`,
a bag of words, so two texts that share words are near each other and a test can assert on
retrieval order without a model.

The settings on `FakeEmbeddings` are plain attributes: pass them to `fake_embeddings(...)`
or set them on the running server between calls.
"""

import json
import math
import re
import threading
import time
import zlib
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def vector_for(text: str, dimensions: int = 1024) -> "list[float]":
    """The unit vector the fake answers for `text`: one count per `\\w+` word of the
    lower-cased text, at an index derived from the word. A text with no word at all is the
    first axis, so every text has a vector."""
    counts = [0.0] * dimensions
    for word in re.findall(r"\w+", text.lower()):
        counts[zlib.crc32(word.encode("utf-8")) % dimensions] += 1.0
    if not any(counts):
        counts[0] = 1.0
    norm = math.sqrt(sum(c * c for c in counts))
    return [c / norm for c in counts]


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A client that gave up (the slow-server tests) leaves a broken pipe behind; the
        # default handler would print its traceback into the test output.
        pass


class FakeEmbeddings:
    """The running fake. `requests` holds every POST it received, in order, each as
    {"path", "headers", "body"} (`body` parsed from JSON, or None when it was not JSON),
    and every GET as {"method": "GET", "path", "headers"}. A GET is answered the same
    whatever the settings below say: they describe the two embedding routes.

    Settings:
      model, dimensions  what a 200 reply names and how wide its vectors are
      status             anything but 200 answers that status with a JSON error body
      retry_after        sent as the Retry-After header of a non-200 reply
      location           sent as the Location header of a non-200 reply (a redirect)
      echo_auth          the error body repeats the request's Authorization header
      reverse            /v1/embeddings lists its items last input first (each keeps its index)
      drop_last          the reply carries one vector fewer than it was asked for
      raw_body           sent verbatim as the body, with whatever `status` is set
      delay              seconds to wait before answering
      usage              the `usage` object of a 200 reply from /v1/embeddings, sent as it
                         is given; None (the default) sends no `usage` key at all
    """

    def __init__(self, **settings) -> None:
        self.model = "example-embed"
        self.dimensions = 1024
        self.status = 200
        self.retry_after: "str | None" = None
        self.location: "str | None" = None
        self.echo_auth = False
        self.reverse = False
        self.drop_last = False
        self.raw_body: "bytes | None" = None
        self.delay = 0.0
        self.usage: "dict | None" = None
        for name, value in settings.items():
            if not hasattr(self, name):
                raise TypeError(f"FakeEmbeddings has no setting {name!r}")
            setattr(self, name, value)
        self.requests: "list[dict]" = []
        self._server = _QuietServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self.openai_url = self.url + "/v1"

    def start(self) -> "FakeEmbeddings":
        # A short poll, because close() waits one poll for the loop to notice: at the
        # default half second, a suite that starts a fake per test spends most of its time
        # shutting them down.
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02},
                         daemon=True).start()
        return self

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = None
                fake.requests.append({"path": self.path, "headers": dict(self.headers.items()),
                                      "body": body})
                if fake.delay:
                    time.sleep(fake.delay)
                status, reply = fake._reply(self.path, self.headers, body)
                self.send_response(status)
                if status != 200 and fake.retry_after is not None:
                    self.send_header("Retry-After", fake.retry_after)
                if status != 200 and fake.location is not None:
                    self.send_header("Location", fake.location)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def do_GET(self):
                fake.requests.append({"method": "GET", "path": self.path,
                                      "headers": dict(self.headers.items())})
                status, reply = fake._answer(self.path)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        return Handler

    def _answer(self, path: str) -> "tuple[int, bytes]":
        """The reply to a GET: the two routes a probe asks, and 404 for any other."""
        if path == "/health":
            return 200, json.dumps({"status": "ok", "ollama": "up", "model_available": True,
                                    "model": self.model}).encode()
        if path == "/v1/models":
            return 200, json.dumps({"object": "list", "data": []}).encode()
        return 404, json.dumps({"error": {"message": f"no such route: {path}"}}).encode()

    def _reply(self, path: str, headers, body) -> "tuple[int, bytes]":
        if self.raw_body is not None:
            return self.status, self.raw_body
        if self.status != 200:
            message = "the fake endpoint was told to refuse this request"
            if self.echo_auth:
                message += f" (Authorization: {headers.get('Authorization')})"
            return self.status, json.dumps({"error": {"message": message}}).encode()
        if path not in ("/v1/embeddings", "/embed") or not isinstance(body, dict):
            return 404, json.dumps({"error": {"message": f"no such route: {path}"}}).encode()
        texts = body.get("input")
        texts = [texts] if isinstance(texts, str) else list(texts or [])
        vectors = [vector_for(text, self.dimensions) for text in texts]
        if self.drop_last:
            vectors = vectors[:-1]
        if path == "/embed":
            return 200, json.dumps({"model": self.model, "dim": self.dimensions,
                                    "count": len(vectors), "embeddings": vectors}).encode()
        data = [{"object": "embedding", "index": i, "embedding": vector}
                for i, vector in enumerate(vectors)]
        if self.reverse:
            data.reverse()
        reply = {"object": "list", "model": self.model, "data": data}
        if self.usage is not None:
            reply["usage"] = self.usage
        return 200, json.dumps(reply).encode()


@contextmanager
def fake_embeddings(**settings):
    """A started `FakeEmbeddings`, closed on exit. After the block its port is free again,
    so its `url` is also a handy "nothing is listening here" address."""
    server = FakeEmbeddings(**settings).start()
    try:
        yield server
    finally:
        server.close()


def remote_routing(tmp_path, openai_url: str, *, model: str = "example-embed",
                   extra: str = "") -> str:
    """Write an inference.toml that embeds through the remote provider at `openai_url` and
    return its path. Every completion task routes `local`; `[task.embed]` routes
    `openai-compatible`, whose block reads its key from KB_EMBED_API_KEY. `extra` is
    appended to that provider block (whole `key = value` lines)."""
    from kb_core.inference_routing import EMBED, TASKS
    tasks = "".join(
        f'[task.{name}]\nprovider = "{"openai-compatible" if spec.kind == EMBED else "local"}"\n'
        for name, spec in TASKS.items())
    block = ('[provider.openai-compatible]\n'
             f'url = "{openai_url}"\n'
             f'model = "{model}"\n'
             'api_key = { env = "KB_EMBED_API_KEY" }\n'
             'dimensions = 1024\n'
             f'{extra}')
    path = tmp_path / "inference.toml"
    path.write_text(tasks + block)
    return str(path)
