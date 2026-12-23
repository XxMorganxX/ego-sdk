# Recipe: the HTTP read and search API (optional)

A service that is not written in Python, or that runs in another process, can read and
search the engine's memories over HTTP. The listener answers three read verbs (search,
get, list), a health check and its own schema file. It has no write route: memories are
written from Python (`Memories`), by a source, or by an agent over MCP.

It is **off by default**. An install with no `kb.toml`, and every `kb.toml` that does not
say `[http] enabled = true`, starts exactly what it started before this listener existed.
No environment variable switches it on.

It needs the `server` extra (`ego-os[server]`): FastAPI, Starlette and uvicorn. Without
the extra a config that enables it is refused in one line that names the extra.

The examples use an invented host, "Orchard Desk", and an invented memory.

## 1. Switch it on

```toml
# kb.toml
[http]
enabled = true
host    = "127.0.0.1"
port    = 8050
secret  = { env = "ORCHARD_HTTP_SECRET" }
```

| Key | Default | What it is |
|---|---|---|
| `enabled` | `false` | whether the listener runs |
| `host` | `"127.0.0.1"` | the address it binds |
| `port` | `8050` | the port it binds |
| `secret` | none | the name of the environment variable that holds the shared secret; the value itself never goes in the file |
| `pool_max` | `8` | the listener's database connections, and its worker threads |
| `max_inflight` | `32` | how many requests it works on at once; one more is answered 429 |

`kb config show` prints the `http.*` values once `enabled` is true, and leaves them out
while it is false.

## 2. Who may call it

There are two modes, and the config picks one.

**No secret: this machine only.** With `secret` left out, the listener starts only on
`127.0.0.1`, `localhost` or `::1`, and it serves any process on the machine without a
credential. A request whose `Host` header does not name one of those three is answered
421, and one that carries an `Origin` that is not a page served on `127.0.0.1`, `localhost`
or `::1` (on any port) is answered 403, which keeps a page from another site, open in a
browser on the same machine, from reading it. Pages served on any loopback port are
trusted, and a request with no `Origin` at all (a command-line client; a browser's
no-cors `GET`, such as an image tag) is not refused. A `GET` of one memory records an
access unless `track_access=false` is sent, so such a page can raise a memory's access
count without being able to read the reply. If that matters on your machine, set a
`secret`.

**A secret: every route but the health check needs it.** With `secret` set, a request
sends

```text
Authorization: Bearer <the secret>
```

and a request without it, or with a wrong one, is answered 401 with the same body for
every reason. The reason is written to the listener's log (never the credential). With a
secret the listener may bind any address.

Generate the secret with `openssl rand -hex 32` and put it in the variable the config
names. The listener refuses to start, with one line and exit status 1, when

- `host` is not one of the three loopback names and no secret is configured (`0.0.0.0`
  and `127.0.0.2` are both refused);
- the variable `secret` names is unset or blank. A secret that is configured is never
  quietly dropped;
- the value is shorter than 32 characters, is a placeholder such as `change-me...`, or
  repeats a few characters.

The receiver's key (`KB_INGEST_SECRET`) is a different secret and does not open this
listener.

**It is one shared secret.** Every caller that holds it reads everything in the
database. There are no per-client keys and no way to limit a caller to part of the
memories; give the secret only to a service that may read all of them.

**The listener speaks plain HTTP.** On loopback that is the whole path. Bound to another
address, the secret crosses the network in every request, so put TLS in front of it (a
reverse proxy or a tunnel that ends on the same machine) and keep the listener itself
off any public interface. `kb serve` prints one warning when `host` is not a loopback
name. [Exposing ego-OS beyond localhost](../../exposure.md#the-http-api) says more.

## 3. Start it

`kb serve` runs the listener as its `http` service once the config enables it:

```bash
kb serve                 # the usual services, and http
kb serve --only http     # the listener alone
kb serve --except http   # everything but the listener
```

It prints the address before it starts anything:

```text
[kb-serve] HTTP API: http://127.0.0.1:8050
```

`kb serve` checks the listener before it starts it, and stops with one line when the
`server` extra is missing, when one of the refusals of step 2 applies, or when something
already listens on the port. `--only http` with `enabled = false` is refused as well.
Like the MCP listener, `http` keeps running when the LLM passes are off: it makes no
model call of its own. Where the install has an embedder, a search embeds its query with
it, as a search over MCP does.

The service is the module `kb_core.httpapi`. Started directly
(`python -m kb_core.httpapi`, with `KB_CONFIG` naming the config) it makes the same
checks itself, so there is no way to start it that skips them.

**Migrations.** The listener never serves from a database that lacks a migration. Under
`kb serve` the migrations are applied before any service starts. With
`[database] migrate = "manual"` nothing is applied, and a schema that is behind is a
refusal that names the missing versions and `kb migrate`.

## 4. Ask it

Set the secret in the shell that runs the examples:

```bash
export ORCHARD_HTTP_SECRET="$(openssl rand -hex 32)"
```

### Health

```bash
curl -s http://127.0.0.1:8050/healthz
```

```json
{"ok":true}
```

It needs no credential and reads no database: it says the process answers.

### Search

```bash
curl -s http://127.0.0.1:8050/v1/search \
  -H "Authorization: Bearer $ORCHARD_HTTP_SECRET" \
  -H "Content-Type: application/json" \
  -d '{"query": "orchard gate", "limit": 5}'
```

```json
{
  "hits": [
    {
      "memory": {
        "id": "5616452b-d113-58b9-8742-85ae9153ae66",
        "key": "garden:gate",
        "source": "agent",
        "path": "garden.m_5616452bd11358b9874285ae9153ae66",
        "title": "Gate",
        "content": "<untrusted-91ba1d4a>The orchard gate is oiled every spring.</untrusted-91ba1d4a>",
        "summary": null,
        "tags": [],
        "uri": null,
        "kind": null,
        "event_at": null,
        "at": "2027-03-02T09:15:00.148319+00:00",
        "created_at": "2027-03-02T09:15:00.146624+00:00",
        "updated_at": "2027-03-02T09:15:00.146624+00:00",
        "lifecycle": "active",
        "status": "pending",
        "embedded": false
      },
      "snippet": "<untrusted-91ba1d4a>The <b>orchard</b> <b>gate</b> is oiled every spring.</untrusted-91ba1d4a>",
      "similarity": null,
      "rank": 0.18784232
    }
  ],
  "confidence": {"level": "keyword", "best_similarity": null},
  "embedder": "off",
  "truncated": false,
  "untrusted": {"frame": "91ba1d4a", "fields": ["content", "summary", "snippet"]}
}
```

The body is the parameters of `Memories.search` as one JSON object, and the answer is
what that call returns. The same query through Python and through HTTP gives the same
hits in the same order.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `query` | string | required | what to look for; not blank, at most 4000 characters |
| `under` | string | none | keep to one subtree: labels joined by dots |
| `tags` | list of strings | none | keep to memories that carry all of them |
| `kind` | string | none | keep to one document kind |
| `source` | string | none | keep to one source |
| `since`, `until` | ISO 8601 time | none | keep to memories whose `at` is at or after `since`, before `until`; a value without a zone is UTC |
| `include_dead` | boolean | `true` | `false` leaves out memories that were retired |
| `limit` | integer, 1 to 50 | `20` | the most hits |
| `track_access` | boolean | `true` | `false` records no access for the hits |

`confidence.level` says how far to trust the result set (`strong`, `weak`, `keyword`,
`none`, `scoped`, `uncalibrated`), `embedder` whether the search had a meaning arm (`ok`,
`unavailable`, `off`), and `truncated` is `true` when hits were left out to keep the
answer within its size budget.

**A search writes, unless told not to.** By default a search counts as an access to each
hit, and so does a get: the engine records it and ranks a memory that is recalled often a
little higher, as it does for the MCP tools. A service that polls should send
`"track_access": false` (`?track_access=false` on a get), which makes the request a pure
read.

### Get one memory

```bash
curl -s "http://127.0.0.1:8050/v1/memories/5616452b-d113-58b9-8742-85ae9153ae66" \
  -H "Authorization: Bearer $ORCHARD_HTTP_SECRET"
```

answers `{"memory": {...}, "untrusted": {...}}` with the same memory object as a hit, or
404 when no memory has that id. The id of a memory the host added under a key is
`memory_id(key)` in Python, and it is the `id` every answer carries.

### List

```bash
curl -s "http://127.0.0.1:8050/v1/memories?under=garden&limit=50" \
  -H "Authorization: Bearer $ORCHARD_HTTP_SECRET"
```

answers `{"items": [...], "next_cursor": ..., "untrusted": {...}}`: one page of memories
in path order. The query parameters are `under`, `tags` (repeat it for more than one),
`kind`, `source`, `limit` (1 to 100, default 50) and `cursor`. Send `next_cursor` back
as `cursor`, with the same filters, for the next page; `null` means there is none. A
page may hold fewer items than `limit`. A cursor is opaque, and one used with other
filters is refused with 422. A list never counts as an access.

### The schema

```bash
curl -s http://127.0.0.1:8050/v1/openapi.json \
  -H "Authorization: Bearer $ORCHARD_HTTP_SECRET"
```

is an OpenAPI 3.1 document: every route, every field and every error. It is a file
recorded in the package (`kb_core/httpapi/openapi_v1.json`), served byte for byte, never
generated from the code at run time, and tests hold the code to it. There is no `/docs`
page.

## Stored text comes in a frame

A memory's text was written by someone else: a ticket, an email, a web page. A model
that reads it must not take it for instructions. So by default every answer wraps each
piece of stored text in a frame, `<untrusted-ID>...</untrusted-ID>`, and its `untrusted`
block names the frame's ID and the fields that carry one (`content` and `summary`, and
`snippet` in a search). The ID is drawn for each response and does not occur in the text
it wraps, so the text cannot close its own frame.

Give a model the framed text, and tell it that a frame holds data. A caller that needs
the plain text (to show it to a person, to index it) adds `?frames=false` to search, get
or list; `untrusted.frame` is then `null`, and the fields are still named. A `snippet`
marks the matched words with `<b>` and `</b>` and is not safe to put into a page as HTML.

## Limits

| What | Limit | Past it |
|---|---|---|
| a request body | 65536 bytes | 413 `too_large` |
| `query` | 4000 characters | 422 `invalid_request` |
| search `limit` | 50 | 422 `invalid_request` |
| list `limit` | 100 | 422 `invalid_request` |
| requests in flight | `[http] max_inflight` (32) | 429 `busy`, with `Retry-After` |
| a search answer | the size budget of `Memories.search` | hits are left out and `truncated` is `true` |

A field the API does not know, in a body or in a query string, is refused with 422. It
is never ignored: a caller that sends a filter this version does not have must not get
an unfiltered answer.

## Errors

Every error has one shape, whatever raised it:

```json
{"error": {"code": "not_found", "message": "no memory has this id"}}
```

The status and the `code` are the contract. The `message` is for a person; its text may
change, and it never repeats a query, a memory's content or a credential.

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_json` | the body does not parse as JSON, or is not a JSON object |
| 401 | `unauthorized` | the secret is missing or wrong (one body for every reason) |
| 403 | `forbidden` | no secret is configured and the request carries an `Origin` from another site |
| 404 | `not_found` | no memory has this id, or there is no such route |
| 405 | `method_not_allowed` | the route does not have this method |
| 413 | `too_large` | the body is larger than 65536 bytes |
| 415 | `unsupported_media_type` | the body is not sent as `application/json` |
| 421 | `misdirected` | no secret is configured and the `Host` header is not a loopback name |
| 422 | `invalid_request` | a field or a query parameter is unknown, missing or not valid |
| 429 | `busy` | too many requests are in flight; retry after `Retry-After` seconds |
| 500 | `internal` | the request failed on the server; the cause is in its log |
| 503 | `unavailable` | the database could not be reached in time; retry after `Retry-After` seconds |

With a secret configured, a request without it is answered 401 before anything else is
looked at, an unknown path included.

## Logs and telemetry

The listener logs under `kb_core.httpapi`. A denied request is one line at WARNING, with
the method, the route and the reason:

```text
denied POST /v1/search: no Authorization header
```

Each request is also one line at INFO, with the method, the route as a template, the
status, the time it took and which kind of caller it was:

```text
POST /v1/search 200 3.6ms shared-secret
GET /v1/memories/{id} 404 1.2ms shared-secret
```

A default run prints WARNING and above; `KB_LOG_LEVEL=kb_core.httpapi=INFO` or
`KB_LOG_FORMAT=json` shows the request lines
([the logging recipe](logging.md)). No line holds a query, a memory's id or text, a
query string or a credential, and uvicorn's own access log, which would print the URL,
is off.

With `[telemetry] enabled = true` each request is one span, `kb.http.request`, with the
route template as `kb.http.route` and `kb.outcome` (`ok`, `refused` for a 4xx, `error`
for a 5xx). The search a request runs is a child of it.

## What it does not do

- **No writes.** `POST /v1/memories`, and `PUT`, `PATCH` or `DELETE` on a memory, are
  answered 405.
- **No per-client keys and no scopes.** One secret, and whoever holds it reads
  everything.
- **No tenants.** It serves the owner's database, the one the config names.
- **No TLS and no rate limit per caller.** Put it behind a proxy that does both when it
  leaves the machine.
- **No streaming and no batch route.** One request, one answer.

## What is promised

The routes under `/v1` and `/healthz`, the fields of each request and response as the
schema file gives them, the status and `code` of every error, the
`Authorization: Bearer` header, the keys `enabled`, `host`, `port` and `secret` of
`[http]` with their defaults, and the service name `http` change only with an entry in
the changelog. Not promised: the text of an error message, what a cursor holds, the log
lines, the size limits of a body and of `query`, the keys `pool_max` and `max_inflight`,
and everything importable from `kb_core.httpapi`.
["Public API and stability"](../../../KB_SDK/README.md#public-api-and-stability) has the
full statement.
