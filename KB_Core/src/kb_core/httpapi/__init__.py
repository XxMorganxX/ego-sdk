"""The HTTP read and search API: `POST /v1/search`, `GET /v1/memories/{id}` and
`GET /v1/memories`, the three read verbs of `kb_core.memories` over HTTP.

It is one listener, off by default (`[http] enabled`), behind the `server` extra, started
by `kb serve` as its `http` service or directly with `python -m kb_core.httpapi`. It has
no write route.

- `auth` decides, before anything is bound, whether the listener may start and what a
  request must carry (`bind_plan`). Standard library and `kb_core` only.
- `schema` holds the request models and loads the recorded schema file,
  `openapi_v1.json`, which `GET /v1/openapi.json` returns.
- `app` builds the application (`build_api`). It and `__main__` are the only modules of
  the package that import FastAPI or uvicorn.

What is public is the HTTP surface itself: the routes, the request and response shapes
the schema file records, the status and code of every error, and the `[http]` settings.
The Python names in this package are internal and may change.
"""
import logging

# The package's one logger, under its own name: a denial is one WARNING line on it and a
# request one INFO line.
log = logging.getLogger(__name__)
