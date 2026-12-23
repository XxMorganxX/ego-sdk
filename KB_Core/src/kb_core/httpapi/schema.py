"""The request models of the HTTP API, and the recorded schema file.

Nothing in a request is parsed by a framework feature. A handler reads the body itself,
parses it with `json`, and validates the result by calling one of these models; for a
query string it builds a mapping from the raw pairs (`query_mapping`) and validates that
the same way. Every model forbids a field it does not declare, so an unknown field is
refused by this code on every FastAPI version the `server` extra allows.

A body is validated strictly: a JSON string is never read as a number. A query string
holds only text, so its two non-text kinds are spelt one way each: a flag is `true` or
`false`, and a count is decimal digits.

The schema of the API is a file written by hand, `openapi_v1.json`, beside this module.
`GET /v1/openapi.json` returns its bytes. It is not generated from the application, so it
does not change when FastAPI or pydantic does. Tests hold it to these models and to the
responses the listener really sends.

Standard library, pydantic and `kb_core` only.
"""
from __future__ import annotations

import re
from importlib import resources
from typing import Annotated, Any, ClassVar
from urllib.parse import parse_qsl

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from kb_core.memories.facade import LIST_LIMIT_MAX, SEARCH_LIMIT_MAX

# The file `GET /v1/openapi.json` returns, as package data.
SCHEMA_FILE = "openapi_v1.json"

# The longest search query, in characters. A query is embedded and matched as words;
# nothing longer than a few sentences is one.
QUERY_MAX_CHARS = 4000

# The most pairs a query string may hold.
QUERY_MAX_PAIRS = 64

_DIGITS = re.compile(r"[0-9]{1,6}")


def schema_bytes() -> bytes:
    """The recorded schema, exactly as the file holds it."""
    return resources.files(__package__).joinpath(SCHEMA_FILE).read_bytes()


def _flag(value: object) -> object:
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError("a flag is true or false")


def _count(value: object) -> object:
    if isinstance(value, str) and _DIGITS.fullmatch(value) is not None:
        return int(value)
    raise ValueError("a count is decimal digits")


# A flag and a count as a query string spells them.
_QueryFlag = Annotated[bool, BeforeValidator(_flag)]
_QueryCount = Annotated[int, BeforeValidator(_count)]


class _Request(BaseModel):
    """What every request model is: strict, closed, and silent about what it was given
    (a validation error never repeats the input)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True,
                              hide_input_in_errors=True)

    # The fields a query string may give more than once.
    repeatable: ClassVar[frozenset[str]] = frozenset()


class SearchBody(_Request):
    """The body of `POST /v1/search`: the parameters of `Memories.search`, under the
    names they have in Python. `since` and `until` are ISO 8601 strings."""

    query: Annotated[str, Field(max_length=QUERY_MAX_CHARS)]
    under: str | None = None
    tags: list[str] | None = None
    kind: str | None = None
    source: str | None = None
    since: str | None = None
    until: str | None = None
    include_dead: bool = True
    limit: Annotated[int, Field(ge=1, le=SEARCH_LIMIT_MAX)] = 20
    track_access: bool = True


class SearchQuery(_Request):
    """The query string of `POST /v1/search`."""

    frames: _QueryFlag = True


class GetQuery(_Request):
    """The query string of `GET /v1/memories/{id}`."""

    track_access: _QueryFlag = True
    frames: _QueryFlag = True


class ListQuery(_Request):
    """The query string of `GET /v1/memories`: the parameters of `Memories.list`.
    `tags` may be given more than once."""

    under: str | None = None
    tags: list[str] | None = None
    kind: str | None = None
    source: str | None = None
    limit: Annotated[_QueryCount, Field(ge=1, le=LIST_LIMIT_MAX)] = 50
    cursor: str | None = None
    frames: _QueryFlag = True

    repeatable: ClassVar[frozenset[str]] = frozenset({"tags"})


class NoQuery(_Request):
    """The query string of a route that takes no parameter."""


class Repeated(ValueError):
    """A query parameter that takes one value was given more than once."""


def query_mapping(raw: bytes, model: type[_Request]) -> dict[str, Any]:
    """The pairs of a raw query string as the mapping `model` validates.

    A field `model` lists as repeatable collects every value given for it; any other name
    may appear once, and `Repeated` is raised for a second. A name the model does not
    know is carried through, so the model refuses it. Raises `ValueError` for a query
    string that is not ASCII, that does not decode as UTF-8 once unquoted, or that holds
    more than `QUERY_MAX_PAIRS` pairs."""
    pairs = parse_qsl(raw.decode("ascii"), keep_blank_values=True, errors="strict",
                      max_num_fields=QUERY_MAX_PAIRS)
    mapping: dict[str, Any] = {}
    for name, value in pairs:
        if name in model.repeatable:
            mapping.setdefault(name, []).append(value)
        elif name in mapping:
            raise Repeated(name)
        else:
            mapping[name] = value
    return mapping
