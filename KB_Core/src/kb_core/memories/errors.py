"""What the memory API raises: seven classes, each with one stable `code`.

A verb of `Memories` raises only these. `code` is a class attribute, the machine name of
the failure: it does not change with the message, whose text is not part of any promise
and never repeats a memory's content, a query or a credential. Where the engine's own
error is the reason, it is chained as `__cause__`.

Three of the classes are also the builtin a caller may already catch: `InvalidRequest` and
`Conflict` are `ValueError`s, `NotFound` is a `LookupError`.

Standard library only.
"""
from __future__ import annotations


class MemoriesError(Exception):
    """Base of everything the memory API raises. Raised as itself for a failure that has
    no class of its own: the cause is chained and logged."""

    code = "internal"


class StartupError(MemoriesError):
    """The memory API cannot start: the config, the database, its schema, the policy or
    the inference routing. Raised only when a `Memories` is built or opened."""

    code = "not_ready"


class InvalidRequest(MemoriesError, ValueError):
    """An argument is wrong: its type, its shape or its range. Nothing was written."""

    code = "invalid_request"


class TooLarge(InvalidRequest):
    """`content` or `summary` is over the size a memory may have. Nothing was written."""

    code = "too_large"


class NotFound(MemoriesError, LookupError):
    """No memory has that id. Raised by `update` only: `get` answers None and `delete`
    answers False."""

    code = "not_found"


class Conflict(MemoriesError, ValueError):
    """The write cannot be made as things stand: the place is held by another node, or
    the memory has nodes filed beneath it. Nothing was written."""

    code = "conflict"


class Unavailable(MemoriesError):
    """The database could not be reached in time, or the pool is closed. The same call may
    succeed later."""

    code = "unavailable"
