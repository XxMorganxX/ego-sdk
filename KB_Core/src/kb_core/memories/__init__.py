"""The engine's memory API: `Memories`, its async form `AsyncMemories`, what they return
and what they raise.

    from kb_core.memories import Memories        # or, for a host: from ego_os import Memories
    from kb_core.memories import AsyncMemories   # the same verbs, for an asyncio host

The eighteen names below are the ones `ego_os` exports, and `KB_SDK/README.md`
("Public API and stability") says what is promised about each. Everything else in this
package is not public and may change without notice: the modules themselves, the framer
(`kb_core.memories.framing.Frame`), the query-vector recipe and the size cap
(`kb_core.memories.query`), which the MCP server imports under its own names, and the
limits and helpers of `kb_core.memories.facade`, and `AsyncMemories._run`.

Only the standard library and `kb_core` are imported anywhere in this package, so a bare
install imports it without any extra.
"""
from kb_core.memories.aio import AsyncMemories as AsyncMemories
from kb_core.memories.errors import Conflict as Conflict
from kb_core.memories.errors import InvalidRequest as InvalidRequest
from kb_core.memories.errors import MemoriesError as MemoriesError
from kb_core.memories.errors import NotFound as NotFound
from kb_core.memories.errors import StartupError as StartupError
from kb_core.memories.errors import TooLarge as TooLarge
from kb_core.memories.errors import Unavailable as Unavailable
from kb_core.memories.facade import Memories as Memories
from kb_core.memories.facade import memory_id as memory_id
from kb_core.memories.framing import UNTRUSTED_NOTE as UNTRUSTED_NOTE
from kb_core.memories.framing import unframe as unframe
from kb_core.memories.types import Confidence as Confidence
from kb_core.memories.types import Hit as Hit
from kb_core.memories.types import Memory as Memory
from kb_core.memories.types import Page as Page
from kb_core.memories.types import SearchResults as SearchResults
from kb_core.memories.types import UntrustedText as UntrustedText

__all__ = [
    "UNTRUSTED_NOTE",
    "AsyncMemories",
    "Confidence",
    "Conflict",
    "Hit",
    "InvalidRequest",
    "Memories",
    "MemoriesError",
    "Memory",
    "NotFound",
    "Page",
    "SearchResults",
    "StartupError",
    "TooLarge",
    "Unavailable",
    "UntrustedText",
    "memory_id",
    "unframe",
]
