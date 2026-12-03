"""RecordDecoder: the wire form of the contract's own record -> NodeRecord (pure).

A push source whose sender can already say what a record is needs no translation of its
own. It posts the record as JSON:

    {external_id, title?, content?, parent_path?, slug?, tags?, uri?}

and this decoder turns that into a `NodeRecord`. It is usable under any source name: the
engine sets `source` on the instance from the configured name, so two sources may share
this class and each record carries the name of the source that received it. `webhook` is
only the default, the name the built-in push source has always had.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict

from kb_core.domain import NodeRecord
from kb_core.paths import sanitize_slug


class RecordDecoder:
    """Payload contract: {external_id, title?, content?, parent_path?, slug?, tags?, uri?}.

    Only `external_id` is required. `content` falls back to the title and then to the
    id, and `slug` to the title and then to the id, so the smallest payload still lands
    as a readable note. Pure translation: no database access, no id computation.
    """
    # The default name. The engine replaces it on the instance with the configured one;
    # the class attribute stays, so a decoder built by hand is the `webhook` source.
    source = "webhook"

    class Options(BaseModel):
        """This decoder has nothing to configure. The empty model is declared anyway so
        that an option written for it by mistake is named as an unknown key."""

        model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    @classmethod
    def from_options(cls, options: "RecordDecoder.Options") -> Self:
        """The decoder a config entry describes."""
        return cls()

    def decode(self, payload: dict) -> NodeRecord:
        external_id = str(payload["external_id"])
        title = payload.get("title")
        content = str(payload.get("content") or "").strip() or (title or external_id)
        slug = payload.get("slug") or title or external_id
        return NodeRecord(
            source=self.source, external_id=external_id, type="note",
            content=content, slug=sanitize_slug(str(slug)),
            parent_path=str(payload.get("parent_path", "")),
            title=title, tags=list(payload.get("tags", [])),
            uri=payload.get("uri"),
        )
