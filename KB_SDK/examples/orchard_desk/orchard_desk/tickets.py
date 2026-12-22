"""Orchard Desk's support tickets, as a source the engine pulls.

The engine calls `fetch()` whenever the source is synced, and `fetch()` yields one record
for every ticket the desk holds right now. The class is named in `kb.toml` by its import
path, `orchard_desk.tickets:Tickets`, so this package has to be importable by the Python
that runs the engine.

`Record` is imported from `kb_core.connectors`. It is not one of the public names of
`ego_os` yet, so it may change in a 0.x release; the import follows the quickstart's
step 4, which writes its connector the same way. It is the only thing this module takes
from the engine.
"""
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

from kb_core.connectors import Record

# Stands in for the desk's own store. A real connector reads its database or its API
# here. Each ticket: the key it has in the desk, the label it is stored under (letters,
# digits and underscores), its title and its text.
_TICKETS = (
    ("refund-window", "refund_window", "Refund window",
     "Orchard Pay refunds are accepted for thirty days after a sale."),
    ("card-reader", "card_reader", "Card reader",
     "The card reader pairs with the till over the counter network."),
    ("payout-schedule", "payout_schedule", "Payout schedule",
     "A payout reaches the shop's bank account two working days after the sale."),
    ("receipt-printer", "receipt_printer", "Receipt printer",
     "The receipt printer needs paper rolls eighty millimetres wide."),
)


class Tickets:
    """The tickets of one project."""

    class Options(BaseModel):
        """What `[source.options]` may hold. A key that is not declared here is refused."""

        model_config = ConfigDict(frozen=True, extra="forbid")
        project: str

    # Only the default: the engine sets `source` on the instance from the name the
    # source is configured under, so a record is built with `self.source`.
    source = "tickets"

    def __init__(self, options: "Tickets.Options") -> None:
        self.options = options

    def fetch(self) -> Iterator[Record]:
        for key, slug, title, content in _TICKETS:
            yield Record(
                source=self.source,
                # Stable: the same id updates the same record, and an id that is no
                # longer yielded is removed.
                external_id=f"{self.options.project}-{key}",
                type="note",
                parent_path="",                # a dotted folder path; "" is the source's root
                slug=slug,
                title=title,
                content=content,
            )
