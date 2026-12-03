"""The skeletons in the connector-authoring skill are run, so they cannot drift from the
contract they teach.

An author copies those skeletons, and so copies whatever they get wrong: a skeleton that
quotes a whole item in a read error puts that item's body in the daemon log of every
connector written from it. Each one is built here the way a configured source is built,
through `build_source`, and held to what the skill says about it.

The skill is a workflow file that is not part of the published tree, so in a public
checkout these tests skip.
"""

import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb_core.config import Source
from kb_core.ingest.sources import build_source
from kb_core.registry import default_registry
from kb_core.validation import validate

SKILL = (Path(__file__).resolve().parents[1]
         / ".claude" / "skills" / "creating-kb-adapters" / "SKILL.md")

pytestmark = pytest.mark.skipif(
    not SKILL.exists(), reason="no connector-authoring skill (public checkout)")

WHEN = datetime(2026, 1, 5, 9, 30, tzinfo=timezone.utc)
# Stands in for what a ticket's body may hold. It must never reach an error message.
BODY = "BODY-THAT-MUST-NOT-BE-LOGGED"


def _skeleton(name: str) -> type:
    """The class `name` as the skill's skeleton defines it. The skeleton is the fenced
    Python block whose docstring opens with that name."""
    blocks = re.findall(r"^```python\n(.*?)^```", SKILL.read_text(encoding="utf-8"),
                        flags=re.S | re.M)
    (block,) = [b for b in blocks if b.startswith(f'"""{name}:')]
    namespace: dict = {"__name__": "connector_skill_skeleton"}
    exec(compile(block, str(SKILL), "exec"), namespace)
    return namespace[name]


def _ticket(key: str, **changes) -> SimpleNamespace:
    fields = {"key": key, "title": "Printer jams", "body": "It jams on page two.",
              "labels": ["hardware"], "url": f"https://tracker.example.com/{key}",
              "created_at": WHEN, "updated_at": WHEN, "closed_at": None}
    return SimpleNamespace(**{**fields, **changes})


def _tracker(items, *, reachable: bool = True) -> type:
    """The pull skeleton with the two members it leaves to the author filled in."""
    class Tracker(_skeleton("TicketAdapter")):
        def _reachable(self):
            return reachable

        def _iter_items(self):
            return iter(items)

    return Tracker


def _built(connector: type, **options):
    return build_source(Source(name="support", connector=connector, options=options))


def test_the_pull_skeleton_is_built_from_config_and_yields_valid_records():
    cfg = _built(_tracker([_ticket("T-1"), _ticket("T-2", body="")]), project="support")
    assert cfg.mode == "pull" and cfg.adapter.source == "support"
    first, blank = cfg.adapter.fetch()
    for record in (first, blank):
        validate(record, default_registry())
        assert (record.source, record.parent_path) == ("support", "Tickets.support")
    assert (first.external_id, first.content, first.event_at) == ("T-1", "It jams on page two.", None)
    assert blank.content == "Printer jams"              # never empty: falls back to the title
    assert cfg.adapter.errors == []


def test_the_pull_skeleton_reports_a_bad_item_by_its_key_and_never_quotes_it():
    """A read error goes to `SyncResult.errors`, the daemon log and the dashboard. It
    names the item; it does not carry the item."""
    bad = _ticket("T-2", body=BODY, labels=None)        # list(None) raises while it is built
    cfg = _built(_tracker([bad, _ticket("T-3")]), project="support")
    assert [r.external_id for r in cfg.adapter.fetch()] == ["T-3"]      # the scan went on
    (error,) = cfg.adapter.errors
    assert error.startswith("T-2: skipped (")
    assert BODY not in error and "namespace(" not in error
    assert [r.external_id for r in cfg.adapter.fetch()] == ["T-3"]
    assert len(cfg.adapter.errors) == 1                 # fetch() resets the list as it starts


def test_the_pull_skeleton_raises_when_the_source_is_unreachable():
    """Raising is what aborts the sync before its prune; an empty fetch would instead
    read as an emptied source."""
    cfg = _built(_tracker([_ticket("T-1")], reachable=False), project="support")
    with pytest.raises(ConnectionError):
        list(cfg.adapter.fetch())


def test_the_pull_skeleton_refuses_an_option_it_does_not_declare():
    with pytest.raises(ValueError, match=r"source\.support\.options"):
        _built(_tracker([]), project="support", projct="typo")


def test_the_push_skeleton_decodes_under_the_configured_name():
    cfg = build_source(Source(name="shop", connector=_skeleton("OrderDecoder")))
    assert cfg.mode == "push" and cfg.decoder.source == "shop"
    record = cfg.decoder.decode({"order_id": 41, "summary": "Two chairs"})
    validate(record, default_registry())
    assert ((record.source, record.external_id, record.content, record.parent_path)
            == ("shop", "41", "Two chairs", "Orders"))
    with pytest.raises(KeyError):
        cfg.decoder.decode({"summary": "no id"})
