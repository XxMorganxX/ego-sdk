"""Building sources from config: a `Source` names a connector by import path or by class,
and `kb_core.ingest.sources` turns it into the `SourceConfig` the scheduler runs.

Two things are pinned here above all. An install with no `kb.toml` must get exactly the
sources it always got, so what the generic builder makes of the legacy translation is
pinned shape for shape (the tests in `test_ingest_config.py` and `test_vault_source.py`,
written against the hand-built loader this replaced, run through it too). And the
configured name is the source's identity: the
connector instance is given that name whether it is an adapter or a decoder, because the
records it produces carry the instance's `source` while pruning, deletes and manifests
address the configured one.

Pure apart from the last test, which asks the scheduler for its own job names."""
from datetime import timedelta

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from kb_connectors.obsidian.adapter import ObsidianAdapter
from kb_connectors.vault.decoder import VaultDecoder
from kb_core.config import RESERVED_SOURCE_NAMES, ConfigError, Source
from kb_core.config.legacy import legacy_sources
from kb_core.connectors import RecordDecoder
from kb_core.ingest.sources import (
    build_source,
    build_sources,
    connector_mode,
    resolve_connector,
    validate_options,
)

OBSIDIAN = "kb_connectors.obsidian:ObsidianAdapter"
WEBHOOK = "kb_core.connectors:RecordDecoder"


class Tickets:
    """A pull connector with options and no `from_options`: built as `Tickets(options)`."""

    source = "tickets-class"

    class Options(BaseModel):
        model_config = ConfigDict(extra="forbid")
        prefix: str

    def __init__(self, options):
        self.options = options

    def fetch(self):
        yield from ()


class Plain:
    """A pull connector that takes no options at all."""

    source = "plain-class"

    def fetch(self):
        yield from ()


class Picky:
    """A pull connector whose constructor refuses a value its `Options` accepted, which
    is what any connector outside the built-in ones may still do."""

    source = "picky-class"

    class Options(BaseModel):
        model_config = ConfigDict(extra="forbid")
        size: int

    def __init__(self, options):
        if options.size > 3:
            raise ValueError("size must be 3 or less")

    def fetch(self):
        yield from ()


class Neither:
    """Not a connector: it can be neither pulled nor pushed."""


class Both:
    """Not a connector either: pull or push has to be one answer."""

    def fetch(self):
        yield from ()

    def decode(self, payload):
        return payload


def _shape(c):
    """Everything about a built source that the scheduler, the sync and the drain read."""
    connector = c.adapter or c.decoder
    return (c.source, c.mode, c.period, c.prune, c.is_enrichable, c.enabled,
            [t.name for t in c.pipeline.post], type(connector).__name__,
            getattr(connector, "_root_label", "n/a"), getattr(c.adapter, "_stamp", "n/a"),
            str(getattr(c.adapter, "_vault", "n/a")), connector.source)


def test_the_legacy_translation_builds_today_s_sources():
    got = build_sources(legacy_sources({"KB_OBSIDIAN_VAULT": "/v"}, settings={
        "obsidian": {"period_seconds": 0},
        "webhook": {"enabled": True, "is_enrichable": False}}))
    assert [_shape(c) for c in got] == [
        ("obsidian", "pull", timedelta(0), True, True, True,
         ["flag_enrichment", "recompute_importance"],
         "ObsidianAdapter", "Obsidian", True, "/v", "obsidian"),
        ("webhook", "push", timedelta(seconds=60), False, False, True,
         ["recompute_importance"],
         "RecordDecoder", "n/a", "n/a", "n/a", "webhook")]


def test_decoder_source_follows_the_configured_name():
    (cfg,) = build_sources([Source(name="orders", connector=WEBHOOK)])
    assert cfg.source == "orders" and cfg.decoder.source == "orders"
    assert cfg.decoder.decode({"external_id": "o1"}).source == "orders"
    assert RecordDecoder.source == "webhook"                       # the class is untouched


def test_adapter_source_follows_the_configured_name_and_two_names_may_share_a_connector():
    a, b = build_sources([Source(name="north", connector=Tickets, options={"prefix": "N"}),
                          Source(name="south", connector=Tickets, options={"prefix": "S"})])
    assert (a.adapter.source, b.adapter.source) == ("north", "south")
    assert a.adapter is not b.adapter and a.pipeline is not b.pipeline
    assert Tickets.source == "tickets-class"


def test_a_class_without_from_options_is_built_with_the_options_object():
    (cfg,) = build_sources([Source(name="t", connector=Tickets, options={"prefix": "T"})])
    assert isinstance(cfg.adapter.options, Tickets.Options)
    assert cfg.adapter.options.prefix == "T" and cfg.mode == "pull"


def test_options_errors_name_the_field():
    for spec, field in (
            (Source(name="n", connector=OBSIDIAN, options={"vault": "/v", "colour": "x"}),
             "source.n.options.colour"),
            (Source(name="n", connector=OBSIDIAN, options={}), "source.n.options.vault"),
            (Source(name="n", connector=OBSIDIAN, options={"vault": ""}),
             "source.n.options.vault"),
            (Source(name="n", connector=OBSIDIAN, options={"vault": "/v", "stamp": "yes"}),
             "source.n.options.stamp"),
            # The model refuses a layer the constructor would refuse, and names the option.
            (Source(name="n", connector=OBSIDIAN, options={"vault": "/v", "layer": "!!!"}),
             "source.n.options.layer"),
            (Source(name="p", connector=Plain, options={"a": 1}), "source.p.options")):
        with pytest.raises(ConfigError) as e:
            build_source(spec)
        assert e.value.field == field


def test_a_constructor_error_keeps_its_cause_and_its_text():
    spec = Source(name="n", connector=Picky, options={"size": 9})
    with pytest.raises(ConfigError) as e:
        build_source(spec)
    assert e.value.field == "source.n.options"
    assert e.value.message.startswith("Picky: ")
    assert isinstance(e.value.__cause__, ValueError)
    assert str(e.value.__cause__) in e.value.message


def test_a_rejected_option_value_is_never_echoed():
    spec = Source(name="n", connector=OBSIDIAN,
                  options={"vault": "/v", "stamp": "hunter2-hunter2"})
    with pytest.raises(ConfigError) as e:
        build_source(spec)
    assert "hunter2" not in str(e.value) and e.value.__cause__ is None
    assert e.value.__suppress_context__                    # nothing chained into a traceback


def test_connector_errors_name_the_field():
    for ref, needle in (("nope_pkg.mod:Thing", "nope_pkg.mod"), ("kb_core.paths:Missing", "Missing"),
                        ("kb_core.paths:sanitize_slug", "sanitize_slug"),   # there, but no class
                        (Neither, "fetch"), (Both, "fetch")):
        with pytest.raises(ConfigError) as e:
            build_source(Source(name="x", connector=ref))
        assert e.value.field == "source.x.connector" and needle in e.value.message


def test_the_steps_can_be_run_without_constructing_anything():
    # What a config check does: resolve, derive the mode, validate the options, build nothing.
    cls = resolve_connector(OBSIDIAN, field="source.n")
    assert cls is ObsidianAdapter and resolve_connector(Tickets, field="source.n") is Tickets
    assert connector_mode(cls, field="source.n") == "pull"
    assert connector_mode(RecordDecoder, field="source.n") == "push"
    opts = validate_options(cls, {"vault": "/v"}, field="source.n")
    assert opts == ObsidianAdapter.Options(vault="/v", layer="Obsidian", stamp=True)
    assert validate_options(Plain, {}, field="source.n") is None


def test_prune_defaults_true_for_pull_and_is_forced_false_for_push():
    pull, push, kept = build_sources([
        Source(name="a", connector=Plain),
        Source(name="b", connector=WEBHOOK, prune=True),
        Source(name="c", connector=Plain, prune=False)])
    assert (pull.prune, push.prune, kept.prune) == (True, False, False)


def test_disabled_sources_are_not_built():
    # Not even resolved: a switched-off source may name a connector that is not installed.
    assert build_sources([Source(name="a", connector="nope_pkg.mod:Thing", enabled=False)]) == []


def test_built_in_options_and_unchanged_constructors():
    a = ObsidianAdapter.from_options(ObsidianAdapter.Options(vault="/v"))
    assert (a._root_label, a._stamp, str(a._vault)) == ("Obsidian", True, "/v")
    bare = ObsidianAdapter.from_options(ObsidianAdapter.Options(vault="/v", layer="", stamp=False))
    assert bare._root_label is None and bare._stamp is False
    plain = ObsidianAdapter("/v")
    assert (plain._root_label, plain._stamp) == (None, False)
    assert VaultDecoder.from_options(VaultDecoder.Options(layer="Mine"))._root_label == "Mine"
    assert VaultDecoder.from_options(VaultDecoder.Options(layer=""))._root_label is None
    assert VaultDecoder()._root_label == "Obsidian"
    assert isinstance(RecordDecoder.from_options(RecordDecoder.Options()), RecordDecoder)
    with pytest.raises(ValidationError):
        RecordDecoder.Options(anything=1)
    with pytest.raises(ValidationError):                   # frozen, like the config it came from
        ObsidianAdapter.Options(vault="/v").stamp = False


def test_scheduler_job_names_are_reserved(kb, pool):
    from kb_core.ingest.daemon import build_jobs
    names = {j.name for j in build_jobs(kb, pool, [])}
    assert names == {"enrichment", "promotion"} and names <= RESERVED_SOURCE_NAMES
