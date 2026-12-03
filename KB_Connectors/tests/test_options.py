"""What a config file may write for the built-in connectors, and what the engine builds
from it.

Two promises. A config check validates options against a connector's `Options` model and
constructs nothing, so for the connectors shipped here the model has to refuse everything
the constructor would refuse: otherwise a file passes the check and the daemon then
refuses it. And the engine builds each connector from nothing but its import path and its
options, which is the only way an install reaches them.
"""
import pytest

from kb_connectors.obsidian.adapter import ObsidianAdapter
from kb_connectors.vault.decoder import VaultDecoder
from kb_core.config import ConfigError, Source
from kb_core.ingest.sources import build_source, validate_options

# Layers a constructor takes: an empty one places notes at the root, and any name with at
# least one usable character is reduced to a tree label by the constructor.
ACCEPTED = ["Obsidian", "", "Work Notes", "a/b"]
# Layers with nothing a tree label can be made of.
REFUSED = ["!!!", "   ", "_", "é"]


def _by_hand(cls, layer):
    """The connector as code builds it, which is what `from_options` does with a layer."""
    if cls is ObsidianAdapter:
        return cls("/Users/you/Notes", root_label=layer or None)
    return cls(root_label=layer or None)


@pytest.mark.parametrize("cls", [ObsidianAdapter, VaultDecoder])
@pytest.mark.parametrize("layer", ACCEPTED + REFUSED)
def test_options_accept_exactly_the_layers_the_constructor_accepts(cls, layer):
    """A config that passes the check must be one the daemon can build: the options
    model and the constructor have to give the same answer for every layer."""
    options = {"layer": layer, **({"vault": "/Users/you/Notes"} if cls is ObsidianAdapter else {})}
    try:
        _by_hand(cls, layer)
        constructs = True
    except ValueError:
        constructs = False
    assert constructs is (layer in ACCEPTED)
    if constructs:
        checked = validate_options(cls, options, field="source.s")
        assert checked.layer == layer                 # checked, never rewritten
        built = cls.from_options(checked)
        assert built._root_label == _by_hand(cls, layer)._root_label
    else:
        with pytest.raises(ConfigError) as err:
            validate_options(cls, options, field="source.s")
        assert err.value.field == "source.s.options.layer"
        assert layer.strip() == "" or layer not in err.value.message      # never echoed


def test_connectors_build_through_the_engine_from_their_import_paths(tmp_path):
    notes = build_source(Source(name="notes", connector="kb_connectors.obsidian:ObsidianAdapter",
                                options={"vault": str(tmp_path)}))
    pushed = build_source(Source(name="pushed", connector="kb_connectors.vault:VaultDecoder"))
    assert (notes.mode, type(notes.adapter), notes.adapter.source) == ("pull", ObsidianAdapter, "notes")
    assert (notes.adapter._root_label, notes.adapter._stamp) == ("Obsidian", True)
    assert (pushed.mode, type(pushed.decoder), pushed.decoder.source) == ("push", VaultDecoder, "pushed")
    assert pushed.prune is False and notes.prune is True
