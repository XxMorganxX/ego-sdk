"""The old import paths of the connector contract keep working for one release.

`kb_core.adapters.base`, `kb_core.adapters.identity` and `kb_core.adapters.webhook` are
re-exports of `kb_core.connectors` now. Each must hand back the very same objects (a second
`Adapter` protocol or `SyncResult` class would split `isinstance` checks between old and new
importers), each must say so with a `DeprecationWarning` that names the new home, and
nothing the engine itself imports may go through one of them.
"""
import importlib
import subprocess
import sys

import pytest

OLD = [("kb_core.adapters.base", "kb_core.connectors",
        ["SyncResult", "write_counter", "Ingestor", "DefaultIngestor", "DEFAULT_INGESTOR",
         "Adapter", "PushDecoder"]),
       ("kb_core.adapters.identity", "kb_core.connectors",
        ["Observation", "IdentityStrategy", "PathIdentity", "FrontmatterIdentity"])]


@pytest.mark.parametrize("old, new, names", OLD)
def test_an_old_contract_path_still_imports_and_warns(old, new, names, monkeypatch):
    monkeypatch.delitem(sys.modules, old, raising=False)
    with pytest.warns(DeprecationWarning, match="kb_core.connectors"):
        module = importlib.import_module(old)
    for name in names:
        assert getattr(module, name) is getattr(importlib.import_module(new), name)


def test_webhook_decoder_is_the_record_decoder_under_its_old_name(monkeypatch):
    from kb_core.connectors import RecordDecoder
    for name in ("kb_core.adapters.webhook", "kb_core.adapters.webhook.decoder"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    with pytest.warns(DeprecationWarning, match="kb_core.connectors"):
        package = importlib.import_module("kb_core.adapters.webhook")
    assert package.WebhookDecoder is RecordDecoder
    assert importlib.import_module("kb_core.adapters.webhook.decoder").WebhookDecoder is RecordDecoder


def test_the_engine_itself_never_takes_a_deprecated_path():
    # The filter matches the start of the message, and each shim's message starts with
    # its own module name, so only this project's deprecations become errors here.
    out = subprocess.run(
        [sys.executable, "-W", "error:kb_core.adapters:DeprecationWarning", "-c",
         "import kb_core.sync, kb_core.ingest.drain, kb_core.ingest.config, "
         "kb_core.ingest.sources, kb_core.engine, kb_core.config.legacy"],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
