"""The connector contract, `kb_core.connectors`: what it exports, what its protocols accept,
and that importing it never needs a database driver (a process with no driver installed
imports connectors through this package)."""
import subprocess
import sys

from kb_core.connectors import DEFAULT_INGESTOR, Adapter, DefaultIngestor, Ingestor, SyncResult
from kb_core.domain import NodeRecord

PUBLIC = {"Adapter", "PushDecoder", "Ingestor", "DefaultIngestor", "DEFAULT_INGESTOR",
          "SyncResult", "write_counter", "Pipeline", "IngestContext", "NodeRecord", "Record",
          "Observation", "IdentityStrategy", "PathIdentity", "FrontmatterIdentity",
          "RecordDecoder"}


def test_sync_result_defaults():
    r = SyncResult(source="obsidian")
    assert r.upserted == 0 and r.deleted == 0 and r.errors == []


def test_adapter_protocol_is_satisfied_by_a_simple_class():
    class Dummy:
        source = "dummy"
        def fetch(self):
            yield NodeRecord(source="dummy", external_id="1", type="note",
                             content="x", slug="x")
    assert isinstance(Dummy(), Adapter)


def test_adapter_protocol_allows_an_optional_ingestor():
    # Declaring a custom ingestor must not disqualify the adapter (the attribute is
    # intentionally not a required Protocol member).
    class WithIngest:
        source = "with_ingest"
        ingestor = DEFAULT_INGESTOR
        def fetch(self):
            yield NodeRecord(source="with_ingest", external_id="1", type="note",
                             content="x", slug="x")
    assert isinstance(WithIngest(), Adapter)


def test_default_ingestor_satisfies_the_ingestor_protocol():
    assert isinstance(DEFAULT_INGESTOR, Ingestor)
    assert isinstance(DefaultIngestor(), Ingestor)


def test_default_ingestor_delegates_to_kb_upsert():
    class FakeKB:
        def __init__(self):
            self.records = []
        def upsert(self, record):
            self.records.append(record)
            return "persisted-node"

    kb = FakeKB()
    record = NodeRecord(source="s", external_id="1", type="note", content="x", slug="x")
    assert DEFAULT_INGESTOR.upsert(kb, record) == "persisted-node"
    assert kb.records == [record]


def test_the_contract_exports_its_public_names():
    import kb_core.connectors as C
    from kb_core.domain import NodeRecord
    from kb_core.ingest.pipeline import IngestContext, Pipeline
    assert set(C.__all__) == PUBLIC and all(hasattr(C, name) for name in PUBLIC)
    assert C.Record is NodeRecord and C.NodeRecord is NodeRecord
    assert C.Pipeline is Pipeline and C.IngestContext is IngestContext
    # The written contract says which two hooks may use the KnowledgeBase.
    assert "prepare" in C.__doc__ and "Ingestor" in C.__doc__ and "KnowledgeBase" in C.__doc__


def test_the_contract_imports_without_a_database_driver():
    code = ("import sys; sys.modules['psycopg'] = None; sys.modules['psycopg_pool'] = None\n"
            "import kb_core.connectors, kb_core.connectors.base, kb_core.connectors.identity, "
            "kb_core.connectors.record\nprint('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
