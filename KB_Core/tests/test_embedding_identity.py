"""The embedder a database records: which one made its vectors, who may write that down,
and what happens to an embedder that is not the one written down.

Vectors from two embedders cannot be compared, so a database holds the vectors of one. The
record is one row. A write path creates it, a read path only compares against it, and it is
never replaced. Every vector here is invented, and no embedder is called: these tests hand
`KnowledgeBase` an identity and read back its answer.
"""
import dataclasses
import threading

import psycopg
import pytest

from kb_core.domain import NodeRecord
from kb_core.embedding import QUERY_INSTRUCTION, EmbeddingIdentity, embedding_refusal
from kb_core.ingest.inference import EmbedderConfigError, EmbeddingIdentityMismatch
from kb_core.knowledge_base import KnowledgeBase
from kb_core.registry import default_registry
from tests.embed_db import migrated_kb, scratch_engine_database
from tests.legacy_policy import LEGACY_POLICY

A = EmbeddingIdentity("openai-compatible", "example-embed", 1024, "")
B = dataclasses.replace(A, model="example-embed-b")
L = EmbeddingIdentity("local", "example-local-embed", 1024, QUERY_INSTRUCTION)

UNSUPPORTED = "is not supported: restore the previous setting or start a new database"
# The engine logs the notice and the refusal; a command writes them to stderr.
LOGGER = "kb_core.knowledge_base"
VECTOR = [0.0] * 1024


def _vectors_from_before_the_record(kb):
    """One note with a stored vector and no record of what made it: a database as it
    stands after an upgrade, before anything has embedded again."""
    node = kb.upsert(NodeRecord(source="agent", external_id="n1", type="note",
                                content="tide tables", slug="n1", title="T"))
    kb.set_embedding(node.id, VECTOR, embedded_hash="h")


def _an_entity_vector(kb):
    entity = kb.upsert_entity("Acme")
    kb.clear_embed_dirty(entity.node.id, vector=VECTOR, text_hash="h")


def _a_concept_vector(kb):
    run = kb.begin_concept_run({})
    kb.apply_concept_run(run, [
        {"key": "tides", "prev_id": None, "parent_key": None, "level": 0,
         "name": "tides", "kind": "topic", "description": None,
         "embedding": VECTOR, "members": []}], [])
    kb.finish_concept_run(run, status="done", stats={})


def test_no_row_reads_none(kb):
    assert kb.embedding_identity() is None


def test_a_reader_never_writes(kb):
    kb.check_embedding_identity(A, record=False)
    kb.check_embedding_identity(B, record=False)       # nothing stored, so nothing to disagree with
    assert kb.embedding_identity() is None


def test_a_writer_records_a_fresh_database_once(kb, engine_log):
    kb.check_embedding_identity(A, record=True)
    kb.check_embedding_identity(A, record=True)
    assert kb.embedding_identity() == A
    [(level, message)] = engine_log(LOGGER)
    assert level == "INFO"
    assert message.startswith("[kb] embedding: recorded this database's embedder as ")
    assert "adopted" not in message


def test_an_empty_database_records_a_remote_embedder_as_not_adopted(kb, pool):
    kb.check_embedding_identity(A, record=True)
    with pool.connection() as conn:
        assert conn.execute("SELECT adopted FROM embedding_identity").fetchone()["adopted"] is False


def test_a_populated_database_is_adopted_by_the_local_embedder_with_one_line(
        kb, pool, engine_log):
    _vectors_from_before_the_record(kb)
    kb.check_embedding_identity(L, record=False)       # a reader passes and writes nothing
    assert kb.embedding_identity() is None
    kb.check_embedding_identity(L, record=True)
    kb.check_embedding_identity(L, record=True)
    assert kb.embedding_identity() == L
    with pool.connection() as conn:
        assert conn.execute("SELECT adopted FROM embedding_identity").fetchone()["adopted"] is True
    [(level, message)] = engine_log(LOGGER)
    assert level == "INFO"
    assert message.startswith("[kb] embedding: this database already held vectors and no "
                              "embedder record; adopted them as ")


def test_a_populated_unrecorded_database_refuses_a_remote_embedder(kb, engine_log):
    _vectors_from_before_the_record(kb)
    for record in (True, False, True):                 # writer and reader alike
        with pytest.raises(EmbeddingIdentityMismatch) as caught:
            kb.check_embedding_identity(A, record=record)
    text = str(caught.value)
    assert "local embedder" in text and "example-embed" in text
    assert UNSUPPORTED in text
    assert kb.embedding_identity() is None             # the old vectors were not relabelled
    assert engine_log(LOGGER) == [("ERROR", f"[kb] embedding: {text}")]
    kb.check_embedding_identity(L, record=True)        # the previous setting still adopts
    assert kb.embedding_identity() == L


@pytest.mark.parametrize("store", [_an_entity_vector, _a_concept_vector],
                         ids=["entity", "concept"])
def test_entity_and_concept_vectors_count_as_populated(kb, store):
    store(kb)
    with pytest.raises(EmbeddingIdentityMismatch):
        kb.check_embedding_identity(A, record=True)
    assert kb.embedding_identity() is None
    kb.check_embedding_identity(L, record=True)
    assert kb.embedding_identity() == L


def test_a_mismatch_raises_every_time_and_is_reported_once(kb, caplog, engine_log):
    kb.check_embedding_identity(A, record=True)
    caplog.clear()
    for record in (True, False, True):
        with pytest.raises(EmbeddingIdentityMismatch) as caught:
            kb.check_embedding_identity(B, record=record)
    text = str(caught.value)
    assert "example-embed" in text and "example-embed-b" in text
    assert UNSUPPORTED in text
    assert kb.embedding_identity() == A                # the stored row is never replaced
    assert engine_log(LOGGER) == [("ERROR", f"[kb] embedding: {text}")]


def test_a_mismatch_is_a_setting_error_not_a_bad_document(kb):
    """Callers skip the vector on this class and never mark the note failed, so the
    refusal must stay under the one base they catch."""
    kb.check_embedding_identity(A, record=True)
    with pytest.raises(EmbedderConfigError):
        kb.check_embedding_identity(B, record=True)


@pytest.mark.parametrize("change", [
    {"provider": "local"},
    {"model": "example-embed-b"},
    {"dimensions": 768},
    {"query_instruction": "query: {q}"},
], ids=lambda change: next(iter(change)))
def test_any_differing_field_is_a_mismatch(kb, change):
    kb.check_embedding_identity(A, record=True)
    with pytest.raises(EmbeddingIdentityMismatch) as caught:
        kb.check_embedding_identity(dataclasses.replace(A, **change), record=True)
    # The instruction is not part of the `provider:model (n dimensions)` both halves of the
    # message print, so a change to it alone has to be named or the two halves read alike.
    assert ("query instruction" in str(caught.value)) == ("query_instruction" in change)
    assert kb.embedding_identity() == A


def test_a_reader_compares_once_a_writer_has_recorded(kb, pool):
    reader = KnowledgeBase(pool, default_registry(), policy=LEGACY_POLICY)
    reader.check_embedding_identity(B, record=False)   # no row yet: passes, and is not remembered
    kb.check_embedding_identity(A, record=True)
    with pytest.raises(EmbeddingIdentityMismatch):
        reader.check_embedding_identity(B, record=False)
    reader.check_embedding_identity(A, record=False)


def test_a_record_that_lands_between_the_two_reads_is_not_taken_for_old_local_vectors(
        kb, pool, monkeypatch):
    """The record and the vectors are read in two statements, each with its own snapshot.
    A writer of the same remote embedder can commit both the record and its first vector
    in between, so the second statement finds vectors the first found no record for. Those
    vectors are not the local model's from before embedders were recorded: the record is
    read again, and it answers the caller."""
    kb.check_embedding_identity(A, record=True)
    _vectors_from_before_the_record(kb)                # A's first vector, under A's record
    reader = KnowledgeBase(pool, default_registry(), policy=LEGACY_POLICY)
    reads = []

    def stale_first_read(conn):
        # The first read stands for the snapshot taken before the writer committed.
        reads.append(conn)
        return None if len(reads) == 1 else KnowledgeBase._read_embedding_identity(conn)

    monkeypatch.setattr(reader, "_read_embedding_identity", stale_first_read)
    reader.check_embedding_identity(A, record=False)
    assert reader._embedding_verdicts == {A: None}
    with pytest.raises(EmbeddingIdentityMismatch):     # a re-read still compares as usual
        reader.check_embedding_identity(B, record=False)


def test_two_first_writers_leave_one_row(pool, kb):
    other = KnowledgeBase(pool, default_registry(), policy=LEGACY_POLICY)
    gate, outcomes = threading.Barrier(2), {}

    def write(name, base, identity):
        gate.wait()
        try:
            base.check_embedding_identity(identity, record=True)
            outcomes[name] = "recorded"
        except EmbeddingIdentityMismatch:
            outcomes[name] = "refused"

    threads = [threading.Thread(target=write, args=args)
               for args in (("a", kb, A), ("b", other, B))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes.values()) == ["recorded", "refused"]
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM embedding_identity").fetchone()["n"] == 1
    winner = A if outcomes["a"] == "recorded" else B
    assert kb.embedding_identity() == winner


def test_the_table_holds_at_most_one_row(kb, pool):
    insert = ("INSERT INTO embedding_identity (singleton, provider, model, dimensions, "
              "query_instruction) VALUES (%s, 'local', 'example-local-embed', 1024, '')")
    with pool.connection() as conn:
        conn.execute(insert, (True,))
    with pytest.raises(psycopg.errors.UniqueViolation):
        with pool.connection() as conn:
            conn.execute(insert, (True,))
    with pytest.raises(psycopg.errors.CheckViolation):
        with pool.connection() as conn:
            conn.execute(insert, (False,))


def test_the_verdict_belongs_to_the_database(kb):
    with scratch_engine_database("verdict") as url, migrated_kb(url) as (other, _pool):
        kb.check_embedding_identity(A, record=True)
        other.check_embedding_identity(B, record=True)
        kb.check_embedding_identity(A, record=False)
        with pytest.raises(EmbeddingIdentityMismatch):
            other.check_embedding_identity(A, record=False)
        kb.check_embedding_identity(A, record=False)   # the other database's refusal did not travel
        assert (kb.embedding_identity(), other.embedding_identity()) == (A, B)


def test_the_table_lands_in_the_engine_schema(schema_db):
    with schema_db.pool.connection() as conn:
        rows = conn.execute("SELECT schemaname FROM pg_tables "
                            "WHERE tablename = 'embedding_identity'").fetchall()
        # That database is shared by the session: start from no record whatever ran before.
        conn.execute("DELETE FROM embedding_identity")
    assert [row["schemaname"] for row in rows] == ["kb"]
    base = KnowledgeBase(schema_db.pool, default_registry(), policy=LEGACY_POLICY, schema="kb")
    try:
        # The local identity, which is accepted whether or not another test of the session
        # left a vector behind in that database.
        base.check_embedding_identity(L, record=True)
        assert base.embedding_identity() == L
    finally:
        with schema_db.pool.connection() as conn:
            conn.execute("DELETE FROM embedding_identity")


def test_the_record_and_its_comparison_need_no_knowledge_base_and_write_nothing(kb, pool):
    """What `kb doctor` asks: the record and whether vectors are stored, on a connection
    that may only read, and the refusal in the very words the check raises."""
    def record():
        with pool.connection() as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            return KnowledgeBase.embedding_record(conn)

    def raised(identity):
        with pytest.raises(EmbeddingIdentityMismatch) as caught:
            kb.check_embedding_identity(identity, record=False)
        return str(caught.value)

    assert record() == (None, False)
    assert embedding_refusal(A, None, held=False) is None

    _vectors_from_before_the_record(kb)
    assert record() == (None, True)
    assert embedding_refusal(L, None, held=True) is None       # the local model's own
    assert embedding_refusal(A, None, held=True) == raised(A)

    kb.check_embedding_identity(L, record=True)
    assert record() == (L, True)
    assert embedding_refusal(L, L, held=True) is None
    assert embedding_refusal(B, L, held=True) == raised(B)
