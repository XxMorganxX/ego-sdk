#!/usr/bin/env python
"""Manual smoke test: do entity nodes actually get embedded via the LIVE embedder?

Every automated test mocks the embed client, so this is the one check that exercises the
REAL path end to end:

    KB_Core  ->  the install's embedder (as shipped: KB_Inference POST /embed, qwen3-embedding)
             ->  a vector persisted in entities.embedding (pgvector, dim 1024)

Run it against a live stack — Postgres up (pgvector) AND KB_Inference serving /embed with the
embed model pulled (`ollama pull qwen3-embedding:0.6b`):

    KB_DATABASE_URL=postgres://…  KB_INFERENCE_URL=http://127.0.0.1:8000 \
        uv run python scripts/smoke_entity_embed.py

    # also run the scan + LLM judge (needs the chat model too):
    … uv run python scripts/smoke_entity_embed.py --full

Like the daemon, it applies any pending migrations, and like the daemon it applies none
under `[database] migrate = "manual"` in the kb.toml KB_CONFIG names: there a schema that
lacks a migration ends the test with the line that names what is missing. The database is
KB_DATABASE_URL, --database-url, or the one that kb.toml points at. It only RE-EMBEDS
existing entities (and, with --full, stages merge suggestions); it never deletes,
tombstones, or merges anything.

This is a WRITE path: the vectors it makes are stored. So its embedder is built the way the
daemons build theirs, by the engine's one factory, for the database it opens. That embedder
is the one `inference.toml [task.embed]` routes to (the local server at --inference-url
unless the routing file names a remote one), and it is checked against the embedder the
database records. An embedder that is not the database's own ends the test with the refusal
and writes nothing. The probe embed stores no vector, so it is made with a read-path
embedder and never records anything about the database.

Exit 0 = embeddings landed (or the embedder works and there are no entities yet).
Exit 1 = something is wrong: the embedder is unreachable or refused for this database, a
         dimension mismatch, or no vectors written.
"""

from __future__ import annotations

import argparse
import os
import sys

from kb_core import logs
from kb_core.config import database_url
from kb_core.engine import Engine, start_schema
from kb_core.entity_resolve import run_once
from kb_core.ingest.inference import HTTPInferenceClient

EXPECTED_DIM = 1024  # must match migration 0019's `embedding vector(1024)`


def _entity_embed_stats(pool) -> tuple[int, int, int]:
    """(total entities, entities with a non-null embedding, entities still embed_dirty)."""
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT count(*) AS total, "
            "count(*) FILTER (WHERE embedding IS NOT NULL) AS embedded, "
            "count(*) FILTER (WHERE embed_dirty) AS dirty FROM entities"
        ).fetchone()
    return row["total"], row["embedded"], row["dirty"]


def main(argv: "list[str] | None" = None) -> int:
    logs.configure_entry_point()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    ap.add_argument("--inference-url", default=os.environ.get("KB_INFERENCE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--batch", type=int, default=int(os.environ.get("KB_ENTITY_EMBED_BATCH", "32")))
    ap.add_argument("--full", action="store_true",
                    help="also run the near-neighbor scan + LLM judge (needs the chat model)")
    args = ap.parse_args(argv)
    if not args.database_url:
        # The kb.toml this process reads, when KB_CONFIG names one, says which variable
        # holds the URL.
        args.database_url, variable = database_url()
        if not args.database_url:
            print(f"ERROR: set {variable} (or pass --database-url)", file=sys.stderr)
            return 1

    # The engine's view of this process, with the local server where --inference-url says.
    engine = Engine.open(dsn=args.database_url,
                         env={**os.environ, "KB_INFERENCE_URL": args.inference_url})
    try:
        # Through the setting, as every daemon: applied under `auto`, and under `manual`
        # one line on stderr naming what the schema lacks, and exit status 1.
        start_schema(engine, "smoke-entity-embed")
        return _smoke(engine, args)
    finally:
        engine.close()


def _smoke(engine: Engine, args: argparse.Namespace) -> int:
    kb, pool = engine.kb, engine.pool
    # The local server's own client: its /health report, and the chat roles of --full.
    # Never used to embed. Every vector below comes from the engine's embedder.
    local = HTTPInferenceClient(args.inference_url)

    # 1) Prove the live embedder returns a vector, and report its dimension. Nothing is
    #    stored from this call, so it is a read-path embed: compared with the database's
    #    recorded embedder, and never recording one.
    probe = engine.embedder(writes=False)
    print(f"[smoke] probing the {probe.provider} embedder …")
    if probe.provider == "local":
        try:
            h = local.health()
            print(f"[smoke] inference health: ollama={h.get('ollama')} embedding={h.get('embedding')}")
        except Exception as exc:  # noqa: BLE001 - health is best-effort
            print(f"[smoke] WARNING: /health unreachable ({exc}); trying /embed anyway")
    try:
        vec = probe.embed(["smoke test: does the embedding API return a vector?"])[0]
    except Exception as exc:  # noqa: BLE001 - surface the transport error or the refusal plainly
        print(f"[smoke] FAIL: the embed call failed: {exc}", file=sys.stderr)
        return 1
    dim = len(vec)
    print(f"[smoke] the embedder returned a {dim}-dim vector ✓")
    if dim != EXPECTED_DIM:
        print(f"[smoke] FAIL: dim {dim} != migration's vector({EXPECTED_DIM}); reembed cannot store these. "
              "Align OLLAMA_EMBED_DIMENSIONS (KB_Inference) or the migration's column dimension.",
              file=sys.stderr)
        return 1

    # 2) Re-embed the real entity set through the same path and confirm vectors land in the DB.
    total, embedded_before, dirty_before = _entity_embed_stats(pool)
    print(f"[smoke] entities before: total={total} embedded={embedded_before} dirty={dirty_before}")
    if total == 0:
        print("[smoke] PASS: the embedder works; the KB has no entities yet, so nothing to embed.")
        return 0

    # These vectors are stored, so this is the write-path embedder: the same one the
    # entity-resolve daemon holds, checked against this database's record on every call.
    embedder = engine.embedder()
    if args.full:
        print(f"[smoke] running full run_once (reembed + scan + judge), batch={args.batch} …")
        print(f"[smoke] run_once: {run_once(kb, local, embed_client=embedder, batch=args.batch)}")
    else:
        n = kb.reembed_dirty_entities(embedder, batch=args.batch)
        print(f"[smoke] reembed_dirty_entities: {n} entit(y/ies) processed")

    total, embedded_after, dirty_after = _entity_embed_stats(pool)
    print(f"[smoke] entities after:  total={total} embedded={embedded_after} dirty={dirty_after}")

    # Sample one stored vector to confirm the real dimension persisted in pgvector. The
    # width is asked of the database: it is the stored value that is being checked, not
    # what a driver makes of it.
    sample_dim = None
    with pool.connection() as conn:
        sample = conn.execute(
            "SELECT canonical_name, vector_dims(embedding) AS dim FROM entities "
            "WHERE embedding IS NOT NULL ORDER BY canonical_name LIMIT 1").fetchone()
    if sample is not None:
        sample_dim = sample["dim"]
        print(f"[smoke] sample stored embedding: '{sample['canonical_name']}' -> {sample_dim}-dim ✓")

    ok = embedded_after > 0 and sample_dim == EXPECTED_DIM
    print(f"[smoke] {'PASS' if ok else 'FAIL'}: {embedded_after}/{total} entities embedded, "
          f"stored dim={sample_dim}, dirty remaining={dirty_after}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
