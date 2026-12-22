"""`kb-embed-backfill` — embed every node that has no vector yet (one-shot).

The ingest/recrawl daemons only embed nodes they claim through their normal paths, so a
node that was skipped, or a corpus that predates the embedding feature, would never get a
vector. This drains `embedding IS NULL` in batches through the same EmbeddingEnricher the
daemons use. It fills missing vectors and never replaces one (`--stale`, below, is the
exception). Operates on an already-migrated DB; does not start any daemon. It applies no
migration itself, so on a database whose migrations are behind this code (the code was
updated and no service has started since) it stops and says so, having stored nothing: the
embedding forms when the table that records the database's embedder is missing,
`--queue-agent-notes` when the migration that revives the agent notes the triage gate
retired has not been applied.

With no flag, "every node" is meant literally: folders, entity nodes, the notes of a
source with `is_enrichable = false` and the memories an agent wrote through the MCP
server (`add_memory`, source `agent`) that were stored before agent notes were queued and
not edited since have no vector either, the daemons never give them one, and this embeds
them all. A note an agent writes or edits now is queued by the write itself and embedded
by the ingest daemon. Their vectors are then read by
every query over `nodes.embedding` that does not filter by type (the memory-vote rung of
`KnowledgeBase.find_entities` is one, where they take slots that notes would have had),
and with a remote embedder their text is sent to the provider.

`--enriched-only` is the recovery after a refused embedder. It takes every note that
finished enrichment without a vector. That is what a refusal leaves behind, and it is
also every note enriched while the embedding switch was off (`[embedding] enabled =
false`, `KB_EMBED_ENABLED=0`): on an install that keeps the switch off, the whole
enriched corpus, sent to the provider when the embedder is remote. Neither form replaces
a vector: a note that already had one and was edited while the embedder was refused
keeps its previous vector until re-analysis next visits it, or until `--stale` is run.

`--stale` is the recovery for vectors made from older text. It walks every node that
already has a vector through the embedding enricher's own content-hash check and embeds
again only the ones whose text has moved since: a note edited while the embedder was
refused, or while the embedding switch was off. It is the one form that replaces a
vector, it sends the new text of each such node to the provider when the embedder is
remote, and it cannot be combined with `--enriched-only`.

`--queue-agent-notes` embeds nothing. It queues the stored notes an agent wrote (source
`agent`) for the enrichment lane, and the ingest daemon embeds and analyses each one from
there as it does a new agent note: the calls a new note costs, per note, under the
install's own `[enrichment]` settings (with the LLM passes off, a vector and no enrichment
pass). It leaves two kinds of note (see `KnowledgeBase.queue_agent_notes`): the ones
already queued, and the ones whose latest completion, written with the lane's latest
settle of their current text since agent notes stopped going through the triage gate,
records the passes it asked a model (or a pass whose reply could not be used). A note the
lane settled without asking any model (no enricher, or the LLM passes off) is queued, also
one analysed earlier and edited while no pass ran, and one analysed earlier and completed
again on the same text with no pass (queued without an edit, by a class block, a class
merge, an exclusion change or this flag, while the passes were off), so the flag is also
how such notes get class discovery and classification once the passes are on. That holds
when re-analysis reached the note first: it runs only extraction and the document kind,
and the cursors it stamps are not what the flag reads. A note the lane completed before
the completion named its passes is queued once. Running it a second time therefore queues
nothing the first run had analysed; while the passes stay off it queues the notes settled
without a pass again, which costs no model or embed call (their vectors are current). It
is meant to be run once, after updating, by an operator who wants the agent notes stored
before agent notes were queued treated like new ones, and again after turning the passes
on; without it they wait until they are edited. After updating, it is run once the
services have been restarted on the new version: their start applies migration
`0064_revive_gated_agent_notes`, which revives the agent notes the triage gate retired,
and recognises one the gate retired in re-analysis only while it is still at `done`. A
note queued first would stay retired, and the migration runs once, so on a database that
has not applied it the flag refuses, queues nothing and exits non-zero. It builds no
router and no embedder, so it reads no routing file, and it cannot be combined with
`--stale` or `--enriched-only`.

It embeds with the embedder `inference.toml [task.embed]` routes to (as shipped, the local
server at KB_INFERENCE_URL, default http://127.0.0.1:8001). Errors propagate (a one-shot
should fail loudly), and that includes an embedder that is not the one the database
records: where a daemon skips the vector and carries on, this stops with the error,
because the nodes it skipped would be the next batch it was handed.
"""

import argparse
import os
import sys

import psycopg

from kb_core import logs
from kb_core.config import config_path, database_url, load_config
from kb_core.db import MigrationsPending, applied_versions
from kb_core.engine import engine_env, require_migrated, open_or_exit
from kb_core.inference_routing import InferenceRouter, RoutingError
from kb_core.ingest.embedding import EmbeddingEnricher


def backfill(kb, enricher, *, batch: int = 100, on_progress=None,
             enriched_only: bool = False) -> int:
    """Embed unembedded nodes in batches until none remain. Returns the count embedded.

    `enriched_only` narrows "unembedded nodes" to the ones that finished enrichment
    without a vector (see `KnowledgeBase.unembedded_nodes`); every other node without a
    vector is left exactly as it is.
    """
    total = 0
    while True:
        nodes = kb.unembedded_nodes(limit=batch, enriched_only=enriched_only)
        if not nodes:
            break
        for node in nodes:
            enricher.enrich(node, kb)
            total += 1
        if on_progress:
            on_progress(total)
    return total


def stale_backfill(kb, enricher, *, batch: int = 100, on_progress=None) -> tuple[int, int]:
    """Walk every node that has a vector, a page of `batch` at a time, and embed again
    the ones whose vector was made from older text, as `enricher`'s own content-hash
    check judges it. Returns `(checked, re_embedded)`. A node with no vector is left as
    it is; the other modes fill those."""
    checked = re_embedded = 0
    after = None
    while True:
        nodes = kb.embedded_nodes(limit=batch, after=after)
        if not nodes:
            break
        for node in nodes:
            checked += 1
            if not enricher.is_current(node, kb):
                enricher.enrich(node, kb)
                re_embedded += 1
        after = nodes[-1].id
        if on_progress:
            on_progress(checked, re_embedded)
    return checked, re_embedded


def queue_agent_notes(kb) -> int:
    """Queue the stored notes an agent wrote for a full enrichment, except the ones
    already queued and the ones whose latest completion records a model call for their
    current text without the triage gate, and return how many were queued. Leaving those
    out is what makes a second run cost nothing for the notes the first one had analysed.
    The ingest daemon's enrichment lane does the rest; nothing is embedded or analysed
    here. Call it only on a database that has applied the revival migration
    (`0064_revive_gated_agent_notes`); the command's `main` checks this
    (`revival_applied`)."""
    return kb.queue_agent_notes()


# The migration that revives the agent notes the triage gate retired. It recognises a note
# the gate retired in re-analysis only while that note is still at `done`, and it runs once
# per database, so the flag must not queue (`pending`) such a note before it has run.
REVIVAL_MIGRATION = "0064_revive_gated_agent_notes"


def revival_applied(engine) -> bool:
    """Whether `engine`'s database has recorded `REVIVAL_MIGRATION`. Read from the
    engine's own version table, in its schema; nothing is written."""
    with engine.pool.connection() as conn:
        return REVIVAL_MIGRATION in applied_versions(conn, engine.schema)


def _stale_under_manual(engine) -> bool:
    """Whether this install applies its migrations by hand (`[database] migrate =
    "manual"`) and its schema lacks one; then the one line naming what is missing has been
    printed and the engine is closed. Under `auto`, and with no `kb.toml` named, nothing
    is read and the answer is False: the command goes on exactly as before, and still
    never migrates."""
    try:
        require_migrated(engine)
    except MigrationsPending as exc:
        print(f"kb-embed-backfill: {exc}", file=sys.stderr, flush=True)
        return True
    return False


def main(argv: "list[str] | None" = None) -> int:
    logs.configure_entry_point()
    p = argparse.ArgumentParser(
        prog="kb-embed-backfill",
        description="Embed every node that has no vector yet (one-shot). With no flag "
                    "that includes folders, entity nodes, the notes of a source that is "
                    "never enriched and the memories written through add_memory "
                    "before agent notes were queued and not edited since; "
                    "--enriched-only leaves those alone. Neither replaces a vector; "
                    "--stale embeds again only the vectors made from older text.")
    p.add_argument("--database-url", default=os.environ.get("KB_DATABASE_URL"))
    p.add_argument("--batch", type=int, default=100, help="nodes per claim/embed loop")
    p.add_argument("--enriched-only", action="store_true",
                   help="embed only the notes that finished enrichment without a vector: "
                        "the recovery after a refused embedder. That includes every note "
                        "enriched while the embedding switch was off ([embedding] enabled "
                        "= false, KB_EMBED_ENABLED=0)")
    p.add_argument("--stale", action="store_true",
                   help="embed again every node whose vector was made from older text, "
                        "such as a note edited while the embedder was refused (it keeps "
                        "its previous vector otherwise); fills no missing vector")
    p.add_argument("--queue-agent-notes", action="store_true",
                   help="embed nothing; queue the stored notes with source agent for the "
                        "enrichment lane, which embeds and analyses each one as it does a "
                        "new agent note, at the calls a new note costs, per note, under "
                        "this install's own settings. Notes already queued, and notes whose "
                        "latest completion by the enrichment lane records a model call "
                        "for their current text without the triage gate, are left as they "
                        "are, so a second run queues none of what the first one had "
                        "analysed. A note the lane last settled without asking any model "
                        "(no passes), also one analysed before and edited or queued again "
                        "meanwhile, is queued, even after re-analysis has run its "
                        "extraction and document kind, at no model cost while the passes "
                        "stay off. Run it once after updating if the stored agent notes "
                        "should be treated like new ones, and after turning the passes "
                        "on; otherwise they wait until they are edited. After updating, "
                        "run it once the services have been restarted on the new "
                        "version: it refuses, queuing nothing, on a database that has not "
                        "yet applied the migration that revives the agent notes the "
                        "triage gate retired")
    args = p.parse_args(argv)
    if args.queue_agent_notes and (args.stale or args.enriched_only):
        print("kb-embed-backfill: --queue-agent-notes cannot be combined with --stale or "
              "--enriched-only: it embeds nothing and hands the notes to the ingest "
              "daemon; run them one after the other", file=sys.stderr)
        return 2
    if args.stale and args.enriched_only:
        print("kb-embed-backfill: --stale cannot be combined with --enriched-only: --stale "
              "replaces vectors made from older text, --enriched-only fills missing ones; "
              "run them one after the other", file=sys.stderr)
        return 2
    if not args.database_url:
        # No URL on the command line and no KB_DATABASE_URL: the kb.toml this process
        # reads, when KB_CONFIG names one, says which variable holds it.
        args.database_url, variable = database_url()
        if not args.database_url:
            p.error(f"provide --database-url or set {variable}")

    env = os.environ
    loaded = load_config(env=env) if config_path(env) is not None else None
    if args.queue_agent_notes:
        # Nothing is embedded here, so no router is built and no routing file or embed
        # key is read: the ingest daemon, which embeds the queued notes, checks its own.
        engine = open_or_exit("kb-embed-backfill", loaded, dsn=args.database_url)  # no migrate, as below
        try:
            if _stale_under_manual(engine):
                return 1
            if not revival_applied(engine):
                print(f"kb-embed-backfill: this database has not applied migration "
                      f"{REVIVAL_MIGRATION}, which revives the agent notes the triage gate "
                      "retired, and such a note queued before it runs would stay retired. Start "
                      "(or restart) the KB services on this version, which applies it, then "
                      "run --queue-agent-notes again. Nothing was queued.", file=sys.stderr)
                return 1
            n = queue_agent_notes(engine.kb)
        finally:
            engine.close()
        print(f"[embed-backfill] queued {n} agent note(s) for enrichment; the ingest "
              "daemon embeds and analyses them from here.")
        return 0

    # A router is built before the pool opens, so a routing mistake stops the command with
    # nothing connected. It is routed by the engine's view of the environment: where a
    # kb.toml relocates the routing file, that file decides, as it does for the daemons.
    # With no kb.toml named nothing is read here and the view is the process environment.
    # A remote embedder's api_key reference is resolved here too, so an unset key variable
    # also stops the command before the pool opens; otherwise it would first fail when the
    # engine builds its embedder, after connecting. Only the variable's presence is
    # examined (as `kb serve` does): no client is built outside the embedder factory.
    # This router is only that check and is dropped: the embedder comes from the engine
    # below, which reads the same file and binds the embedder to its database.
    view = env if loaded is None else engine_env(loaded.config, env)
    key = InferenceRouter(view).embedder_config.api_key
    if key is not None and not (key.resolve(view) or "").strip():
        raise RoutingError(
            f"[provider.openai-compatible] api_key: the environment variable "
            f"{key.env_name} is not set (it holds the key for the embedding endpoint; set "
            "it, or remove api_key if the endpoint needs none)")
    engine = open_or_exit("kb-embed-backfill", loaded, dsn=args.database_url)      # no migrate: an already-migrated DB
    try:
        if _stale_under_manual(engine):
            return 1
        kb = engine.kb
        # strict: a refused embedder ends the run instead of being skipped (see above).
        enricher = EmbeddingEnricher(engine.embedder(), strict=True)
        try:
            if args.stale:
                checked, n = stale_backfill(
                    kb, enricher, batch=args.batch,
                    on_progress=lambda c, r: print(
                        f"[embed-backfill] {c} checked, {r} re-embedded…", flush=True))
            else:
                n = backfill(kb, enricher, batch=args.batch, enriched_only=args.enriched_only,
                             on_progress=lambda t: print(f"[embed-backfill] {t} embedded…",
                                                         flush=True))
        except psycopg.errors.UndefinedTable as exc:
            # Every embed is checked against the embedder the database records, and that
            # record's table comes with a migration this command does not apply. Without
            # it the first check fails, before any vector is stored. Any other missing
            # table is not this command's to explain.
            if "embedding_identity" not in str(exc):
                raise
            raise SystemExit(
                "[embed-backfill] this database has no embedding_identity table: its "
                "migrations are behind this code. Start (or restart) any KB service, "
                "which applies them, then run kb-embed-backfill again. Nothing was "
                "stored.") from None
        if args.stale:
            print(f"[embed-backfill] done: {checked} node(s) with a vector checked, "
                  f"{n} re-embedded.")
        else:
            print(f"[embed-backfill] done: {n} node(s) embedded.")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
