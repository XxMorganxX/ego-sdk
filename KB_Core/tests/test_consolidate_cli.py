"""CLI smoke: preview needs no inference and writes nothing; --list prints the layer."""
import sys

from tests.conftest import TEST_DATABASE_URL


def test_cli_preview_runs_without_inference(kb, pool, monkeypatch, capsys):
    from tests.test_consolidate import _seed_two_projects
    _seed_two_projects(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label"])
    from kb_core.consolidate_cli import main
    main()
    out = capsys.readouterr().out
    assert "2 communities" in out and "Preview only" in out
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) AS n FROM concepts").fetchone()["n"] == 0


def test_cli_apply_then_list(kb, monkeypatch, capsys):
    from tests.test_consolidate import _seed_two_projects
    _seed_two_projects(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    from kb_core.consolidate_cli import main
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label", "--apply"])
    main()
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--list"])
    main()
    out = capsys.readouterr().out
    assert "applied run" in out and "5 members" in out


def test_cli_list_runs_without_the_clustering_packages(kb, monkeypatch, capsys):
    """--list reads the layer a pass stored and runs none, so an install without the
    graph extra can still print it; a pass in that install stops with the one line."""
    import pytest

    from kb_core import extras
    from kb_core.consolidate_cli import main
    from tests.test_consolidate import _seed_two_projects
    _seed_two_projects(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label", "--apply"])
    main()
    capsys.readouterr()

    # As where the packages are not installed: neither can be found.
    monkeypatch.setitem(sys.modules, "igraph", None)
    monkeypatch.setitem(sys.modules, "leidenalg", None)
    assert extras.missing("graph") == ["igraph", "leidenalg"]
    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--list"])
    main()
    assert "5 members" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--no-label"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == extras.message("graph", "kb-consolidate")


def test_cli_default_uses_split_label_and_embedding_clients(kb, monkeypatch, capsys):
    from tests.test_consolidate import EmbeddingOnlyClient, LabelOnlyClient, _seed_two_projects
    _seed_two_projects(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(sys, "argv", ["kb-consolidate"])
    import kb_core.consolidate_cli as cli
    label_client = LabelOnlyClient()
    embedding_client = EmbeddingOnlyClient()
    monkeypatch.setattr(
        cli, "build_consolidation_clients",
        lambda env, kb=None, writes=True: (label_client, embedding_client))

    cli.main()

    assert label_client.completions == 2
    assert len(embedding_client.texts) == 2
    assert "Preview only" in capsys.readouterr().out


def test_cli_hub_share_non_positive_maps_to_none(kb, monkeypatch, capsys):
    from tests.test_consolidate import _seed_two_projects
    _seed_two_projects(kb)
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    monkeypatch.setattr(sys, "argv",
                        ["kb-consolidate", "--no-label", "--hub-share", "0"])
    import kb_core.consolidate_cli as cli
    seen = {}

    def fake_run_once(got_kb, got_label, **kwargs):
        seen["hub_share"] = kwargs["hub_share"]
        return {"vertices": 0, "edges": 0, "communities": 0, "kept": 0,
                "discarded": 0, "hub_dropped": 0, "preview": [], "retire": []}

    monkeypatch.setattr(cli, "run_once", fake_run_once)
    cli.main()

    assert seen["hub_share"] is None


def test_cli_preview_never_records_the_databases_embedder(kb, monkeypatch, capsys):
    """A preview stores nothing, so the embedder it embeds its labels with is a read-path
    one: it is compared with the database's record and neither writes nor adopts it. The
    same command with --apply is a writer, and adopts the vectors the database held."""
    import kb_core.consolidate_cli as cli
    from kb_core.consolidate import build_consolidation_clients as real
    from kb_core.embedding import QUERY_INSTRUCTION, EmbeddingIdentity
    from tests.fake_embeddings import fake_embeddings
    from tests.test_consolidate import LabelOnlyClient, _seed_two_projects

    _seed_two_projects(kb)                       # vectors stored, no embedder recorded
    monkeypatch.setenv("KB_DATABASE_URL", TEST_DATABASE_URL)
    with fake_embeddings(model="example-local-embed") as server:
        def clients(env, **kw):
            # The real factory builds the embedder, against the loopback fake; only the
            # label model is a stand-in.
            _label, embedder = real({"KB_INFERENCE_URL": server.url}, **kw)
            return LabelOnlyClient(), embedder

        monkeypatch.setattr(cli, "build_consolidation_clients", clients)
        monkeypatch.setattr(sys, "argv", ["kb-consolidate"])
        cli.main()
        out, err = capsys.readouterr()
        assert "Preview only" in out and "adopted" not in err
        assert [r["path"] for r in server.requests] == ["/embed"]    # the labels were embedded
        assert kb.embedding_identity() is None

        monkeypatch.setattr(sys, "argv", ["kb-consolidate", "--apply"])
        cli.main()
        assert capsys.readouterr().err.count("adopted") == 1
    assert kb.embedding_identity() == EmbeddingIdentity(
        "local", "example-local-embed", 1024, QUERY_INSTRUCTION)
