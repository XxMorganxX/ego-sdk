import os

import pytest

from kb_core.cli import main


def _db_url():
    return os.environ.get("KB_TEST_DATABASE_URL", "postgresql://kb_test:kb_test@localhost:5433/kb_mcp_test")


def test_cli_syncs_vault(tmp_path, kb, capsys):
    vault = tmp_path / "v"
    vault.mkdir()
    (vault / "note.md").write_text("hello world", encoding="utf-8")
    rc = main(["--vault", str(vault), "--database-url", _db_url()])
    assert rc == 0
    assert "upserted=1" in capsys.readouterr().out
    assert kb.get_by_path("Obsidian.note") is not None   # default "Obsidian" source layer


def _vault(tmp_path):
    vault = tmp_path / "v"
    vault.mkdir()
    (vault / "note.md").write_text("hello world", encoding="utf-8")
    return vault


@pytest.fixture
def bare(tmp_path, monkeypatch):
    """An empty working directory and none of the legacy source variables: the command
    sees only what the test gives it. The suite runs from the package directory, which
    has a `sources.toml` of its own."""
    monkeypatch.chdir(tmp_path)
    for name in ("KB_OBSIDIAN_VAULT", "KB_OBSIDIAN_LAYER", "KB_OBSIDIAN_STAMP",
                 "KB_SOURCES_CONFIG"):
        monkeypatch.delenv(name, raising=False)


def test_cli_without_a_sources_file_matches_the_old_defaults(tmp_path, kb, monkeypatch, bare):
    """What kb-mcp-sync did before it read the source list: layer and stamp from the two
    variables, pruning on, and the note queued for enrichment."""
    vault = _vault(tmp_path)
    monkeypatch.setenv("KB_OBSIDIAN_LAYER", "Journal")
    monkeypatch.setenv("KB_OBSIDIAN_STAMP", "0")
    assert main(["--vault", str(vault), "--database-url", _db_url()]) == 0
    node = kb.get_by_path("Journal.note")
    assert node is not None and node.source == "obsidian"
    assert (vault / "note.md").read_text(encoding="utf-8") == "hello world"
    assert kb.has_pending_enrichment() is True
    (vault / "note.md").unlink()
    assert main(["--vault", str(vault), "--database-url", _db_url()]) == 0
    assert kb.get_by_path("Journal.note") is None                  # pruned, as before
    (vault / "again.md").write_text("back", encoding="utf-8")
    main(["--vault", str(vault), "--database-url", _db_url()])
    (vault / "again.md").unlink()
    assert main(["--vault", str(vault), "--database-url", _db_url(), "--no-prune"]) == 0
    assert kb.get_by_path("Journal.again") is not None


def test_cli_honours_a_sources_file_it_can_see(tmp_path, kb, capsys, monkeypatch, bare):
    vault = _vault(tmp_path)
    monkeypatch.setenv("KB_OBSIDIAN_LAYER", "Ignored")             # the file's key wins
    (tmp_path / "sources.toml").write_text(
        '[obsidian]\nlayer = "Journal"\nstamp = false\nis_enrichable = false\n')
    assert main(["--vault", str(vault), "--database-url", _db_url()]) == 0
    assert kb.get_by_path("Journal.note") is not None and kb.get_by_path("Ignored.note") is None
    assert (vault / "note.md").read_text(encoding="utf-8") == "hello world"
    assert kb.has_pending_enrichment() is False
    (tmp_path / "sources.toml").write_text("[obsidian]\nenabled = false\n")
    with pytest.raises(SystemExit) as stop:
        main(["--vault", str(vault), "--database-url", _db_url()])
    assert stop.value.code == 2 and "source not configured: 'obsidian'" in capsys.readouterr().err


def test_cli_refuses_a_push_source_and_an_unknown_name(tmp_path, kb, capsys, bare):
    (tmp_path / "sources.toml").write_text("[webhook]\nenabled = true\n")
    for name, text in (("webhook", "push source"), ("nope", "source not configured: 'nope'")):
        with pytest.raises(SystemExit) as stop:
            main(["--source", name, "--database-url", _db_url()])
        assert stop.value.code == 2 and text in capsys.readouterr().err


def test_cli_in_a_kb_toml_boot_syncs_the_declared_source_and_ignores_the_vault_variables(
        tmp_path, kb, capsys, monkeypatch, bare):
    """Under a kb.toml that declares the vault as the source `notes`, the command syncs
    that source as declared. The vault variables no longer make a second copy of every
    note under the name `obsidian`, and --vault is refused rather than ignored."""
    from kb_core import engine as E
    vault = _vault(tmp_path)
    config = tmp_path / "kb.toml"
    config.write_text(
        '[database]\nschema = "public"\n[[source]]\nname = "notes"\n'
        'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
        f'[source.options]\nvault = "{vault}"\nlayer = "Notes"\nstamp = false\n')
    monkeypatch.setenv("KB_CONFIG", str(config))
    monkeypatch.setenv("KB_OBSIDIAN_VAULT", str(vault))
    monkeypatch.setenv("KB_OBSIDIAN_LAYER", "Journal")
    monkeypatch.setenv("KB_OBSIDIAN_STAMP", "1")
    monkeypatch.setattr(E, "_REPORTED", set())      # a notice prints once per process

    assert main(["--source", "notes", "--database-url", _db_url()]) == 0

    node = kb.get_by_path("Notes.note")
    assert node is not None and node.source == "notes"
    assert kb.get_by_path("Journal.note") is None
    assert kb.external_ids_for_source("obsidian") == set()
    assert (vault / "note.md").read_text(encoding="utf-8") == "hello world"   # not stamped
    notice = capsys.readouterr().err
    assert notice.startswith("[kb] config: kb.toml declares [[source]] entries")
    assert "except by" not in notice and "sync_source" not in notice
    with pytest.raises(SystemExit):
        main(["--database-url", _db_url()])                       # no source named obsidian
    assert "source not configured: 'obsidian'" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--source", "notes", "--vault", str(vault), "--database-url", _db_url()])
    assert "--vault" in capsys.readouterr().err


def test_cli_refuses_every_source_while_one_connector_cannot_be_imported(
        tmp_path, kb, capsys, monkeypatch, bare):
    """A process builds all its enabled sources together, before it looks up the one it
    was asked for. So a `[[source]]` whose connector is not installed in this environment
    stops the command for the notes folder too, naming that setting, with nothing
    written; switching that source off here is what lets the others sync."""
    vault = _vault(tmp_path)
    config = tmp_path / "kb.toml"

    def declare(*, tickets_enabled):
        config.write_text(
            '[database]\nschema = "public"\n[[source]]\nname = "notes"\n'
            'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
            f'[source.options]\nvault = "{vault}"\nlayer = "Notes"\nstamp = false\n'
            '[[source]]\nname = "tickets"\n'
            'connector = "example_tickets_never_installed.adapter:TicketAdapter"\n'
            f'enabled = {tickets_enabled}\n')

    monkeypatch.setenv("KB_CONFIG", str(config))
    declare(tickets_enabled="true")
    with pytest.raises(SystemExit) as stop:
        main(["--source", "notes", "--database-url", _db_url()])
    err = capsys.readouterr().err
    assert stop.value.code == 2
    assert "source.tickets.connector: cannot import example_tickets_never_installed" in err
    assert kb.get_by_path("Notes.note") is None

    declare(tickets_enabled="false")
    assert main(["--source", "notes", "--database-url", _db_url()]) == 0
    assert kb.get_by_path("Notes.note").source == "notes"


def test_the_sync_command_names_the_program_it_was_given(capsys, monkeypatch, bare):
    """The `kb` command runs this one as `kb sync`, so a refusal is reported under the
    name its operator typed."""
    monkeypatch.delenv("KB_DATABASE_URL", raising=False)
    with pytest.raises(SystemExit) as stop:
        main(["--source", "nope"], prog="kb sync")
    assert stop.value.code == 2
    assert "kb sync: error:" in capsys.readouterr().err


def test_the_sync_command_prints_the_usage_it_was_given(capsys, monkeypatch, bare):
    """`kb sync` takes its source as an argument and has no `--vault` or `--database-url`.
    A refusal made here on its behalf shows that command line, not this command's, which
    would tell its operator to type options `kb sync` refuses. Without `usage` the line is
    this command's own, as before."""
    monkeypatch.delenv("KB_DATABASE_URL", raising=False)
    with pytest.raises(SystemExit) as stop:
        main(["--source", "nope"], prog="kb sync", usage="kb sync [--dry-run] SOURCE")
    assert stop.value.code == 2
    assert capsys.readouterr().err == (
        "usage: kb sync [--dry-run] SOURCE\n"
        "kb sync: error: source not configured: 'nope'\n")

    with pytest.raises(SystemExit):
        main(["--source", "nope"])
    err = capsys.readouterr().err
    assert err.startswith("usage: kb-mcp-sync [-h] [--source SOURCE] [--vault VAULT]")
    assert "kb-mcp-sync: error: source not configured: 'nope'" in err


def test_an_unknown_source_is_answered_with_the_names_that_are_configured(
        tmp_path, capsys, monkeypatch, bare):
    """A name the config does not declare is most often a slip for one it does. The
    refusal says which names it could have been: every enabled source, in the order the
    config declares them, a push source included (asking for that one is answered with
    what it is). A source that is switched off is not configured, so it is not offered.
    The refusal is made before the database is opened: the URL here answers nothing."""
    config = tmp_path / "kb.toml"
    config.write_text(
        '[database]\nschema = "public"\n'
        '[[source]]\nname = "tickets"\n'
        'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
        f'[source.options]\nvault = "{tmp_path}"\nlayer = "Tickets"\nstamp = false\n'
        '[[source]]\nname = "orders"\nconnector = "kb_core.connectors:RecordDecoder"\n'
        '[[source]]\nname = "invoices"\nconnector = "kb_core.connectors:RecordDecoder"\n'
        'enabled = false\n')
    monkeypatch.setenv("KB_CONFIG", str(config))
    absent = "postgresql://kb:kb@127.0.0.1:1/kb_cli_test_absent"

    for name in ("nope", "invoices"):
        with pytest.raises(SystemExit) as stop:
            main(["--source", name, "--database-url", absent], prog="kb sync",
                 usage="kb sync SOURCE")
        assert stop.value.code == 2
        assert capsys.readouterr().err == (
            "usage: kb sync SOURCE\n"
            f"kb sync: error: source not configured: {name!r} "
            "(configured sources: tickets, orders)\n")


def test_cli_errors_without_vault(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        main(["--database-url", _db_url()])


def _refused_preference_config(tmp_path):
    """A kb.toml that declares the notes folder and a preference with nowhere to render:
    its own enrichment file writes the extraction pass's system prompt inline, so the
    emphasis marker the preference renders in is not there."""
    vault = _vault(tmp_path)
    (tmp_path / "enrichment.toml").write_text(
        '[[pass]]\nname = "extract_entities"\nsystem = "Extract."\nuser = "{content}"\n',
        encoding="utf-8")
    config = tmp_path / "kb.toml"
    config.write_text(
        '[database]\nschema = "public"\n'
        f'[files]\nenrichment = "{tmp_path / "enrichment.toml"}"\n'
        '[[source]]\nname = "notes"\n'
        'connector = "kb_connectors.obsidian:ObsidianAdapter"\n'
        f'[source.options]\nvault = "{vault}"\nlayer = "Notes"\nstamp = false\n'
        '[preferences.entities]\nprioritize = ["customer accounts"]\n', encoding="utf-8")
    return config


def test_a_refused_preference_is_one_line_and_exit_1_before_the_database_is_opened(
        tmp_path, capsys, monkeypatch, bare):
    """A preference the engine would refuse when it builds its `KnowledgeBase` is found
    before anything is opened or migrated, as `kb serve` and `kb config check` find it,
    and reported as one line under the command's name, with exit status 1. The URL here
    answers nothing, so a command that opened or migrated first would fail otherwise."""
    from kb_core import engine as E
    config = _refused_preference_config(tmp_path)
    monkeypatch.setenv("KB_CONFIG", str(config))
    monkeypatch.setattr(E, "_REPORTED", set())
    absent = "postgresql://kb:kb@127.0.0.1:1/kb_cli_test_absent"

    for prog in ("kb-mcp-sync", "kb sync"):
        assert main(["--source", "notes", "--database-url", absent], prog=prog) == 1
        err = capsys.readouterr().err
        lines = [line for line in err.splitlines() if not line.startswith("[kb] config:")]
        assert len(lines) == 1, err
        assert lines[0].startswith(f"{prog}: preferences.entities.prioritize")
        assert "nowhere to render" in lines[0] and str(config.resolve()) in lines[0]
        assert "Traceback" not in err


def test_with_no_preference_the_sync_reads_no_preference_file(
        tmp_path, kb, capsys, monkeypatch, bare):
    """An install that sets no preference never reaches the preference check: the sync
    runs and prints exactly what it printed before."""
    import kb_core.preferences as P

    def refuse(*args, **kwargs):
        raise AssertionError("the preference start-up path was run")

    monkeypatch.setattr(P, "apply_preferences", refuse)
    monkeypatch.setattr(P, "check_preferences", refuse)
    vault = _vault(tmp_path)
    assert main(["--vault", str(vault), "--database-url", _db_url()]) == 0
    captured = capsys.readouterr()
    assert captured.out == "[obsidian] upserted=1 deleted=0 errors=0\n"
