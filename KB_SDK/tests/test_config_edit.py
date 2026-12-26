"""The edits `kb init --update` makes in a `kb.toml` a person wrote.

Each case gives the text before and after, byte for byte: what a person wrote around the
key is what these edits must not touch. The editor finds the line by parsing every
candidate, so the cases that matter are the files where the wrong line comes first.
"""
import tomllib

import pytest

from ego_os.config_edit import CannotEdit, append, set_key

_EMBED = ("embedding", "enabled")
_NOTES = '[[source]]\nname = "notes"\nenrich = false\n[source.options]\nvault = "/a"\n'
_TICKETS = '[[source]]\nname = "tickets"\nenrich = false\n[source.options]\nvault = "/t"\n'


@pytest.mark.parametrize("before, path, written, after", [
    pytest.param("[embedding]\nenabled = false   # off for now\n", _EMBED, "true",
                 "[embedding]\nenabled = true   # off for now\n", id="comment kept"),
    pytest.param("# top\r\n[embedding]\r\nenabled = false # x\r\n\r\n[mcp]\r\nport = 1\r\n",
                 _EMBED, "true",
                 "# top\r\n[embedding]\r\nenabled = true # x\r\n\r\n[mcp]\r\nport = 1\r\n",
                 id="crlf"),
    pytest.param("[embedding]\nenabled = false", _EMBED, "true",
                 "[embedding]\nenabled = true", id="no newline at the end"),
    pytest.param("[embedding]", _EMBED, "true", "[embedding]\nenabled = true\n",
                 id="a header is the last line"),
    pytest.param("[mcp]\r\nport = 1\r\n[embedding]", _EMBED, "true",
                 "[mcp]\r\nport = 1\r\n[embedding]\r\nenabled = true\r\n",
                 id="a header is the last line of a crlf file"),
    pytest.param("[database]\nmigrate = 'manual'\n[mcp]\n", ("database", "url"),
                 '{ env = "A" }', "[database]\nurl = { env = \"A\" }\nmigrate = 'manual'\n[mcp]\n",
                 id="key missing"),
    pytest.param("[database]\r\nmigrate = 'manual'\r\n", ("database", "url"), '{ env = "A" }',
                 "[database]\r\nurl = { env = \"A\" }\r\nmigrate = 'manual'\r\n",
                 id="key missing, crlf"),
    pytest.param("[mcp]\nport = 1", _EMBED, "true",
                 "[mcp]\nport = 1\n\n[embedding]\nenabled = true\n", id="table missing"),
    pytest.param("[mcp]\r\nport = 1\r\n", _EMBED, "true",
                 "[mcp]\r\nport = 1\r\n\r\n[embedding]\r\nenabled = true\r\n",
                 id="table missing, crlf"),
    pytest.param("", _EMBED, "true", "[embedding]\nenabled = true\n", id="empty file"),
    pytest.param("[telemetry]\nenabled = false\n[http]\nenabled = false\n[embedding]\n"
                 "enabled = false\n", _EMBED, "true",
                 "[telemetry]\nenabled = false\n[http]\nenabled = false\n[embedding]\n"
                 "enabled = true\n", id="the same key in tables before it"),
    pytest.param('  [ "embedding" ]  # model\n\t"enabled"=false#x\n', _EMBED, "true",
                 '  [ "embedding" ]  # model\n\t"enabled"=true#x\n', id="spaces and quotes"),
    pytest.param("[ 'embedding' ]\n# nothing yet\n", _EMBED, "true",
                 "[ 'embedding' ]\nenabled = true\n# nothing yet\n", id="quoted header"),
    pytest.param('[preferences]\nabout = """\n[embedding]\nenabled = false\n"""\n[embedding]\n'
                 "# enabled = false\nenabled = false\n", _EMBED, "true",
                 '[preferences]\nabout = """\n[embedding]\nenabled = false\n"""\n[embedding]\n'
                 "# enabled = false\nenabled = true\n", id="a table inside a string"),
    pytest.param("[preferences]\nabout = '''\n[embedding]\n'''\n[embedding]\n", _EMBED, "true",
                 "[preferences]\nabout = '''\n[embedding]\n'''\n[embedding]\nenabled = true\n",
                 id="a header inside a string"),
    pytest.param('[database]\nurl = { env = "A" }  # \'#\'\n', ("database", "url"),
                 '{ env = "B" }', '[database]\nurl = { env = "B" }  # \'#\'\n', id="reference"),
    pytest.param('[files]\ninference = "a # \\" b"  # c\n', ("files", "inference"), '"x"',
                 '[files]\ninference = "x"  # c\n', id="a hash and a quote in the value"),
    pytest.param(_TICKETS + "# mine\n" + _NOTES, ("source", 1, "enrich"), "true",
                 _TICKETS + "# mine\n" + _NOTES.replace("false", "true"),
                 id="the second source"),
    pytest.param(_NOTES + _TICKETS, ("source", 0, "options", "vault"), '"/Büro 🌳"',
                 _NOTES.replace("/a", "/Büro 🌳") + _TICKETS, id="an option of the first source"),
    pytest.param('[[source]]\nname = "a"\n[[ source ]]\nname = "b"\n[mcp]\n',
                 ("source", 1, "enrich"), "false",
                 '[[source]]\nname = "a"\n[[ source ]]\nenrich = false\nname = "b"\n[mcp]\n',
                 id="key missing from the second source"),
    pytest.param(_TICKETS + '[[source]]\nname = "b"\n[source . options]\nlayer = "L"\n',
                 ("source", 1, "options", "vault"), '"/b"',
                 _TICKETS + '[[source]]\nname = "b"\n[source . options]\nvault = "/b"\n'
                 'layer = "L"\n', id="option missing from the second source"),
    pytest.param('[mcp]\nport = 3_000 # p\nhost = "h"\n', ("mcp", "port"), "3100",
                 '[mcp]\nport = 3100 # p\nhost = "h"\n', id="number"),
    pytest.param('# Büro\u2028[embedding]\n[embedding]\nenabled = false\n', _EMBED, "true",
                 '# Büro\u2028[embedding]\n[embedding]\nenabled = true\n',
                 id="a line separator that ends no line"),
])
def test_one_key_changes_and_no_other_byte(before, path, written, after):
    assert set_key(before, path, written) == after
    tomllib.loads(after)


@pytest.mark.parametrize("text, path, written, said", [
    ("embedding = { enabled = false }\n", _EMBED, "true", "under [embedding], set enabled = true"),
    ("embedding = {}\n", _EMBED, "true", "under [embedding], set enabled = true"),
    ("embedding.enabled = false\n", _EMBED, "true", "under [embedding], set enabled = true"),
    ('[database]\nurl.env = "A"\n', ("database", "url"), '{ env = "B" }',
     'under [database], set url = { env = "B" }'),
    ('[database.url]\nenv = "A"\n', ("database", "url"), '{ env = "B" }',
     'under [database], set url = { env = "B" }'),
    ('[files]\ninference = """\na.toml"""\n', ("files", "inference"), '"b"',
     'under [files], set inference = "b"'),
    ('[[source]]\nname = "notes"\noptions = { vault = "/a" }\n',
     ("source", 0, "options", "vault"), '"/b"',
     'under [source.options] of the source named notes, set vault = "/b"'),
    ('source = [{ name = "notes", enrich = false }]\n', ("source", 0, "enrich"), "true",
     "under [[source]] of the source named notes, set enrich = true"),
    ('[[source]]\nname = "notes"\n', ("source", 0, "options", "vault"), '"/b"',
     'under [source.options] of the source named notes, set vault = "/b"'),
])
def test_a_layout_the_edits_do_not_cover_is_refused_with_the_line_to_write(text, path, written,
                                                                           said):
    with pytest.raises(CannotEdit) as refused:
        set_key(text, path, written)
    assert str(refused.value) == said


def test_a_table_is_added_at_the_end_after_one_empty_line():
    block = '[[source]]\nname = "b"\n[source.options]\nvault = "/b"\n'
    for before, gap in (("", ""), ("[mcp]\n", "\n"), ("[mcp]", "\n\n"), ("[mcp]\n\n", ""),
                        ('[[source]]\nname = "a"\n', "\n")):
        assert append(before, block) == before + gap + block
    assert append("[mcp]\r\n", block) == "[mcp]\r\n\r\n" + block.replace("\n", "\r\n")
    for before in ('source = [{ name = "a" }]\n', "source = []\n"):
        with pytest.raises(CannotEdit, match=r"^add \[\[source\]\] name = \"b\""):
            append(before, block)
    with pytest.raises(CannotEdit):
        append("mcp = {}\n", "[mcp]\nport = 1\n")
