"""The one check every structured model reply goes through (kb_core.reply).

No database and no model: the check is pure, and `watch` is driven with stand-in clients.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb_core.concept_curation import CURATION_READS, CURATION_SCHEMA
from kb_core.concept_judge import CONCEPT_READS, CONCEPT_SCHEMA
from kb_core.describe import DESCRIBE_READS, DESCRIBE_SCHEMA
from kb_core.ingest.inference import InferenceError
from kb_core.ingest.llm import TARGET_READS, load_passes
from kb_core.lobes import LOBE_READS, LOBE_SCHEMA
from kb_core.meaning_judge import MEANING_READS, MEANING_SCHEMA
from kb_core.merge_judge import JUDGE_READS, JUDGE_SCHEMA
from kb_core.policy import PolicyError
from kb_core.reply import (
    BRAKE_STREAK,
    MalformedReply,
    UnsupportedShape,
    check_reads,
    check_shape,
    contradiction,
    parse_reply,
    read_places,
    watch,
)

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def _schema(target: str) -> dict:
    return json.loads((SCHEMAS / f"{target}.json").read_text(encoding="utf-8"))


# Every (name, read shape, declared shape) pair: the five pass targets, whose declared
# shape is the shipped schema file of that name, and the six code-declared shapes.
PAIRS = [
    *[(f"target {t}", TARGET_READS[t], _schema(t))
      for t in ("entity_gate", "entity_classes", "classify", "entities", "doc_kind")],
    ("meaning", MEANING_READS, MEANING_SCHEMA),
    ("judge", JUDGE_READS, JUDGE_SCHEMA),
    ("describe", DESCRIBE_READS, DESCRIBE_SCHEMA),
    ("concept", CONCEPT_READS, CONCEPT_SCHEMA),
    ("lobe", LOBE_READS, LOBE_SCHEMA),
    ("curation", CURATION_READS, CURATION_SCHEMA),
]

# A value of each JSON type, and one of another type to put where it is asked for.
_VALUE = {"boolean": True, "string": "x", "array": [], "object": {}, "number": 1,
          "integer": 1}
_PHRASE = {"boolean": "true or false", "string": "text", "array": "a list",
           "object": "an object", "number": "a number", "integer": "a whole number"}


def _wrong(json_type: str):
    return "x" if json_type in ("number", "integer") else 7


def _fails(text, shape, *, reads=None) -> MalformedReply:
    with pytest.raises(MalformedReply) as info:
        parse_reply(text, shape, reads=reads)
    return info.value


def _bad_through(client, call="x") -> MalformedReply:
    with pytest.raises(MalformedReply) as info:
        with watch(client, call):
            parse_reply("not json", {"type": "object"})
    return info.value


def test_a_fenced_reply_and_a_bare_one_parse_alike():
    assert parse_reply('```json\n{"a": 1}\n```', None) == {"a": 1}
    assert parse_reply('{"a": 2}', None) == {"a": 2}
    assert parse_reply('```\n{"a": 3}\n```', None) == {"a": 3}
    assert parse_reply('```json\n{"a": 4}', None) == {"a": 4}
    assert parse_reply('  {"a": 5}\n', {"type": "object"}) == {"a": 5}


def test_text_that_is_not_json_is_refused_without_quoting_it():
    e = _fails("SECRET-WORD is not json", {"type": "object"})
    assert e.where == "reply" and e.expected == "JSON"
    assert e.reason == "reply: expected JSON"
    assert "SECRET-WORD" not in str(e)
    assert e.__cause__ is None and e.__context__ is None
    e = _fails(None, None)
    assert e.reason == "reply: expected JSON"
    assert e.__cause__ is None and e.__context__ is None


def test_the_root_must_be_what_the_shape_says():
    e = _fails("[1]", {"type": "object"})
    assert (e.where, e.expected) == ("reply", "an object")


def test_types_are_checked_where_the_shape_declares_them_and_a_null_key_is_absent():
    shape, reads = _schema("entities"), TARGET_READS["entities"]
    good = {"entities": [{"name": "Acme", "types": ["company"], "confidence": 0.8,
                          "role": None, "occurred_at": None, "extra": 1}]}
    assert parse_reply(json.dumps(good), shape, reads=reads) == good

    e = _fails('{"entities": [{"name": "Acme"}, {"name": "Orchard", "types": "company"}]}',
               shape, reads=reads)
    assert (e.where, e.expected) == ("entities[1].types", "a list")
    e = _fails('{"entities": [{"name": "Acme"}, 7]}', shape, reads=reads)
    assert (e.where, e.expected) == ("entities[1]", "an object")
    e = _fails('{"entities": [null]}', shape, reads=reads)
    assert (e.where, e.expected) == ("entities[0]", "an object")
    for text in ('{"entities": null}', "{}"):
        e = _fails(text, shape, reads=reads)
        assert (e.where, e.expected) == ("entities", "a list")
    assert parse_reply('{"entities": []}', shape, reads=reads) == {"entities": []}


def test_true_and_false_as_text_are_not_booleans():
    for text in ('{"keep": "false", "reason": "r"}', '{"keep": "true"}', '{"keep": 0}',
                 '{"keep": null}', '{"reason": "r"}'):
        e = _fails(text, MEANING_SCHEMA, reads=MEANING_READS)
        assert (e.where, e.expected) == ("keep", "true or false"), text
    assert parse_reply('{"keep": true}', MEANING_SCHEMA, reads=MEANING_READS) == {"keep": True}
    assert parse_reply('{"keep": false, "reason": null}', MEANING_SCHEMA,
                       reads=MEANING_READS) == {"keep": False, "reason": None}


def test_a_boolean_is_not_a_number():
    shape = {"type": "object", "properties": {"n": {"type": "number"},
                                              "i": {"type": "integer"},
                                              "s": {"type": ["string", "null"]}}}
    e = _fails('{"n": true}', shape)
    assert (e.where, e.expected) == ("n", "a number")
    e = _fails('{"i": 1.5}', shape)
    assert (e.where, e.expected) == ("i", "a whole number")
    e = _fails('{"s": 3}', shape)
    assert (e.where, e.expected) == ("s", "text or null")
    assert parse_reply('{"n": 1, "i": 2, "s": "x"}', shape) == {"n": 1, "i": 2, "s": "x"}


def test_limits_enums_and_extra_keys_are_not_enforced():
    classes = [{"name": f"class {i}"} for i in range(5)]
    classes[0].update(description="d" * 200, kind="banana")
    reply = {"classes": classes, "note": "an extra key"}
    assert parse_reply(json.dumps(reply), _schema("entity_classes"),
                       reads=TARGET_READS["entity_classes"]) == reply


def _types_of(reads: dict) -> dict:
    """{required key: its declared JSON type} for a read shape's root."""
    return {k: reads["properties"][k]["type"] for k in reads["required"]}


def test_what_the_code_reads_must_be_present():
    for label, reads, declared in PAIRS:
        types = _types_of(reads)
        assert types, label
        for key in types:
            reply = {k: _VALUE[t] for k, t in types.items() if k != key}
            e = _fails(json.dumps(reply), declared, reads=reads)
            assert e.where == key, (label, key)
            assert e.expected == _PHRASE[types[key]], (label, key)
    # The key the code reads inside each item of a list is required as well: an item
    # without it is nothing the code can use, and a list of such items must not reach the
    # write that replaces what the note had.
    for reads, declared, text, where in (
            (TARGET_READS["entities"], _schema("entities"),
             '{"entities": [{"entity": "Acme", "types": ["company"]}]}', "entities[0].name"),
            (TARGET_READS["entities"], _schema("entities"),
             '{"entities": [{"name": "Acme"}, {}]}', "entities[1].name"),
            (TARGET_READS["entity_classes"], _schema("entity_classes"),
             '{"classes": [{"label": "x"}]}', "classes[0].name"),
            (CURATION_READS, CURATION_SCHEMA,
             '{"ops": [{"concept_id": "c1"}]}', "ops[0].op")):
        e = _fails(text, declared, reads=reads)
        assert (e.where, e.expected) == (where, "text"), text


def test_what_the_code_reads_must_have_its_type():
    for label, reads, declared in PAIRS:
        types = _types_of(reads)
        for key, json_type in types.items():
            reply = {k: _VALUE[t] for k, t in types.items()}
            reply[key] = _wrong(json_type)
            e = _fails(json.dumps(reply), declared, reads=reads)
            assert (e.where, e.expected) == (key, _PHRASE[json_type]), (label, key)
        # And with every key of its type, the reply is accepted.
        reply = {k: _VALUE[t] for k, t in types.items()}
        assert parse_reply(json.dumps(reply), declared, reads=reads) == reply, label


def test_every_read_shape_agrees_with_the_shape_the_call_declares():
    # The engine's own shapes are held to more than a host's (check_reads): every place
    # the code reads is declared, with the same type, not merely a type that overlaps.
    for label, reads, declared in PAIRS:
        assert reads.get("type") == "object", label
        for path, sub, there in read_places(reads, declared):
            assert there is not None, (label, path)
            assert sub.get("type") == there.get("type"), (label, path)
        assert contradiction(declared, reads) is None, label
        check_shape(declared, name=label)
        check_shape(reads, name=label)
        check_reads(declared, reads, name=label)


def test_a_shape_with_a_keyword_the_check_does_not_know_is_refused():
    with pytest.raises(UnsupportedShape) as info:
        check_shape({"type": "object", "properties": {"a": {"oneOf": []}}}, name="pass 'x'")
    message = str(info.value)
    assert "oneOf" in message and "properties.a" in message and "pass 'x'" in message
    assert isinstance(info.value, PolicyError)
    for shape, word in (({"$ref": "#/x"}, "$ref"), ({"type": "date"}, "date"),
                        ({"type": "array", "items": [{"type": "string"}]}, "items"),
                        ({"anyOf": []}, "anyOf")):
        with pytest.raises(UnsupportedShape, match=re.escape(word)) as info:
            check_shape(shape, name="pass 'x'")
        assert "pass 'x'" in str(info.value)


def test_load_passes_refuses_a_shape_it_cannot_check(tmp_path):
    (tmp_path / "s.json").write_text('{"type": "object", "allOf": []}', encoding="utf-8")
    f = tmp_path / "enrichment.toml"
    f.write_text('[[pass]]\nname = "p"\nschema_file = "s.json"\nsystem = "s"\nuser = "u"\n',
                 encoding="utf-8")
    with pytest.raises(UnsupportedShape) as info:
        load_passes({"KB_ENRICHMENT_CONFIG": str(f)})
    message = str(info.value)
    assert "allOf" in message and "'p'" in message and "s.json" in message


def _host_pass(tmp_path, target: str, shape: dict) -> dict:
    """An enrichment file of one host pass with `target` and the reply shape `shape`."""
    (tmp_path / "s.json").write_text(json.dumps(shape), encoding="utf-8")
    f = tmp_path / "enrichment.toml"
    f.write_text(f'[[pass]]\nname = "mine"\ntarget = "{target}"\nschema_file = "s.json"\n'
                 'system = "s"\nuser = "u"\n', encoding="utf-8")
    return {"KB_ENRICHMENT_CONFIG": str(f)}


def test_load_passes_refuses_a_shape_that_contradicts_what_its_target_reads(tmp_path):
    # Bare-name class items: the discovery target reads objects with a name, so no reply
    # that names a class could satisfy both shapes and every note with a class to name
    # would use up its tries on a bad reply.
    env = _host_pass(tmp_path, "entity_classes", {
        "type": "object",
        "properties": {"classes": {"type": "array", "items": {"type": "string"}}}})
    with pytest.raises(UnsupportedShape) as info:
        load_passes(env)
    message = str(info.value)
    assert "'mine'" in message and "s.json" in message
    assert "properties.classes.items" in message
    assert isinstance(info.value, PolicyError)
    # The same at the root of the reply and at a flag the gate reads.
    for target, shape, where in (
            ("doc_kind", {"type": "array"}, "the root"),
            ("entity_gate", {"type": "object", "properties": {
                "noise": {"type": "string"}, "stale": {"type": "boolean"}}},
             "properties.noise"),
            ("entities", {"type": "object", "properties": {"entities": {
                "type": "array", "items": {"type": "object", "properties": {
                    "name": {"type": ["number", "null"]}}}}}},
             "properties.entities.items.properties.name")):
        with pytest.raises(UnsupportedShape) as info:
            load_passes(_host_pass(tmp_path, target, shape))
        assert where in str(info.value), target


def test_load_passes_keeps_a_shape_that_adds_keys_or_narrows_nothing_the_code_reads(
        tmp_path):
    for target, shape in (
            # Extra keys, at the root and in the items.
            ("entities", {"type": "object", "properties": {
                "entities": {"type": "array", "items": {"type": "object", "properties": {
                    "name": {"type": "string"}, "source_line": {"type": "integer"}}}},
                "language": {"type": "string"}}}),
            # A shape that says nothing about what the code reads.
            ("entity_classes", {"type": "object"}),
            ("entity_gate", {"type": "object", "properties": {"reason": {"type": "string"}}}),
            # A type list that still allows the read type.
            ("doc_kind", {"type": "object", "properties": {
                "kind": {"type": ["string", "null"]}}}),
            # No type where the code reads one.
            ("classify", {"type": "object", "properties": {"classes": {}}})):
        passes = load_passes(_host_pass(tmp_path, target, shape))
        assert [p.name for p in passes] == ["mine"], target
        assert passes[0].schema == shape


def test_watch_stamps_the_call_and_the_route():
    client = SimpleNamespace(provider="claude-cli", model="m1")
    e = _bad_through(client, "merge_judge")
    assert e.call == "merge_judge"
    assert e.route == "claude-cli:m1"
    assert e.provider == "claude-cli"
    assert e.brake is False
    assert str(e) == "merge_judge on claude-cli:m1: reply: expected JSON"


def test_ten_bad_replies_in_a_row_trip_the_brake_and_a_good_one_between_does_not():
    assert BRAKE_STREAK == 10
    client = SimpleNamespace(provider="claude-cli", model="m1")
    assert [_bad_through(client).brake for _ in range(9)] == [False] * 9
    with watch(client, "x"):
        pass
    assert [_bad_through(client).brake for _ in range(9)] == [False] * 9
    assert _bad_through(client).brake is True
    assert _bad_through(client).brake is False


def test_another_error_neither_counts_nor_resets():
    client = SimpleNamespace(provider="claude-cli", model="m1")
    for _ in range(9):
        _bad_through(client)
    with pytest.raises(InferenceError) as info:
        with watch(client, "x"):
            raise InferenceError("timed out")
    assert type(info.value) is InferenceError
    assert _bad_through(client).brake is True


def test_an_unchecked_call_neither_counts_nor_resets():
    client = SimpleNamespace(provider="claude-cli", model="m1")
    for _ in range(9):
        _bad_through(client)
    with watch(client, "summary", checked=False):
        pass
    assert _bad_through(client).brake is True

    with pytest.raises(MalformedReply) as info:
        with watch(client, "x", checked=False):
            raise MalformedReply("reply", "JSON")
    assert info.value.call == "x" and info.value.route == "claude-cli:m1"


def test_a_streak_older_than_its_window_starts_again(monkeypatch):
    import kb_core.reply as reply_mod
    client = SimpleNamespace(provider="claude-cli", model="m1")
    now = [1000.0]
    monkeypatch.setattr(reply_mod, "_clock", lambda: now[0])
    for _ in range(9):
        _bad_through(client)
    now[0] += reply_mod.STREAK_WINDOW.total_seconds() + 1
    assert _bad_through(client).brake is False           # one, not ten
    for _ in range(8):
        now[0] += 60
        assert _bad_through(client).brake is False
    now[0] += 60
    assert _bad_through(client).brake is True


def test_the_window_is_the_length_of_the_pause_and_scattered_bad_replies_pause_nothing(
        monkeypatch):
    # A streak lasts as long as the pause it would set: a route that failed more than a
    # pause ago, with nothing checked since, is not evidence that it fails now.
    import kb_core.reply as reply_mod
    assert reply_mod.STREAK_WINDOW == reply_mod.BRAKE_PAUSE
    client = SimpleNamespace(provider="claude-cli", model="m1")
    now = [1000.0]
    monkeypatch.setattr(reply_mod, "_clock", lambda: now[0])
    # Twenty bad replies, a little more than an hour apart: over a day, none of them
    # trips the brake.
    for _ in range(20):
        assert _bad_through(client).brake is False
        now[0] += reply_mod.BRAKE_PAUSE.total_seconds() + 1
    # The window is inclusive: a bad reply exactly an hour after the last still counts.
    for _ in range(9):
        now[0] += reply_mod.BRAKE_PAUSE.total_seconds()
        _bad_through(client)
    assert _bad_through(client).brake is True


def test_a_call_watched_without_the_brake_neither_counts_nor_resets():
    client = SimpleNamespace(provider="claude-cli", model="m1")
    for _ in range(9):
        _bad_through(client)
    for _ in range(12):
        with pytest.raises(MalformedReply) as info:
            with watch(client, "curate_parse", brake=False):
                raise MalformedReply("ops", "a list")
        assert info.value.brake is False and info.value.route == "claude-cli:m1"
    with watch(client, "curate_parse", brake=False):
        pass
    assert _bad_through(client).brake is True


def test_the_route_is_read_after_the_call():
    class Local:
        provider = "local"
        _model = None

        @property
        def model(self):
            return self._model or "?"

    client = Local()
    with pytest.raises(MalformedReply) as info:
        with watch(client, "doc_kind"):
            client._model = "m1"              # learned from the server's answer
            raise MalformedReply("kind", "text")
    assert info.value.route == "local:m1"


def test_a_route_whose_model_is_unknown_is_the_same_route_as_its_providers():
    from kb_core.reply import same_route
    assert same_route("local:m1", "local:m1")
    assert same_route("local:?", "local:m1") and same_route("local:m1", "local:?")
    assert same_route("local:?", "local:gemma3:12b")       # a model name with a colon
    assert not same_route("local:m1", "local:m2")
    assert not same_route("local:?", "claude-cli:m1")
    assert not same_route("", "local:?") and same_route("", "")


def test_a_bad_reply_stamped_with_an_unknown_model_counts_on_its_providers_streak():
    # A local client whose /health probe failed once stamps `local:?`: that bad reply is
    # one of the route's ten, not the first of a streak of its own.
    known = SimpleNamespace(provider="local", model="m1")
    unknown = SimpleNamespace(provider="local", model=None)
    for client in (unknown, known) * 4 + (unknown,):
        assert _bad_through(client).brake is False
    assert _bad_through(known).brake is True
    # A clean reply read as `local:?` resets the route's streak as well.
    for _ in range(9):
        _bad_through(known)
    with watch(unknown, "x"):
        pass
    assert _bad_through(known).brake is False         # one, after the reset
    # Another provider's streak is its own.
    for _ in range(8):
        _bad_through(known)
    assert _bad_through(SimpleNamespace(provider="claude-cli", model=None)).brake is False
    assert _bad_through(known).brake is True


def test_a_reply_nested_too_deep_is_refused_like_any_text_that_is_not_json():
    e = _fails("[" * 100000, None)
    assert e.reason == "reply: expected JSON"
    assert e.__cause__ is None and e.__context__ is None


def test_routes_are_counted_apart_and_a_client_with_no_identity_never_brakes():
    m1 = SimpleNamespace(provider="claude-cli", model="m1")
    m2 = SimpleNamespace(provider="claude-cli", model="m2")
    assert not any(_bad_through(m1).brake for _ in range(9))
    assert _bad_through(m2).brake is False
    nobody = object()
    for _ in range(12):
        e = _bad_through(nobody)
        assert e.route is None and e.brake is False


def test_a_cut_off_reply_is_marked_and_not_retryable():
    e = MalformedReply.cut()
    assert e.cut_off is True and e.retryable is False
    assert e.reason == "reply: expected a complete reply (cut off at the token limit)"
    assert MalformedReply("a", "text").retryable is True
