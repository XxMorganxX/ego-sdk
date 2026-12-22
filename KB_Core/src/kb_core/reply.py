"""One check for a model's structured reply. Pure: no database, no network.

Every call that asks a model for JSON reads the reply through `parse_reply`, which parses
it and checks it against two shapes: the shape the call declares (the one sent with the
request) and a smaller "reads" shape beside it, naming the keys the calling code actually
reads. The declared shape is checked for types only, wherever it describes a value that is
present and not null; the reads shape is checked for types and for its `required` keys.
The declared shapes' own `required` lists are not enforced: they ask for keys the code
gives a default (a judge's `reason`, a class's `status`), and they are part of the text
sent to the model, so tightening them would change the request.

A reply that fails is `MalformedReply`, a kind of `InferenceError`, so every caller that
already treats a failed call as "no result" does so for a reply that cannot be used. It
carries where in the reply the check failed and what was expected there, never a value
from the reply: reply text is note-derived and must not reach a log line, an exception
message or a stored reason. The place is built from the key names the shape declares and
list positions only.

The check reads a small subset of JSON Schema. `check_shape` refuses a shape that uses
anything outside it, so a host's enrichment file cannot declare a constraint the engine
would silently not enforce, and `check_reads` refuses a declared shape whose types exclude
what the code reads, which no reply holding anything at that place could satisfy.

`watch` wraps a call and its parse: it stamps a `MalformedReply` with the call name and
the route (`provider:model`) and counts bad replies in a row per route, so a route whose
every reply is unusable trips a brake after `BRAKE_STREAK` of them within an hour of each
other instead of being asked for ever.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import timedelta
from typing import Any

from kb_core import llm_usage
from kb_core.ingest.inference import InferenceError, client_identity
from kb_core.policy import PolicyError

# Bad replies in a row on one route that trip the brake, and how long the brake pauses
# the route's provider.
BRAKE_STREAK: int = 10
BRAKE_PAUSE: timedelta = timedelta(hours=1)

# The keywords the check enforces, and the ones it knows and accepts without enforcing
# (limits, enums, annotations: a reply that breaks one keeps today's tolerant handling).
# Any other keyword is refused by check_shape, since a reply would pass a check that
# never looked at it.
ENFORCED_KEYWORDS = frozenset({"type", "properties", "items", "required"})
IGNORED_KEYWORDS = frozenset({
    "enum", "const", "minLength", "maxLength", "pattern", "format", "minItems", "maxItems",
    "uniqueItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "multipleOf", "additionalProperties", "minProperties", "maxProperties", "description",
    "title", "default", "examples", "$schema", "$id", "$comment",
})

# The JSON types the check knows, each with the phrase a failure uses for it.
_PHRASES = {
    "object": "an object",
    "array": "a list",
    "string": "text",
    "boolean": "true or false",
    "number": "a number",
    "integer": "a whole number",
    "null": "null",
}

ROOT = "reply"


class UnsupportedShape(PolicyError):
    """A reply shape uses a JSON Schema keyword or type the check cannot read. A
    PolicyError, so every place that reports a bad enrichment file reports this one."""


class MalformedReply(InferenceError):
    """A model reply that cannot be used: not JSON, or not of the shape the code reads.

    `where` is the place in the reply (`reply`, `entities`, `entities[1].types`) and
    `expected` what had to be there; neither ever holds a value from the reply. `call`,
    `route`, `provider` and `brake` are set by `watch`; `report` by a call site that has
    more to record. `cut_off` marks a reply the route said was cut at the token limit:
    asking again sends the same input and is cut the same way, so it is not retryable.
    """

    def __init__(self, where: str, expected: str, *, cut_off: bool = False):
        super().__init__(where, expected)
        self.where = where
        self.expected = expected
        self.cut_off = cut_off
        self.call: str | None = None
        self.route: str | None = None
        self.provider: str | None = None
        self.brake: bool = False
        self.report: dict | None = None

    @property
    def reason(self) -> str:
        return f"{self.where}: expected {self.expected}"

    @property
    def retryable(self) -> bool:
        return not self.cut_off

    def __str__(self) -> str:
        # Computed when read, so the call and route watch stamps later are included.
        return f"{self.call or 'reply'} on {self.route or 'an unnamed route'}: {self.reason}"

    @classmethod
    def cut(cls) -> MalformedReply:
        return cls("reply", "a complete reply (cut off at the token limit)", cut_off=True)


# ---------------------------------------------------------------------------- shapes


def check_shape(shape: dict, *, name: str) -> None:
    """Refuse a shape the check cannot read, naming `name`, the place inside the shape
    (a dotted path of the shape's own keywords and property names) and the offender."""
    _check(shape, name, "")


def _refuse(name: str, path: str, what: str) -> UnsupportedShape:
    return UnsupportedShape(f"{name}: the reply shape at {path or 'the root'} {what}")


def _join(path: str, part: str) -> str:
    return f"{path}.{part}" if path else part


def _check(shape: Any, name: str, path: str) -> None:
    if not isinstance(shape, dict):
        raise _refuse(name, path, f"is a {type(shape).__name__}, not a JSON object")
    for keyword in shape:
        if keyword not in ENFORCED_KEYWORDS and keyword not in IGNORED_KEYWORDS:
            raise _refuse(name, path, f"uses {keyword!r}, which the check cannot read (it "
                                      "checks type, properties, items and required, and "
                                      "accepts limits, enums and annotations unchecked)")
    if "type" in shape:
        t = shape["type"]
        types = [t] if isinstance(t, str) else t
        if (not isinstance(types, list) or not types
                or not all(isinstance(x, str) and x in _PHRASES for x in types)):
            raise _refuse(name, path, f"has type {t!r}, which is not a JSON type "
                                      f"({', '.join(_PHRASES)}) or a list of them")
    if "properties" in shape:
        props = shape["properties"]
        if not isinstance(props, dict):
            raise _refuse(name, path, "has 'properties' that is not an object of shapes")
        for key, sub in props.items():
            where = _join(path, f"properties.{key}")
            if not isinstance(sub, dict):
                raise _refuse(name, where, "is not a shape (an object) under 'properties'")
            _check(sub, name, where)
    if "items" in shape:
        # One shape for every item: a list of shapes (tuple form) or a boolean would need
        # a walk this check does not do.
        if not isinstance(shape["items"], dict):
            raise _refuse(name, path, "has 'items' that is not one shape (an object)")
        _check(shape["items"], name, _join(path, "items"))
    if "additionalProperties" in shape:
        extra = shape["additionalProperties"]
        if isinstance(extra, dict):
            # Checked as a shape so it is well-formed, never enforced on a reply.
            _check(extra, name, _join(path, "additionalProperties"))
        elif not isinstance(extra, bool):
            raise _refuse(name, path,
                          "has 'additionalProperties' that is neither true, false nor a shape")
    if "required" in shape:
        req = shape["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            raise _refuse(name, path, "has 'required' that is not a list of key names")


def read_places(reads: dict, declared: dict | None, path: str = ""):
    """Every place a reads shape describes, through `properties` and `items`, as
    (path, the reads shape there, the declared shape there or None where the declared
    shape says nothing about that place). Paths are in check_shape's dotted form."""
    yield path, reads, declared
    for key, sub in (reads.get("properties") or {}).items():
        props = declared.get("properties") if declared is not None else None
        there = props.get(key) if isinstance(props, dict) else None
        yield from read_places(sub, there if isinstance(there, dict) else None,
                               _join(path, f"properties.{key}"))
    if isinstance(reads.get("items"), dict):
        there = declared.get("items") if declared is not None else None
        yield from read_places(reads["items"], there if isinstance(there, dict) else None,
                               _join(path, "items"))


def _types(shape: dict) -> set[str] | None:
    t = shape.get("type")
    if t is None:
        return None
    return {t} if isinstance(t, str) else set(t)


def _overlap(a: set[str], b: set[str]) -> bool:
    # A whole number is a number, so the two types share every integer.
    return bool(a & b) or ("integer" in a and "number" in b) or \
        ("number" in a and "integer" in b)


def contradiction(declared: dict, reads: dict) -> "tuple[str, dict, dict] | None":
    """The first place where the declared shape's type excludes the type the code reads
    there, so that no reply holding anything there could pass both shapes, as (path, the
    reads shape there, the declared shape there); None when there is none. A place the
    declared shape says
    nothing about, or gives no type, contradicts nothing: extra keys and narrower types
    are a host's to declare."""
    for path, read, there in read_places(reads, declared):
        if there is None:
            continue
        want, given = _types(read), _types(there)
        if want is not None and given is not None and not _overlap(want, given):
            return path, read, there
    return None


def check_reads(declared: dict, reads: dict, *, name: str) -> None:
    """Refuse a declared shape that contradicts the shape its code reads, naming `name`
    and the place. Run where a host's shape is loaded, after check_shape: such a shape
    would load and then fail every reply that holds anything at that place, each note
    using up its tries, while the good replies of the other calls on the same route kept
    the brake from tripping."""
    found = contradiction(declared, reads)
    if found is not None:
        path, read, there = found
        raise _refuse(name, path, f"declares {_expected(there)} where the engine reads "
                                  f"{_expected(read)}, so no reply that holds anything there "
                                  f"could be used")


# ----------------------------------------------------------------------------- reply

_NOT_JSON = object()


def _load(text: Any) -> Any:
    """The reply's JSON value, or _NOT_JSON. Strips white space and a code fence the way
    the enrichment passes always have: a reply that opens a fence and never closes it
    still parses."""
    if not isinstance(text, str):
        return _NOT_JSON
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    try:
        return json.loads(t.strip())
    except (ValueError, RecursionError):
        # ValueError covers json.JSONDecodeError; RecursionError is a reply nested deeper
        # than the interpreter allows. The error itself holds the reply (`.doc`), so it
        # is dropped here and nothing raised later can carry it as context.
        return _NOT_JSON


def parse_reply(text: str, shape: dict | None, *, reads: dict | None = None) -> Any:
    """The reply's parsed JSON value, checked against `shape` (types only) and `reads`
    (types and required keys). Raises MalformedReply, never a json error."""
    value = _load(text)
    if value is _NOT_JSON:
        # Raised here, outside the except block, so no json error is chained or kept.
        raise MalformedReply(ROOT, "JSON")
    if shape is not None:
        _walk(value, shape, ROOT, required=False)
    if reads is not None:
        _walk(value, reads, ROOT, required=True)
    return value


def _is(value: Any, json_type: str) -> bool:
    if json_type == "object":
        return isinstance(value, dict)
    if json_type == "array":
        return isinstance(value, list)
    if json_type == "string":
        return isinstance(value, str)
    if json_type == "boolean":
        return isinstance(value, bool)
    if json_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if json_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return value is None   # "null"


def _expected(shape: dict) -> str:
    t = shape.get("type")
    if t is None:
        return "a value"
    types = [t] if isinstance(t, str) else t
    return " or ".join(_PHRASES.get(x, x) for x in types)


def _key_place(place: str, key: str) -> str:
    return key if place == ROOT else f"{place}.{key}"


def _walk(value: Any, shape: dict, place: str, *, required: bool) -> None:
    t = shape.get("type")
    if t is not None:
        types = [t] if isinstance(t, str) else t
        if not any(_is(value, x) for x in types):
            raise MalformedReply(place, _expected(shape))
    if isinstance(value, dict):
        props = shape.get("properties") or {}
        if required:
            for key in shape.get("required") or ():
                # A null under a key counts as absent.
                if value.get(key) is None:
                    raise MalformedReply(_key_place(place, key), _expected(props.get(key, {})))
        for key, sub in props.items():
            child = value.get(key)
            if child is not None:
                _walk(child, sub, _key_place(place, key), required=required)
    elif isinstance(value, list) and isinstance(shape.get("items"), dict):
        # Every item is walked, a null one included: only a null under a key is absent.
        for i, item in enumerate(value):
            _walk(item, shape["items"], f"{place}[{i}]", required=required)


# ----------------------------------------------------------------------------- watch

# Bad replies in a row, per route, each with the time of the latest. Kept in the process:
# each daemon counts its own. One lock, because the enrichment worker runs notes on a
# thread pool. A streak whose latest bad reply is older than STREAK_WINDOW is forgotten:
# ten bad replies spread over days, with no checked call between them (a process that
# makes a checked call rarely), say nothing about a route answering badly now. The window
# is the length of the pause the brake sets: a failure older than a pause would already
# have run out had it tripped one. `_clock` is read through the module, so a test can
# drive it without replacing the interpreter's clock for everything else in the process.
STREAK_WINDOW: timedelta = BRAKE_PAUSE
_clock = time.monotonic
_streak_lock = threading.Lock()
_streaks: dict[str, tuple[int, float]] = {}

# The model part of a route whose model name could not be read (client_identity): the
# local client learns its model from the server, and a probe that fails reads as this.
UNKNOWN_MODEL = "?"


def _is_unknown(route: str) -> bool:
    provider = route.split(":", 1)[0]
    return bool(provider) and route == f"{provider}:{UNKNOWN_MODEL}"


def same_route(a: str, b: str) -> bool:
    """Whether a failure on route `a` counts as one on route `b`: the same route, or the
    same provider where either side's model is unknown. A failure stamped `local:?`
    because one probe of the server failed was still a reply of the model the provider
    serves; counting it on a route of its own would give a subject an extra try and
    split a streak in two. kb_core.enrich_retry.same_route_sql is the same rule in SQL,
    for the stored tries."""
    if a == b:
        return True
    return (a.split(":", 1)[0] == b.split(":", 1)[0]
            and (_is_unknown(a) or _is_unknown(b)))


def _streak_key(route: str) -> str:
    """The key `route`'s streak is kept under (the caller holds the lock): its own, else
    the first one it is the same route as, else its own for a new streak."""
    if route in _streaks:
        return route
    return next((k for k in _streaks if same_route(k, route)), route)


def stamp(exc: MalformedReply, client: object, call: str) -> str | None:
    """Stamp `exc` with `call` and the client's route and provider, as `watch` does, and
    return the route. Alone, for a reply the caller refuses after `watch` let it through:
    a well-formed reply whose content the caller cannot use for its subject (a draft
    description the cleaner rejects). That is a bad reply for the subject, recorded and
    counted as one of its tries, but it says nothing about the route, so it stays off the
    streak."""
    route = client_identity(client)
    exc.call = call
    exc.route = route
    exc.provider = getattr(client, "provider", None)
    return route


@contextmanager
def watch(client: object, call: str, *, checked: bool = True, brake: bool = True):
    """Around one model call and the parse of its reply.

    A MalformedReply leaving the block is stamped with `call`, the client's route and
    provider, counted on the route's streak, and marked `brake` when the streak reaches
    BRAKE_STREAK (the streak then starts again); it is re-raised either way. A streak
    whose latest bad reply is older than STREAK_WINDOW starts again at one. A clean exit
    resets the route's streak when the reply was `checked`; an unchecked call (a pass
    with no shape) says nothing about the route and leaves the streak alone, so it cannot
    keep a failing route from reaching the brake. Any other exception passes through and
    leaves the streak alone. A client with no identity has no route and no streak.

    `brake=False` is for a call whose bad reply must not pause a provider: one a person
    makes by hand (the curation box), so an interactive box can never pause a provider
    every daemon relies on, and one whose caller records nothing (a consolidation
    preview), which would drop the brake it was handed and leave the streak reset with no
    pause. Its bad reply is stamped as any other but neither counts on nor resets the
    streak.

    The route is read after the call, as provenance always was: a local client learns its
    model name from the server, and reading it before the call would ask the server first
    and could stamp the reply with an unknown model. A route whose model is still unknown
    counts on the streak of its provider's route (`same_route`), so it never splits one.
    """
    # For the length of the block, the call's name and its `brake` flag are where the
    # client's usage report finds them (kb_core.llm_usage): which task the tokens are
    # recorded under, and whether this call may write a pause.
    token = llm_usage.CURRENT_CALL.set((call, brake))
    try:
        yield
    except MalformedReply as exc:
        route = stamp(exc, client, call)
        if route is not None and brake:
            now = _clock()
            with _streak_lock:
                key = _streak_key(route)
                count, last = _streaks.pop(key, (0, now))
                count = count + 1 if now - last <= STREAK_WINDOW.total_seconds() else 1
                if count >= BRAKE_STREAK:
                    exc.brake = True
                else:
                    # Kept under the route whose model is known, when one side knows it.
                    _streaks[route if _is_unknown(key) else key] = (count, now)
        raise
    finally:
        llm_usage.CURRENT_CALL.reset(token)
    if checked and brake:
        route = client_identity(client)
        if route is not None:
            with _streak_lock:
                for key in [k for k in _streaks if same_route(k, route)]:
                    _streaks.pop(key)


def reset_streaks() -> None:
    """Forget every route's streak (tests, between cases)."""
    with _streak_lock:
        _streaks.clear()
