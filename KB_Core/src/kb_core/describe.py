"""Prompt, schema, and parsing for the entity 'describe' step. Pure — no DB/network.

Drafts the one-line description for an entity born without one (instances always,
classes as a backstop). Grounded in the entity's mention snippets; the daemon retries
blank entities on later ticks. A reply that cannot be used (not JSON, no description, or a
blank one) raises MalformedReply: the sweep counts it as one of the entity's tries, so an
entity whose replies keep failing is held back between tries and then left alone for a
long while (kb_core.reply_record) instead of being asked again on every tick.
"""
from __future__ import annotations

from kb_core.config.preferences import Preferences
from kb_core.entities import ENTITY_CLASS
from kb_core.preferences import DESCRIBE_INSTANCE, expand_markers
from kb_core.reply import MalformedReply, parse_reply

DESCRIBE_SCHEMA: dict = {
    "type": "object",
    "properties": {"description": {"type": "string"}},
    "required": ["description"],
}

# What the code reads from a reply (kb_core.reply).
DESCRIBE_READS: dict = {
    "type": "object",
    "properties": {"description": {"type": "string"}},
    "required": ["description"],
}

# One short line, well under entities.MAX_CLASS_DESCRIPTION_LEN so a faithful draft
# always survives clean_class_description. The two markers are the install's preferences
# (kb_core.preferences): the length renders as 120 and the focus as nothing when none is
# set, and the length preference can only lower it.
_SYSTEM_INSTANCE = (
    "You write a one-line description of a semantic retrieval anchor. {{pref:describe_focus}}"
    "The anchor may be a "
    "specific named person, organization, artifact, system, or resource, or it may be an "
    "abstract concept, method, principle, pattern, problem area, or skill. Say what or who the "
    "anchor is, or what the concept means, in one short clause of at most "
    "{{pref:describe_length}} characters. "
    "Ground the description only in the provided context, but do not merely summarize a mention "
    "or repeat the name; when context is thin, state the role it plays there. Each 'appears in' "
    "line may begin with the folder the note is filed under in [brackets] — where the mentioning "
    "notes live is strong evidence of what the anchor is and the project or area it belongs to. "
    "No preamble. "
    'Answer strictly as JSON {"description": "..."}.'
)
_SYSTEM_CLASS = (
    "You write a one-line dictionary definition of a broad knowledge-base category. Define what "
    "kind of thing belongs in the category in one short clause of at most 120 characters. The "
    "description must be a reusable category definition, not a summary of the supplied mentions "
    "or their incidental topics. Use the context only to disambiguate the category. No preamble. "
    'Answer strictly as JSON {"description": "..."}.'
)


def instance_system(preferences: Preferences | None = None) -> str:
    """The instance system prompt with the install's preferences rendered at its markers;
    with none set (`None`), the shipped words. The class prompt holds no marker: a category
    definition is the engine's own vocabulary, not the install's material."""
    return expand_markers(_SYSTEM_INSTANCE, preferences, prompt=DESCRIBE_INSTANCE)[0]


def build_describe_prompt(view: dict, kind: str, *,
                          instance: str | None = None) -> "tuple[str, str]":
    """System + user prompts for one entity. `view` is _entity_judge_view output.

    `instance` is the instance system prompt already expanded by `instance_system`, which
    a sweep does once rather than per entity; without it the prompt is expanded with
    nothing set, which is the text every caller without preferences has always sent."""
    lines = [f"name: {view['name']}"]
    if view.get("aliases"):
        lines.append("aliases: " + ", ".join(view["aliases"]))
    if view.get("mentions"):
        lines.append("appears in:")
        lines.extend(f"- {m}" for m in view["mentions"])
    user = "\n".join(lines) + "\n\nWrite the one-line description."
    if kind == ENTITY_CLASS:
        return _SYSTEM_CLASS, user
    return (instance if instance is not None else instance_system()), user


def read_describe(reply: str) -> str:
    """The `description` of the model reply as given, checked for its shape only. Raises
    MalformedReply for a reply that is not JSON or not an object, or lacks a text
    `description`. A blank one passes: whether a draft is usable is a judgement on one
    entity's text, which the describer makes apart from the reply's shape so that it does
    not count toward pausing the route (kb_core.reply.watch)."""
    return parse_reply(reply, DESCRIBE_SCHEMA, reads=DESCRIBE_READS)["description"]


def parse_describe(reply: str) -> str:
    """The stripped `description` of the model reply. Raises MalformedReply for a reply
    that is not JSON or not an object, lacks a text `description`, or holds a blank one.
    The describer itself reads through read_describe and refuses a blank draft afterwards,
    so that a blank draft is not counted as the route failing."""
    text = read_describe(reply).strip()
    if not text:
        raise MalformedReply("description", "one usable line")
    return text
