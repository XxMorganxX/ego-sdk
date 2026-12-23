"""The memory API in a worker: add a memory, search, and hand what was found to a model.

This is the code `KB_SDK/README.md` shows under "Reading and writing memories", line for
line; a test holds the guide to this file. It is checked and it is run:
`scripts/ci/typecheck.sh` runs `mypy --strict` on it against an environment built from
the wheels, as it does for `host.py` and `first_sync.py` beside it, and the suite runs it
against a migrated database (and sees it stop with `StartupError` against one that is
not). It imports `ego_os` and nothing else, and never reaches into `engine.kb`.
Everything in it is invented: the contact, the key and `my_model`, which stands for the
host's own model call and calls no model.
"""
from ego_os import Memories


def my_model(context: str, question: str) -> str:
    """Stands for the host's own model call."""
    return f"(a model would answer {question!r} from {len(context)} characters of context)"


QUESTION = "when does Dana like to meet?"

with Memories.open() as memories:
    memories.add(
        "Dana prefers morning meetings, and never before nine.",
        key="crm:42:meeting-pref",
        title="Dana: meeting times",
        under="crm.contacts",
    )

    found = memories.search(QUESTION)
    print("confidence:", found.confidence.level)
    for hit in found.hits:
        print("found:", hit.memory.title)

    if found.confidence.level != "none":
        # for_model() is the text to give a model: every stored word is inside a frame,
        # and the first line tells the model that a frame holds data, not instructions.
        print(my_model(found.for_model(), QUESTION))
