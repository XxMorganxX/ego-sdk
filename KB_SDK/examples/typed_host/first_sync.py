"""The first example of the guides: a config built in Python, and one pull of a source.

This is the code `KB_SDK/README.md` shows under "Building a config in Python" and
`docs/setup/sdk-quickstart.md` shows under "The config in Python", line for line; a test
holds both guides to this file. It is checked, not run: `scripts/ci/typecheck.sh` runs
`mypy --strict` on it against an environment built from the wheels, as it does for
`host.py` beside it. So the first code a host copies from a guide passes that host's own
type checker, and uses only what `ego_os` promises. Everything in it is invented: the
connector module `my_app.kb`, the project and the variable that holds the database URL.
"""
from ego_os import Database, Engine, EngineConfig, Secret, Source

config = EngineConfig(
    database=Database(url=Secret.env("ORCHARD_KB_DATABASE_URL"), schema="kb"),
    source=(
        Source(name="tickets", connector="my_app.kb:Tickets", enrich=False,
               options={"project": "orchard"}),
    ),
)

with Engine.open(config) as engine:
    engine.migrate()
    engine.sync("tickets")
