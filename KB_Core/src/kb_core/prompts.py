"""Prompt files with a per-install overlay. Pure — no DB, no network.

Names are relative to the `prompts/` directory beside the enrichment config; a file
of the same name under the policy's overlay_dir shadows it. A name that directory does not
hold is read from the engine's own shipped prompts (kb_core.defaults.shipped), so an
install whose enrichment file lives somewhere of its own still has every prompt the engine
reads from code. Three markers expand at load time (once per process — the loaded text is
static):
  {{include:NAME}}   the partial NAME through this same resolver (so an overlay can replace
                     one paragraph — the examples — without copying the whole prompt);
  {{taxonomy}}       the policy's fixed-category block (Taxonomy.prompt_block), or nothing;
  {{pref:NAME}}      an install preference rendered into the engine's own sentence
                     (kb_core.preferences), or the shipped words when nothing is set. Only
                     a *.system.md prompt loaded as itself may hold one; it expands last.
Runs of blank lines left by an empty expansion collapse to one blank line."""
from __future__ import annotations

import functools
import os
import re
from collections.abc import Mapping
from pathlib import Path

from kb_core.config.preferences import Preferences
from kb_core.defaults import locate, shipped
from kb_core.policy import Policy, PolicyError
from kb_core.preferences import (
    CONFIDENCE_EXAMPLES,
    MARKERS,
    expand_markers,
    refuse_markers,
    render_examples_block,
)

_INCLUDE = re.compile(r"\{\{include:([^{}]+)\}\}")
_TAXONOMY = "{{taxonomy}}"
_MAX_DEPTH = 5
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
# The one kind of file whose own text may hold a preference marker, and only when it is
# loaded as the prompt itself, never as a partial another prompt includes.
_SYSTEM_SUFFIX = ".system.md"
# The extraction prompt, the only one whose confidence examples an install's own example
# names replace: the prompt its emphasis marker belongs to.
_EXTRACTION_PROMPT = MARKERS["entity_emphasis"].prompt


def prompts_base_dir(env: Mapping[str, str] | None = None) -> Path:
    """`prompts/` beside enrichment.toml, wherever load_passes finds that file:
    KB_ENRICHMENT_CONFIG when it is set (whether or not the file exists), else
    ./enrichment.toml, else the copy packaged in an installed wheel, else the copy at the
    root of a checkout. With no enrichment file anywhere this is ./prompts, as before."""
    env = os.environ if env is None else env
    return Path(locate("enrichment.toml", env, "KB_ENRICHMENT_CONFIG")).resolve().parent / "prompts"


class PromptResolver:
    """Loads prompts by name for one policy and one set of preferences.

    `preferences` is the install's `[preferences]`; `None` means nothing is set, and every
    marker renders as the shipped words. The resolver only ever takes it as the argument
    and looks nothing up, so one built without preferences sends what it always sent."""

    def __init__(self, policy: Policy, base_dir: str | os.PathLike = "prompts",
                 preferences: Preferences | None = None) -> None:
        self._policy = policy
        self._base = Path(base_dir)
        self._overlay = Path(policy.prompts.overlay_dir) if policy.prompts.overlay_dir else None
        self._preferences = preferences
        # What each prompt loaded as itself expanded, by name; see `sites`.
        self._sites: dict[str, frozenset[str]] = {}

    def overlays(self) -> list[str]:
        """Overlay file names present (sorted), [] when no overlay dir is configured."""
        if self._overlay is None or not self._overlay.is_dir():
            return []
        return sorted(p.name for p in self._overlay.iterdir() if p.is_file())

    def path_for(self, name: str) -> Path:
        """The file that serves `name`: the overlay copy when present, else the one in the
        base directory, else the engine's own shipped copy when the base directory has
        none (an install that keeps its enrichment file elsewhere and did not copy the
        prompts beside it). A name found nowhere is answered with its base-directory
        path, which `load` reports missing. A bare file name only — no directories, no
        `..`."""
        if not _NAME_RE.match(name):
            raise PolicyError(f"prompt name {name!r} must be a bare file name")
        if name in (".", ".."):
            raise PolicyError(f"prompt name {name!r} must be a bare file name")
        if self._overlay is not None and (self._overlay / name).is_file():
            return self._overlay / name
        beside = self._base / name
        if not beside.is_file():
            own = shipped(f"prompts/{name}")
            if own is not None:
                return own
        return beside

    def load(self, name: str) -> str:
        """The prompt `name` with its markers expanded: the includes, then the taxonomy,
        then, for a `*.system.md` prompt loaded as itself, the preference markers, last and
        in one pass. Marker text anywhere a preference is never rendered (a user template,
        a partial, a prompt under another file name) is a `PolicyError`, never text sent
        to the model as it stands."""
        found: set[str] = set()
        text = self._load(name, 0, found)
        self._sites[name] = frozenset(found)
        return text

    def sites(self, name: str) -> frozenset[str]:
        """What loading the prompt `name` expanded: `include:<file>` for each partial,
        `taxonomy` when the taxonomy line was there, `pref:<marker>` for each preference
        marker. The confidence examples partial is the exception: it is recorded only
        when the extraction prompt, loaded as itself, includes it in its own text, the one
        place an install's example names replace it. Loads the prompt when it has not been
        loaded yet. A whole-file overlay that leaves a marker out leaves its site out, which
        is how a caller tells that a set preference has nowhere to render."""
        if name not in self._sites:
            self.load(name)
        return self._sites[name]

    def _load(self, name: str, depth: int, found: set[str]) -> str:
        if depth > _MAX_DEPTH:
            raise PolicyError(f"prompt include depth exceeded at {name!r} (cycle?)")
        path = self.path_for(name)
        try:
            text = path.read_text(encoding="utf-8")
        except (FileNotFoundError, IsADirectoryError):
            where = f"{self._overlay} or {self._base}" if self._overlay else str(self._base)
            raise PolicyError(f"prompt {name!r} not found in {where}") from None
        as_itself = depth == 0 and name.endswith(_SYSTEM_SUFFIX)
        if not as_itself:
            refuse_markers(text, str(path))

        def include(match: re.Match[str]) -> str:
            partial = match.group(1).strip()
            own_examples = (partial == CONFIDENCE_EXAMPLES and depth == 0
                            and name == _EXTRACTION_PROMPT)
            # The examples partial is recorded only where an install's examples replace
            # it, since its site is what the preference check asks for: included anywhere
            # else it sends the shipped examples, and a set preference with nowhere to
            # render must be refused, not dropped.
            if partial != CONFIDENCE_EXAMPLES or own_examples:
                found.add(f"include:{partial}")
            if own_examples and self._preferences is not None:
                # An install's own example names replace the shipped (or overlaid) partial
                # as one engine-written block, in the extraction prompt loaded as itself
                # only; with none set, and in any other prompt, the partial stays.
                block = render_examples_block(self._preferences)
                if block is not None:
                    return block
            return self._load(partial, depth + 1, found)

        text = _INCLUDE.sub(include, text)
        if _TAXONOMY in text:
            found.add("taxonomy")
            text = text.replace(_TAXONOMY, self._policy.taxonomy.prompt_block())
        if as_itself:
            text, expanded = expand_markers(text, self._preferences, prompt=name)
            found.update(f"pref:{marker}" for marker in expanded)
        return re.sub(r"\n{3,}", "\n\n", text).strip()


@functools.lru_cache(maxsize=None)
def shipped_prompt(name: str) -> str:
    """A shipped prompt with NO overlay, resolved beside the enrichment config and cached
    for the process — for callers that hold no KnowledgeBase (tests, ad-hoc scripts).
    Production paths go through KnowledgeBase.prompt so the overlay applies."""
    from kb_core.policy import DEFAULT_POLICY
    return PromptResolver(DEFAULT_POLICY, prompts_base_dir()).load(name)
