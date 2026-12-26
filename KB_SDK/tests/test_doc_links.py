"""Every relative link of the tree's Markdown leads somewhere, anchors included.

A reader follows the guides from a page of the repository they were given. A link that
leads to a file that repository does not hold, or to a heading that was renamed, is where
they stop. `link_problems(root)` reads every Markdown file a tree publishes and returns
one line per link that does not lead anywhere; the tests hold the tree this file is in to
an empty list.

**Which files.** The files git lists when `root` is a git work tree; otherwise every file
under `root` outside the directories a checkout grows (`.git`, virtualenvs,
`node_modules`, build output, caches), so a copy made with `git archive` and an export
are read the same way. Where `root` holds a `publish.manifest.toml`, only what that
manifest publishes counts: a published guide that links a file which stays private is
broken for the reader of the published tree, although the file is on this disk. A tree
without a manifest publishes everything it holds.

**Which links.** Inline links and images, reference definitions, and the `href` and `src`
of `<a>` and `<img>`, outside fenced blocks, inline code and comments. A target with a
scheme (`https:`, `mailto:`) is skipped and never fetched. Anything else is a path,
resolved against the linking file's directory (from the root when it starts with `/`),
and must be a file of the tree or a directory that holds one. A fragment into a Markdown
file must be one of its anchors: a heading's, by the rule GitHub renders them with, or an
explicit `id` or `name`.

The module imports nothing of the engine at the top, so a tool that holds a tree of its
own (the SDK export's tests) can load it by path and call `link_problems` on that tree.
"""
from __future__ import annotations

import os
import posixpath
import re
import subprocess
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "publish.manifest.toml"
MARKDOWN = (".md", ".markdown")

# Directories a checkout grows that are no part of the tree. Only the walk needs them:
# git already leaves them out.
_NOT_THE_TREE = frozenset({
    ".git", ".venv", "venv", "node_modules", "dist", "build", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".tox",
})

_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# A code span: a run of backticks, the shortest text up to the same run. Read one
# paragraph at a time, so an unpaired backtick cannot swallow the links below it.
_CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
_TARGET = r"(<[^<>\n]*>|[^\s()<>]*(?:\([^\s()]*\)[^\s()<>]*)*)"
_INLINE = re.compile(
    r"\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*" + _TARGET + r"(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
_DEFINITION = re.compile(r"^ {0,3}\[(?!\^)[^\]\n]+\]:\s*(<[^<>\n]*>|\S+)", re.MULTILINE)
_HTML = re.compile(r"<(?:a|img)\b[^>]*?\b(?:href|src)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')",
                   re.IGNORECASE)
_EXPLICIT = re.compile(r"<[A-Za-z][^>]*?\b(?:id|name)\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
_SCHEME = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")
_ATX = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")


@dataclass
class Report:
    """What one reading of a tree found: the Markdown files read, how many links were
    checked (skipped ones, with a scheme, are not counted), and one line per problem."""

    files: list[str] = field(default_factory=list)
    links: int = 0
    problems: list[str] = field(default_factory=list)


def _git_files(root: Path) -> list[str] | None:
    """The files git lists in the work tree `root` (tracked, and untracked ones no ignore
    rule hides), or None when `root` is not the top of a work tree or git cannot say."""
    if not (root / ".git").exists():
        return None
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    try:
        done = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, env=env, capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    listed = {p.decode("utf-8", "surrogateescape") for p in done.stdout.split(b"\0") if p}
    # A file deleted and not yet committed is still listed; it is no file of the tree.
    return sorted(p for p in listed if (root / p).is_file())


def _walked_files(root: Path) -> list[str]:
    found = []
    for directory, names, files in os.walk(root):
        names[:] = [n for n in names if n not in _NOT_THE_TREE and not n.endswith(".egg-info")]
        for name in files:
            found.append(Path(directory, name).relative_to(root).as_posix())
    return sorted(found)


def tree_files(root: Path) -> list[str]:
    """Every file the tree at `root` publishes, as paths from `root`."""
    root = Path(root)
    files = _git_files(root)
    if files is None:
        files = _walked_files(root)
    if (root / MANIFEST).is_file():
        # Only here: a tree with no manifest is read without the engine installed.
        from kb_core.publish.manifest import load_manifest, select

        files = select(files, load_manifest(root / MANIFEST))
    return files


def _prose(text: str) -> str:
    """`text` without what is not prose: fenced blocks, comments and code spans. Lines
    keep their places, so a heading is still at the start of its line."""
    kept: list[str] = []
    fence: str | None = None
    for line in _COMMENT.sub("", text).splitlines():
        found = _FENCE.match(line)
        if fence is None:
            if found and "`" not in found.group(2):
                fence = found.group(1)
                kept.append("")
            else:
                kept.append(line)
        else:
            if found and found.group(1)[0] == fence[0] and len(found.group(1)) >= len(fence) \
                    and not found.group(2).strip():
                fence = None
            kept.append("")
    return "\n\n".join(_CODE.sub("", paragraph)
                       for paragraph in re.split(r"\n[ \t]*\n", "\n".join(kept)))


def _heading_lines(text: str) -> list[str]:
    """The text of every heading, in file order: `#` headings and underlined ones. Code
    spans are still in them, because a heading's anchor keeps what they hold."""
    lines: list[str] = []
    fence: str | None = None
    previous = ""
    for line in _COMMENT.sub("", text).splitlines():
        found = _FENCE.match(line)
        if fence is not None:
            if found and found.group(1)[0] == fence[0] and len(found.group(1)) >= len(fence) \
                    and not found.group(2).strip():
                fence = None
            previous = ""
            continue
        if found and "`" not in found.group(2):
            fence = found.group(1)
            previous = ""
            continue
        atx = _ATX.match(line)
        if atx:
            lines.append(atx.group(2) or "")
            previous = ""
        elif _SETEXT.match(line) and previous.strip() and not previous.lstrip().startswith(
                ("|", "-", "*", "+", ">")):
            lines.append(previous.strip())
            previous = ""
        else:
            previous = line
    return lines


def _rendered(heading: str) -> str:
    """The heading as a reader sees it: no link targets, no tags, no emphasis marks. What
    a code span holds is kept as written, underscores included."""
    heading = re.sub(r"!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\([^)]*\)", r"\1", heading)
    heading = re.sub(r"<[^>]+>", "", heading)
    parts = re.split(r"(`+[^`]*`+)", heading)
    for i, part in enumerate(parts):
        if part.startswith("`"):
            parts[i] = part.strip("`")
        else:
            parts[i] = re.sub(r"(?<![A-Za-z0-9_])_+(?=\S)(.+?)(?<=\S)_+(?![A-Za-z0-9_])",
                              r"\1", part)
    return "".join(parts).strip()


def slug(heading: str) -> str:
    """The anchor GitHub gives a heading, before duplicates are numbered: lower case,
    everything that is not a letter, a mark, a digit, `-`, `_` or a space dropped, and
    each space written as `-`."""
    kept = []
    for char in _rendered(heading).lower():
        category = unicodedata.category(char)
        if char in "-_ " or category[0] in "LM" or category in ("Nd", "Pc"):
            kept.append("-" if char == " " else char)
    return "".join(kept)


def anchors(text: str) -> set[str]:
    """Every anchor a link into this Markdown may name: each heading's, the second
    heading of the same text with `-1`, the third with `-2`, and every explicit `id` or
    `name` of a tag."""
    found: set[str] = set()
    seen: dict[str, int] = {}
    for heading in _heading_lines(text):
        base = slug(heading)
        candidate = base
        while candidate in found:
            seen[base] = seen.get(base, 0) + 1
            candidate = f"{base}-{seen[base]}"
        found.add(candidate)
    for double, single in _EXPLICIT.findall(_prose(text)):
        found.add(double or single)
    return found


def _targets(text: str) -> list[str]:
    """Every link target of the Markdown `text`, as written, in file order."""
    prose = _prose(text)
    found = [(m.start(), m.group(1)) for m in _INLINE.finditer(prose)]
    found += [(m.start(), m.group(1)) for m in _DEFINITION.finditer(prose)]
    found += [(m.start(), m.group(1) or m.group(2)) for m in _HTML.finditer(prose)]
    targets = []
    for _, target in sorted(found):
        target = target.strip()
        if target.startswith("<") and target.endswith(">"):
            target = target[1:-1].strip()
        targets.append(target)
    return targets


def check_links(root: Path) -> Report:
    """Read every Markdown file the tree at `root` publishes and check each link."""
    root = Path(root)
    files = tree_files(root)
    held = set(files)
    directories = {posixpath.dirname(p) for p in held}
    directories = {d for path in directories
                   for d in (path, *(str(parent) for parent in Path(path).parents))
                   if d not in ("", ".")}
    report = Report(files=[p for p in files if p.lower().endswith(MARKDOWN)])
    known: dict[str, set[str]] = {}

    def anchors_of(rel: str) -> set[str]:
        if rel not in known:
            known[rel] = anchors((root / rel).read_text(encoding="utf-8", errors="replace"))
        return known[rel]

    for rel in report.files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        for target in _targets(text):
            if not target or _SCHEME.match(target):
                continue
            report.links += 1
            path, _, fragment = target.partition("#")
            path = unquote(path.split("?", 1)[0])
            fragment = unquote(fragment)
            if not path:
                resolved = rel
            elif path.startswith("/"):
                resolved = posixpath.normpath(path.lstrip("/"))
            else:
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(rel), path))
            if resolved == ".." or resolved.startswith("../"):
                report.problems.append(f"{rel}: {target}: leads outside the tree")
                continue
            if resolved == ".":
                continue                                   # the root, which holds a file
            if resolved not in held:
                if resolved in directories:
                    continue                               # a directory that holds a file
                reason = ("is not a file the tree publishes"
                          if (root / resolved).exists() else "no such file")
                report.problems.append(f"{rel}: {target}: {reason} ({resolved})")
                continue
            if fragment and resolved.lower().endswith(MARKDOWN) \
                    and fragment not in anchors_of(resolved):
                report.problems.append(
                    f"{rel}: {target}: no heading or anchor #{fragment} in {resolved}")
    return report


def link_problems(root: Path) -> list[str]:
    """One line for every link of the tree's Markdown that leads nowhere: the file, the
    link as written, and why. An empty list is a tree whose links all hold."""
    return check_links(root).problems


# ---- the tree this file is in -----------------------------------------------------------

# Fewer checked links than this means the reading went wrong (a pattern that stopped
# matching, a file set that came back nearly empty), not that the guides lost their links:
# both trees this runs in hold more than 250.
FLOOR = 200
QUICKSTART = "docs/setup/sdk-quickstart.md"
PERSONAL = "docs/setup/personal-quickstart.md"


def _this_tree() -> Report:
    """A package installed by itself carries no documentation and has nothing to check;
    where the guides are, every test below reads them."""
    if not (ROOT / "docs" / "setup").is_dir():
        pytest.skip("the guides are not part of this tree")
    return check_links(ROOT)


def test_every_link_of_this_tree_leads_somewhere():
    problems = _this_tree().problems
    assert problems == [], "\n" + "\n".join(problems)


def test_the_check_reads_the_guides_and_their_links():
    """An empty list from a check that read nothing would prove nothing."""
    report = _this_tree()
    assert report.links > FLOOR, report.links
    for guide in (QUICKSTART, PERSONAL, "docs/operations.md", "docs/README.md", "README.md",
                  "KB_SDK/README.md", "KB_MCP/README.md"):
        assert guide in report.files, guide
    text = (ROOT / QUICKSTART).read_text(encoding="utf-8")
    written = _targets(text)
    assert len(written) > 30, len(written)
    # The step list at its top: each step's link is one of the file's own anchors.
    steps = [t for t in written if re.fullmatch(r"#\d-[a-z-]+", t)]
    assert len(steps) >= 8, steps
    assert {t[1:] for t in steps} <= anchors(text)


def test_the_personal_quickstart_leads_to_the_longer_guides_and_is_led_to():
    """The page is short because the rest is one link away, and it is found from the places
    a reader starts: near the top of the setup guide, the index and the package README."""
    _this_tree()
    onward = {t.split("#")[0] for t in _targets((ROOT / PERSONAL).read_text(encoding="utf-8"))}
    assert {"sdk-quickstart.md", "../../KB_SDK/README.md", "../operations.md",
            "recipes/remote-embedder.md", "recipes/portable-export.md"} <= onward
    for page, target in (("docs/setup/README.md", "personal-quickstart.md"),
                         ("docs/README.md", "setup/personal-quickstart.md"),
                         ("KB_SDK/README.md", "../docs/setup/personal-quickstart.md")):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert target in _targets(text), page
    assert PERSONAL.rpartition("/")[2] in _targets("\n".join(
        (ROOT / "docs/setup/README.md").read_text(encoding="utf-8").splitlines()[:25]))


def test_a_published_tree_is_read_without_what_stays_private():
    """In a repository that publishes part of itself, a file outside the manifest is no
    file of the tree, so this tree's private notes are neither read nor a valid target."""
    if not (ROOT / MANIFEST).is_file():
        pytest.skip("this tree publishes everything it holds")
    files = tree_files(ROOT)
    assert QUICKSTART in files and MANIFEST in files
    assert not [p for p in files if p.startswith(("private/", "docs/superpowers/"))]
    assert not [p for p in files if p.endswith("CLAUDE.md")]


# ---- the rule, on Markdown written here ------------------------------------------------

def _tree(directory: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = directory / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return directory


def test_a_link_to_a_file_that_is_not_there_is_named(tmp_path):
    root = _tree(tmp_path, {
        "README.md": "See [the guide](docs/guide.md) and [the other](docs/gone.md).\n",
        "docs/guide.md": "# Guide\n\n![a figure](figure.svg)\n",
    })
    assert link_problems(root) == [
        "README.md: docs/gone.md: no such file (docs/gone.md)",
        "docs/guide.md: figure.svg: no such file (docs/figure.svg)",
    ]


def test_a_fragment_must_be_an_anchor_of_the_file_it_names(tmp_path):
    root = _tree(tmp_path, {
        "README.md": ("# Top\n\n[ok](docs/guide.md#3-kbtoml) [ok](#top) "
                      "[ok](docs/guide.md#configuration-kbtoml) [ok](docs/guide.md#kept) "
                      "[ok](docs/guide.md#under_score-and-code_name)\n"
                      "[renamed](docs/guide.md#the-old-name) [here](#nowhere)\n"),
        "docs/guide.md": ("# Guide\n\n## 3. `kb.toml`\n\n## Configuration (kb.toml)\n\n"
                          '<a id="kept"></a>\n\n## _Under_score_ and `code_name`\n'),
    })
    assert link_problems(root) == [
        "README.md: docs/guide.md#the-old-name: no heading or anchor #the-old-name in "
        "docs/guide.md",
        "README.md: #nowhere: no heading or anchor #nowhere in README.md",
    ]


def test_headings_with_the_same_text_are_numbered(tmp_path):
    text = "# Notes\n\n## Options\n\n## Options\n\nOptions\n-------\n\n## Options-1\n"
    assert anchors(text) == {"notes", "options", "options-1", "options-2", "options-1-1"}
    root = _tree(tmp_path, {
        "a.md": text,
        "b.md": "[first](a.md#options) [second](a.md#options-1) [third](a.md#options-2) "
                "[fourth](a.md#options-3)\n",
    })
    assert link_problems(root) == [
        "b.md: a.md#options-3: no heading or anchor #options-3 in a.md"]


def test_the_slug_is_github_s():
    for heading, expected in (
            ("Try it in 5 minutes (demo data, no models)",
             "try-it-in-5-minutes-demo-data-no-models"),
            ("3. `kb.toml`", "3-kbtoml"),
            ("v0.1.0 — first public release", "v010--first-public-release"),
            ("Tests and CI", "tests-and-ci"),
            ("The `kb` command", "the-kb-command"),
            ("[Linked](other.md) heading", "linked-heading"),
            ("`KB_TEST_DATABASE_URL` is required", "kb_test_database_url-is-required"),
            ("Café déjà vu", "café-déjà-vu")):
        assert slug(heading) == expected, heading


def test_what_is_code_is_not_a_link(tmp_path):
    root = _tree(tmp_path, {
        "README.md": ("# Top\n\n```markdown\n[in a fence](gone.md)\n```\n\n"
                      "   ~~~\n   [in an indented fence](gone.md)\n   ~~~\n\n"
                      "Written as `[text](gone.md)` in a guide, or ``[a `tick`](gone.md)``.\n\n"
                      "<!-- [commented out](gone.md) -->\n\n"
                      "## A heading in a fence is no anchor\n\n```\n## Fenced\n```\n\n"
                      "[up](#fenced)\n"),
    })
    assert link_problems(root) == ["README.md: #fenced: no heading or anchor #fenced in README.md"]


def test_a_directory_that_holds_a_file_is_a_target(tmp_path):
    root = _tree(tmp_path, {
        "docs/index.md": ("[examples](../examples/) [vault](../examples/vault) "
                          "[the root](..) [empty](../nothing/)\n"),
        "examples/vault/note.md": "A note.\n",
    })
    (root / "nothing").mkdir()
    assert link_problems(root) == [
        "docs/index.md: ../nothing/: is not a file the tree publishes (nothing)"]


def test_a_target_with_a_scheme_is_skipped_and_never_fetched(tmp_path):
    root = _tree(tmp_path, {
        "README.md": ("[site](https://example.com/guide.md#nowhere) "
                      "[mail](mailto:someone@example.com) [cdn](//example.com/x.png) "
                      "<https://example.com> [local](guide.md)\n"),
    })
    report = check_links(root)
    assert report.problems == ["README.md: guide.md: no such file (guide.md)"]
    assert report.links == 1


def test_reference_definitions_and_html_links_are_read(tmp_path):
    root = _tree(tmp_path, {
        "README.md": ("# Top\n\nSee [the guide][guide] and [the recipe][recipe].\n\n"
                      "[guide]: docs/guide.md#setup\n[recipe]: <docs/recipe.md> \"Recipe\"\n"
                      "[^note]: gone.md is only a footnote's first word\n\n"
                      '<a href="docs/guide.md#set-up">here</a> <img src="docs/logo.svg">\n'
                      '[titled](docs/guide.md "The guide") '
                      "[spaced](<docs/my guide.md>) [encoded](docs/my%20guide.md)\n"),
        "docs/guide.md": "# Guide\n\n## Set up\n",
        "docs/my guide.md": "# Mine\n",
    })
    assert link_problems(root) == [
        "README.md: docs/guide.md#setup: no heading or anchor #setup in docs/guide.md",
        "README.md: docs/recipe.md: no such file (docs/recipe.md)",
        "README.md: docs/logo.svg: no such file (docs/logo.svg)",
    ]


def test_a_link_out_of_the_tree_is_a_problem(tmp_path):
    root = _tree(tmp_path / "tree", {"docs/a.md": "[up](../../outside.md) [root](/docs/a.md)\n"})
    (tmp_path / "outside.md").write_text("# Outside\n", encoding="utf-8")
    assert link_problems(root) == ["docs/a.md: ../../outside.md: leads outside the tree"]


def test_a_link_to_a_file_the_manifest_keeps_private_is_a_problem(tmp_path):
    """The file is on this disk, and the reader of the published tree does not have it."""
    pytest.importorskip("kb_core.publish.manifest")
    files = {
        "docs/guide.md": "[design](../private/design.md) [index](README.md) [ci](../ci.yml)\n",
        "docs/README.md": "# Docs\n",
        "private/design.md": "# Design\n\n[gone](nowhere.md)\n",
        "ci.yml": "jobs: {}\n",
    }
    root = _tree(tmp_path / "all", files)
    # With no manifest every file is published: the private note's own dead link is found.
    assert link_problems(root) == ["private/design.md: nowhere.md: no such file "
                                   "(private/nowhere.md)"]
    root = _tree(tmp_path / "some", {**files, MANIFEST: (
        '[publish]\nremote = "https://example.com/tree.git"\n\n'
        '[export]\ninclude = ["docs/**", "publish.manifest.toml"]\nexclude = []\n')})
    assert link_problems(root) == [
        "docs/guide.md: ../private/design.md: is not a file the tree publishes "
        "(private/design.md)",
        "docs/guide.md: ../ci.yml: is not a file the tree publishes (ci.yml)",
    ]


def test_a_git_work_tree_is_read_from_git_s_listing(tmp_path):
    """What an ignore rule hides is no file of the tree; without git the same directory
    is walked, and only the directories a checkout grows are left out."""
    root = _tree(tmp_path, {
        "README.md": "[notes](scratch/notes.md) [guide](guide.md)\n",
        "guide.md": "# Guide\n",
        "scratch/notes.md": "[gone](gone.md)\n",
        ".venv/lib/site-packages/vendored/README.md": "[gone](gone.md)\n",
        "node_modules/vendored/README.md": "[gone](gone.md)\n",
        ".gitignore": "scratch/\n.venv/\nnode_modules/\n",
    })
    walked = link_problems(root)
    assert walked == ["scratch/notes.md: gone.md: no such file (scratch/gone.md)"]

    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    done = subprocess.run(["git", "init", "-q"], cwd=root, env=env, capture_output=True)
    if done.returncode != 0:
        pytest.skip("git cannot make a repository here")
    assert link_problems(root) == [
        "README.md: scratch/notes.md: is not a file the tree publishes (scratch/notes.md)"]
