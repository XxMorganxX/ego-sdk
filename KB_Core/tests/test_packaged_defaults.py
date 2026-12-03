"""The default routing, enrichment passes, prompts and schemas ship inside the wheel, and
one fallback order finds them from any working directory.

Counts are computed from the files they describe, never written as literals, so a pass,
prompt or schema added to the engine cannot break these tests."""
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from kb_core import defaults
from kb_core.inference_routing import TASKS, RoutingError, load_routing
from kb_core.ingest.llm import load_passes
from kb_core.prompts import prompts_base_dir

ROOT = Path(__file__).resolve().parents[1]
N_PASSES = len(tomllib.loads((ROOT / "enrichment.toml").read_text(encoding="utf-8"))["pass"])


def _locate(env=None, explicit=None):
    return defaults.locate("inference.toml", {} if env is None else env,
                           "KB_INFERENCE_ROUTING", explicit=explicit)


def _tracked(directory: str) -> set[str]:
    """The files under `directory` (relative to the project root) that belong in a wheel:
    the ones git tracks.

    The build backend fills a force-included directory from disk. It does not consult git,
    so a file that is merely lying in `prompts/` or `schemas/` (a draft prompt, an editor
    backup, a personal variant) would ship in any wheel built from that tree, and it would
    do so without ever passing the publication scans, which read tracked files only. The
    tracked set is therefore the expectation. Where there is no git checkout to ask (an
    unpacked source archive), what is on disk is all there is to compare with."""
    try:
        listed = subprocess.run(["git", "ls-files", "-z", "--", directory], cwd=ROOT,
                                check=True, capture_output=True).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        listed = ""
    names = {name for name in listed.split("\0") if name}
    if not names:
        names = {path.relative_to(ROOT).as_posix()
                 for path in (ROOT / directory).rglob("*") if path.is_file()}
    return names


def test_wheel_contains_the_default_files(tmp_path):
    out = tmp_path / "wheel"
    subprocess.run([sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(out)],
                   cwd=ROOT, check=True, capture_output=True)
    (wheel,) = out.glob("ego_os_core-*.whl")
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        want = {"kb_core/_defaults/inference.toml", "kb_core/_defaults/enrichment.toml",
                "kb_core/_defaults/policy.toml.example"}
        want |= {f"kb_core/_defaults/{name}" for name in _tracked("prompts") | _tracked("schemas")}
        assert want <= names
        # The listings found files: an empty set would make the checks here vacuous.
        assert any(n.startswith("kb_core/_defaults/prompts/") and n.endswith(".md") for n in want)
        assert any(n.startswith("kb_core/_defaults/schemas/") and n.endswith(".json")
                   for n in want)
        shipped = {n for n in names
                   if n.startswith("kb_core/_defaults/") and not n.endswith("/")}
        # Nothing else rides along: no sources file, no tenant profile, no per-install
        # policy, and no file under prompts/ or schemas/ that git does not track.
        assert shipped == want, sorted(shipped ^ want)
        assert not any("sources" in n or "tenant" in n for n in shipped)
        assert z.read("kb_core/_defaults/inference.toml") == (ROOT / "inference.toml").read_bytes()
        assert "kb_core/config/loader.py" in names and "kb_core/defaults.py" in names
        assert "kb_core/engine.py" in names


def test_nothing_is_duplicated_in_the_tree():
    # The wheel is filled from the single copies at the project root. A second copy under
    # src/ would drift from them, and would make a checkout look like an installed wheel.
    assert not (ROOT / "src" / "kb_core" / "_defaults").exists()


def test_locate_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    packaged = tmp_path / "pkg"
    packaged.mkdir()
    (packaged / "inference.toml").write_text("p")
    checkout = tmp_path / "co"
    checkout.mkdir()
    (checkout / "inference.toml").write_text("c")
    monkeypatch.setattr(defaults, "packaged_dir", lambda: packaged)
    monkeypatch.setattr(defaults, "checkout_dir", lambda: checkout)

    assert _locate() == str(packaged / "inference.toml")
    monkeypatch.setattr(defaults, "packaged_dir", lambda: None)
    assert _locate() == str(checkout / "inference.toml")
    (tmp_path / "inference.toml").write_text("w")
    assert _locate() == "inference.toml"
    assert _locate({"KB_INFERENCE_ROUTING": "/named.toml"}) == "/named.toml"
    # A variable that is present but empty still decides: it is not "unset".
    assert _locate({"KB_INFERENCE_ROUTING": ""}) == ""
    assert _locate({"KB_INFERENCE_ROUTING": "/named.toml"}, explicit="/given.toml") == "/given.toml"


def test_nothing_anywhere_keeps_the_old_spelling(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(defaults, "packaged_dir", lambda: None)
    monkeypatch.setattr(defaults, "checkout_dir", lambda: None)
    assert defaults.locate("inference.toml", {}, "KB_INFERENCE_ROUTING") == "inference.toml"
    with pytest.raises(RoutingError, match="inference routing file not found: inference.toml"):
        load_routing({})
    # A relative path that is missing names the directory it was looked for in: services
    # run from different directories, and "inference.toml" alone does not say which.
    with pytest.raises(RoutingError) as missing:
        load_routing({})
    assert f"(looked in {Path.cwd()})" in str(missing.value)
    with pytest.raises(RoutingError) as absolute:
        load_routing({"KB_INFERENCE_ROUTING": str(tmp_path / "absent.toml")})
    assert "looked in" not in str(absolute.value)
    assert load_passes({}) == []
    assert prompts_base_dir({}) == (tmp_path / "prompts").resolve()


def test_variable_naming_a_missing_file_does_not_fall_through(tmp_path, monkeypatch):
    # The checkout copies exist and must not be used: a variable that names a missing file
    # keeps its old result instead of quietly loading some other file.
    monkeypatch.chdir(tmp_path)
    assert defaults.checkout_dir() == ROOT and (ROOT / "enrichment.toml").is_file()
    missing = str(tmp_path / "none" / "enrichment.toml")
    assert load_passes({"KB_ENRICHMENT_CONFIG": missing}) == []
    with pytest.raises(RoutingError, match="none"):
        load_routing({"KB_INFERENCE_ROUTING": str(tmp_path / "none.toml")})
    assert (prompts_base_dir({"KB_ENRICHMENT_CONFIG": str(tmp_path / "cfg" / "enrichment.toml")})
            == (tmp_path / "cfg" / "prompts").resolve())


def test_a_bare_working_directory_loads_routing_passes_prompts_and_schemas(tmp_path):
    code = ("from kb_core.inference_routing import load_routing, TASKS\n"
            "from kb_core.ingest.llm import load_passes\n"
            "from kb_core.prompts import prompts_base_dir, shipped_prompt\n"
            "r = load_routing(); assert set(r) == set(TASKS)\n"
            f"p = load_passes(); assert len(p) == {N_PASSES} and all(x.system for x in p)\n"
            "assert any(x.schema for x in p)\n"
            "assert (prompts_base_dir() / 'meaning_judge.system.md').is_file()\n"
            "assert shipped_prompt('meaning_judge.system.md')\n"
            "print('ok')\n")
    env = {k: v for k, v in os.environ.items()
           if k not in ("KB_INFERENCE_ROUTING", "KB_ENRICHMENT_CONFIG", "KB_POLICY_CONFIG",
                        "KB_TENANT")}
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_the_packaged_copy_serves_all_four_kinds(tmp_path, monkeypatch):
    pkg = tmp_path / "site" / "kb_core" / "_defaults"
    pkg.mkdir(parents=True)
    for name in ("inference.toml", "enrichment.toml"):
        shutil.copy(ROOT / name, pkg / name)
    for name in ("prompts", "schemas"):
        shutil.copytree(ROOT / name, pkg / name)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(defaults, "packaged_dir", lambda: pkg)
    monkeypatch.setattr(defaults, "checkout_dir", lambda: None)

    assert set(load_routing({})) == set(TASKS)
    passes = load_passes({})
    assert len(passes) == N_PASSES and any(p.schema for p in passes)
    assert prompts_base_dir({}) == (pkg / "prompts").resolve()


def test_a_working_directory_file_still_wins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "enrichment.toml").write_text("")
    assert load_passes({}) == []
    assert prompts_base_dir({}) == (tmp_path / "prompts").resolve()


def test_packaged_dir_is_none_in_a_checkout_and_checkout_dir_is_the_project_root():
    # An editable install also leaves a _defaults copy in site-packages (the build backend
    # force-includes it into the editable wheel). It is not this package and is never read.
    assert defaults.packaged_dir() is None and defaults.checkout_dir() == ROOT


def test_the_packaged_list_is_the_wheel_table():
    # `defaults.PACKAGED` says what the wheel carries; the build is told what to carry by
    # the force-include table. Two lists of the same thing drift unless one is held to
    # the other, so a default file added to the table is added to the constant too.
    force = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert set(defaults.PACKAGED) == set(force)
    assert len(defaults.PACKAGED) == len(set(defaults.PACKAGED))
    for name, target in force.items():
        assert target == f"kb_core/_defaults/{name}"


def _own_enrichment_file(tmp_path, text=""):
    """An enrichment file an install keeps in a directory of its own, with nothing beside
    it, and the environment that names it."""
    directory = tmp_path / "install"
    directory.mkdir()
    (directory / "enrichment.toml").write_text(text, encoding="utf-8")
    return directory, {"KB_ENRICHMENT_CONFIG": str(directory / "enrichment.toml")}


def test_a_prompt_the_install_did_not_bring_is_the_shipped_one(tmp_path):
    # The meaning judge and the concept labeller are read from code, whatever the
    # enrichment file holds. An install that names a file of its own and copies no prompt
    # beside it must still find them, or its ingest daemon stops at start-up.
    from kb_core.concept_judge import SYSTEM_FILE as CONCEPT
    from kb_core.meaning_judge import SYSTEM_FILE as MEANING
    from kb_core.policy import DEFAULT_POLICY, PolicyError
    from kb_core.prompts import PromptResolver

    directory, env = _own_enrichment_file(tmp_path)
    base = prompts_base_dir(env)
    assert base == (directory / "prompts").resolve() and not base.exists()

    own = PromptResolver(DEFAULT_POLICY, base)
    shipped = PromptResolver(DEFAULT_POLICY, ROOT / "prompts")
    for name in (MEANING, CONCEPT):
        assert own.path_for(name) == ROOT / "prompts" / name
        assert own.load(name) == shipped.load(name)

    # A prompt the install does bring is the one read, and the rest stay the shipped ones.
    base.mkdir()
    (base / MEANING).write_text("the install's own judge", encoding="utf-8")
    assert own.path_for(MEANING) == base / MEANING
    assert own.load(MEANING) == "the install's own judge"
    assert own.load(CONCEPT) == shipped.load(CONCEPT)

    # A name nobody has is still refused, and the refusal names the install's directory.
    with pytest.raises(PolicyError, match="absent.system.md") as refused:
        own.load("absent.system.md")
    assert str(base) in str(refused.value)


def test_a_pass_may_name_shipped_files_from_an_enrichment_file_kept_elsewhere(tmp_path):
    shipped_passes = {p.name: p for p in load_passes(
        {"KB_ENRICHMENT_CONFIG": str(ROOT / "enrichment.toml")})}
    table = next(p for p in tomllib.loads((ROOT / "enrichment.toml").read_text(
        encoding="utf-8"))["pass"] if p.get("schema_file") and p.get("system_file"))
    lines = ["[[pass]]"] + [f"{key} = {json.dumps(value)}" for key, value in table.items()]
    directory, env = _own_enrichment_file(tmp_path, "\n".join(lines) + "\n")

    (only,) = load_passes(env)
    want = shipped_passes[table["name"]]
    assert (only.system, only.user, only.schema) == (want.system, want.user, want.schema)
    assert only.system and only.schema

    # The install's own schema, once it is there, is the one loaded.
    own = directory / table["schema_file"]
    own.parent.mkdir(parents=True)
    own.write_text('{"type": "object", "title": "the install\'s own"}', encoding="utf-8")
    (only,) = load_passes(env)
    assert only.schema == {"type": "object", "title": "the install's own"}

    # A file that is in neither place is the error it was, naming the install's path.
    (directory / "enrichment.toml").write_text(
        '[[pass]]\nname = "entity_gate"\nsystem = "s"\nuser = "u"\n'
        'schema_file = "schemas/absent.json"\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="absent.json") as missing:
        load_passes(env)
    assert str(directory) in str(missing.value)


def test_shipped_answers_only_for_a_file_inside_the_defaults(tmp_path, monkeypatch):
    assert defaults.shipped("prompts/meaning_judge.system.md") == (
        ROOT / "prompts" / "meaning_judge.system.md")
    assert defaults.shipped("prompts/absent.md") is None
    # A directory is not a file, and a path that leaves the defaults has no shipped copy
    # even when a file is there: what lies beside the defaults is not a default.
    assert defaults.shipped("prompts") is None
    assert (ROOT / "pyproject.toml").is_file()
    assert defaults.shipped("prompts/../pyproject.toml") is None
    assert defaults.shipped(str(ROOT / "enrichment.toml")) is None
    # Nor does a file that lies at the root of a checkout: only prompts and schemas are
    # answered, so a checkout answers what a wheel, whose root holds nothing else, would.
    assert (ROOT / "README.md").is_file()
    assert defaults.shipped("pyproject.toml") is None
    assert defaults.shipped("README.md") is None
    assert defaults.shipped("policy.toml.example") is None
    assert defaults.shipped("enrichment.toml") is None

    # The packaged copy comes before the checkout's, as it does for `locate`.
    packaged = tmp_path / "pkg"
    (packaged / "prompts").mkdir(parents=True)
    (packaged / "prompts" / "meaning_judge.system.md").write_text("packaged")
    monkeypatch.setattr(defaults, "packaged_dir", lambda: packaged)
    assert defaults.shipped("prompts/meaning_judge.system.md") == (
        packaged / "prompts" / "meaning_judge.system.md")
    monkeypatch.setattr(defaults, "checkout_dir", lambda: None)
    assert defaults.shipped("schemas/entity_gate.json") is None
