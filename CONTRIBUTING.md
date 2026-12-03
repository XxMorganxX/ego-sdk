# Contributing to ego-OS

Thanks for taking a look. Issues, bug reports, questions and pull requests are all
welcome. Please read [How this repository works](#how-this-repository-works) first,
because pull requests don't take the usual path yet. Everyone taking part follows the
[Code of Conduct](CODE_OF_CONDUCT.md).

## How this repository works

This repository holds the engine of ego-OS as an SDK: the packages an application
installs to embed it. For now it is **generated**. The engine is still developed in
ego-OS's private upstream repository, and every commit here is an `export:` snapshot of
the engine packages at one upstream commit. The `ego-OS <sha>` in a commit's message
refers to that private history.

- **Issues** are the main conversation surface and work normally.
- **Pull requests** are welcome but are not merged with the merge button. See
  [What happens to your PR](#what-happens-to-your-pr).
- History is snapshot-based: `git blame` spans whole export commits.

This is the arrangement for now. The plan is for the engine's development to move to
this repository, and this page will change when it does.

## Running the tests

The [README](README.md#running-the-tests) says what the suites need and lists the
script each CI job runs. Running a script here runs the same check CI runs. To work on
one package, run `uv run --locked pytest` in its directory.

## Ground rules

- `scripts/ci/lint.sh` must pass, and CI must be green.
- Add a test for new behaviour, and keep to the surrounding style.
- No personal data in code, fixtures or docs. Invent names and content; don't rename
  real data.
- If you add, move or remove an LLM call, update `docs/llm-inference-map.md` in the
  same change.
- Security issues go through private vulnerability reporting, not issues: see
  [SECURITY.md](SECURITY.md).

## What happens to your PR

1. A maintainer reviews it here, in the PR thread.
2. If it is accepted, the maintainer applies the change in the upstream repository.
3. The next export brings it here in an `export:` commit.
4. Your PR is then **closed, not merged**, with a link to that commit.

Some changes a maintainer re-does by hand instead of applying your patch, so open an
issue first for these:

- dependencies and lockfiles;
- the CI workflow and the scripts under `scripts/ci/`;
- the files the export writes at the top of this repository: `README.md`,
  `CONTRIBUTING.md` and `.gitignore`.

Contributions are licensed under the Apache License 2.0, as section 5 of the
[license](LICENSE) describes.
