"""A `kb.toml` that relocates the routing file, for the tests that pin one rule: every
router an install builds is routed by the file its `kb.toml` names.

The mistake these tests exist for is a router built from the process environment in a
process whose `kb.toml` sets `[files] inference`. The engine's view of the environment
carries the relocated path; the process environment does not, so such a router quietly
loads the default file and can send a task to a provider the install never chose."""
import os

from kb_core.inference_routing import TASKS, load_routing


def relocate_routing(tmp_path, monkeypatch) -> str:
    """Write a `kb.toml` whose `[files] inference` names a routing file that sends every
    task to `local`, and make it this process's config. The process environment names no
    routing file, so anything that reads it gets the default one instead. The config
    turns the LLM passes on, which a `kb.toml` has to say: this host's passes are what
    the routing is read for.

    Returns the routing file's path, as the config resolves it."""
    routing = tmp_path / "inference.host.toml"
    routing.write_text("".join(f'[task.{name}]\nprovider = "local"\n' for name in TASKS))
    config = tmp_path / "kb.toml"
    config.write_text('[database]\nschema = "public"\n'
                      '[enrichment]\nllm_passes = true\n'
                      '[files]\ninference = "inference.host.toml"\n')
    monkeypatch.delenv("KB_INFERENCE_ROUTING", raising=False)
    monkeypatch.delenv("KB_TENANT", raising=False)
    monkeypatch.setenv("KB_CONFIG", str(config))
    path = str(routing.resolve())
    # The premise of every test that uses this: the two files give different answers.
    assert load_routing(path=path) != load_routing(os.environ)
    return path


def record_routers(monkeypatch, module) -> list:
    """Replace `module.InferenceRouter` with the real class, recording each router built.
    A test then asserts on `router.routes`: what the router actually read."""
    built: list = []
    real = module.InferenceRouter

    def recording(*args, **kwargs):
        built.append(real(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(module, "InferenceRouter", recording)
    return built
