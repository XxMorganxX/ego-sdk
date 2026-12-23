"""The engine's shared memory modules import without the MCP server or the HTTP stack.

`kb_core.memories.framing` and `kb_core.memories.query` hold what the MCP server and the
engine's own memory API share, and the package itself is that API: `Memories`, its async
form `AsyncMemories`, their types and their errors, which `ego_os` exports. All of it belongs to the headless install, so
importing it, or using it through `ego_os`, must load none of the MCP server, the MCP
library, FastAPI, starlette, uvicorn or anyio.

This suite's environment has every one of those installed (KB_Core's has none of them), so
here the check can fail: an import added to either module that pulls one in shows up in
the subprocess's `sys.modules`. The first test proves the check sees such an import.
"""
import json
import subprocess
import sys

FORBIDDEN = ("kb_mcp", "mcp", "fastapi", "starlette", "uvicorn", "anyio")


def _loaded_after(imports: str) -> list:
    code = (f"import json, sys\n{imports}\n"
            f"print(json.dumps(sorted({{m.split('.')[0] for m in sys.modules}}"
            f" & {set(FORBIDDEN)!r})))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, timeout=120)
    return json.loads(out.stdout)


def test_every_forbidden_package_is_installed_here_so_the_check_can_fail():
    loaded = _loaded_after("import kb_mcp.server, fastapi, starlette, uvicorn, anyio, mcp")
    assert loaded == sorted(FORBIDDEN)


def test_the_shared_memory_modules_load_no_server_code():
    assert _loaded_after("import kb_core.memories.framing, kb_core.memories.query") == []
    assert _loaded_after("import kb_core.memories") == []


def test_the_memory_api_loads_no_server_code():
    """The whole API, by every way a host reaches it: the package, each of its modules,
    and the names `ego_os` exports, each loaded the way a host loads it."""
    assert _loaded_after(
        "import kb_core.memories.facade, kb_core.memories.types, kb_core.memories.errors") == []
    assert _loaded_after("from kb_core.memories import Memories, Memory, StartupError") == []
    assert _loaded_after(
        "import ego_os\n"
        "for name in ego_os.__all__:\n"
        "    if ego_os._NAMES[name] == 'kb_core.memories':\n"
        "        getattr(ego_os, name)\n"
        "assert ego_os.Memories.__module__ == 'kb_core.memories.facade'") == []


def test_the_async_form_loads_no_server_code():
    """`AsyncMemories` runs the verbs on asyncio and the standard library's threads: it
    needs neither anyio, which the server stack brings, nor anything of the server."""
    assert _loaded_after("import kb_core.memories.aio") == []
    assert _loaded_after(
        "import inspect\n"
        "from ego_os import AsyncMemories\n"
        "assert AsyncMemories.__module__ == 'kb_core.memories.aio'\n"
        "assert inspect.iscoroutinefunction(AsyncMemories.search)") == []
