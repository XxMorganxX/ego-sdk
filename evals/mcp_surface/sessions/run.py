"""Run golden-set items as real headless Claude Code sessions against a running kb-mcp and
grade what each session COLLECTED. One arm per --arm NAME[=INSTRUCTIONS_FILE[,NOTE_FILE]]:
the first file replaces the server instructions, the second is appended to the description
of search_memories. An arm with neither is the server as it runs, so it is the control.

    python evals/mcp_surface/sessions/run.py SET.jsonl --arm control --arm skill=FILE \\
        --out DIR [--ids ms-001,ms-002] [--reps 2] [--model sonnet]

Run it with a Python that has `mcp` installed. Sessions see only the KB's read tools: no
user settings, no other MCP servers, no built-in tools. Results contain note ids and
answers, so --out must be outside the repository.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

RELAY = Path(__file__).with_name("relay.py")
PROMPT = ("You answer questions from the user's personal knowledge base, using the kb-mcp "
          "tools. Finish with a short, direct answer that names the notes it rests on.")


def session(item: dict, arm: str, instructions: str | None, rep: int, a) -> dict:
    out = Path(a.out).resolve()
    stem = f"{item['id']}.{arm}.{rep}"
    done = out / f"{stem}.json"
    if done.exists():
        return json.loads(done.read_text())
    log = out / f"{stem}.calls.jsonl"
    log.unlink(missing_ok=True)
    args = [str(RELAY), "--url", a.url, "--log", str(log)]
    for flag, f in zip(("--instructions", "--note"), (instructions or "").split(",")):
        if f:
            args += [flag, str(Path(f).resolve())]
    cfg = {"mcpServers": {"kb-mcp": {"command": sys.executable, "args": args}}}
    with tempfile.TemporaryDirectory() as cwd:
        p = subprocess.run(
            ["claude", "-p", item["request"], "--model", a.model, "--output-format", "json",
             "--append-system-prompt", PROMPT, "--setting-sources", "", "--tools", "",
             "--strict-mcp-config", "--mcp-config", json.dumps(cfg),
             "--allowedTools", "mcp__kb-mcp", "--no-session-persistence"],
            cwd=cwd, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    try:
        res = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"id": item["id"], "arm": arm, "rep": rep, "failed": (p.stderr or p.stdout)[:300]}
    if res.get("is_error"):
        return {"id": item["id"], "arm": arm, "rep": rep, "failed": str(res.get("result"))[:300]}
    calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    must = {m["id"] for m in item["expected"]["memories"] if m["must"]}
    seen = {i for c in calls for i in c["ids"]}
    neg = {n["id"] for n in item.get("negatives", [])}
    row = {
        "id": item["id"], "arm": arm, "rep": rep,
        "recall": len(must & seen) / len(must) if must else None,
        "negatives_seen": len(neg & seen), "calls": len(calls),
        "kb_bytes": sum(c["bytes"] for c in calls),
        "errors": sum(bool(c["error"]) for c in calls),
        "tools": [c["tool"] for c in calls], "turns": res.get("num_turns"),
        "seconds": round(res.get("duration_ms", 0) / 1000, 1),
        "cost_usd": res.get("total_cost_usd"), "answer": res.get("result")}
    done.write_text(json.dumps(row))
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("set")
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--model", default="sonnet")
    p.add_argument("--url", default="http://127.0.0.1:3000/mcp")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    items = [json.loads(x) for x in Path(a.set).read_text().splitlines() if x.strip()]
    if a.ids:
        items = [i for i in items if i["id"] in a.ids.split(",")]
    arms = [(x.partition("=")[0], x.partition("=")[2] or None) for x in a.arm]
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda t: session(*t, a),
                           [(i, n, f, r) for i in items for r in range(a.reps) for n, f in arms]))
    for r in rows:
        if "failed" in r:
            print("FAILED", r["id"], r["arm"], r["failed"])
        else:
            print(r["id"], r["arm"], r["rep"], "recall", r["recall"], "calls", r["calls"],
                  "KB", r["kb_bytes"] // 1024, "s", r["seconds"], ">".join(r["tools"]))
    for n, _ in arms:
        ok = [r for r in rows if r["arm"] == n and "failed" not in r]
        if not ok:
            continue
        rec = [r["recall"] for r in ok if r["recall"] is not None]
        print(f"\n{n}: n={len(ok)} recall={st.mean(rec) if rec else float('nan'):.3f} "
              f"full={sum(x == 1 for x in rec)}/{len(rec)} "
              f"negatives={sum(r['negatives_seen'] for r in ok)} "
              + " ".join(f"{k}={st.mean(r[k] for r in ok):.4g}"
                         for k in ("calls", "kb_bytes", "seconds", "cost_usd", "errors")))


if __name__ == "__main__":
    main()
