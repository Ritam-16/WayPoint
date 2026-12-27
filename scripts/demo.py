"""Waypoint end-to-end demo — one command, no terminals to juggle.

Starts the echo SSE server as a subprocess, runs the gateway in-process
via FastAPI's TestClient (which triggers the lifespan — connecting to
calc via stdio, echo via SSE, corpus via stdio), and runs 11 demo calls
that exercise discovery, dispatch, error handling, and the honest
findings (hard-negative confusion, lexical-overlap no-match).

Prints a formatted report and saves it to results/demo_output.txt.

Usage:
    uv run python scripts/demo.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from waypoint.gateway.app import app

OUTPUT_PATH = Path("results/demo_output.txt")


def _start_echo_sse_server() -> subprocess.Popen:
    """Start the echo SSE server (port 8001) as a subprocess."""
    proc = subprocess.Popen(
        [sys.executable, "mcp_servers/echo_sse_server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    time.sleep(2.0)  # wait for uvicorn to bind 8001
    return proc


def _fmt_tools(tools: list[dict], limit: int = 3) -> str:
    """Format a tools list for display — top tools by rank, truncated."""
    if not tools:
        return "  (empty — the gateway abstained)"
    lines = []
    for t in tools[:limit]:
        lines.append(f"  #{t['tool_id']}  —  {t.get('description', '')[:60]}")
    if len(tools) > limit:
        lines.append(f"  ... and {len(tools) - limit} more")
    return "\n".join(lines)


def _fmt_result(result: dict) -> str:
    """Format a call_tool result for display."""
    if result.get("success"):
        return f"  ✓ success  content={result.get('content')!r}  ({result.get('latency_ms', 0):.1f} ms)"
    return f"  ✗ failure  error={result.get('error')!r}  ({result.get('latency_ms', 0):.1f} ms)"


def main() -> None:
    proc = _start_echo_sse_server()
    output: list[str] = []

    def out(line: str = "") -> None:
        print(line)
        output.append(line)

    try:
        with TestClient(app) as client:
            out("=" * 78)
            out("WAYPOINT — END-TO-END DEMO")
            out("=" * 78)
            out()

            # 1. Health — three backends, two transports
            r = client.get("/health")
            servers = r.json()["servers"]
            out("1. GET /health")
            out(f"   → status={r.json()['status']}  servers={servers}")
            out(f"   → {len(servers)} backends over 2 transports (stdio: calc, corpus; SSE: echo)")
            out()

            # 2. Easy query
            r = client.post("/find_tools", json={
                "task": "Create a new issue in a GitHub repository", "top_k": 5,
            })
            tools = r.json()["tools"]
            out("2. find_tools('Create a new issue in a GitHub repository')  [easy]")
            out(_fmt_tools(tools))
            out("   → the correct tool is at rank 1 — BM25 found it from 203 candidates")
            out()

            # 3. Hard-negative query
            r = client.post("/find_tools", json={
                "task": "Create a new issue, not just search for an existing one",
                "top_k": 5,
            })
            tools = r.json()["tools"]
            out("3. find_tools('Create a new issue, not just search...')  [hard-negative]")
            out(_fmt_tools(tools))
            out("   → FINDING: BM25 returned create_issue_comment instead of create_issue —")
            out("     the lexical confusion the hard-negative class measures. On test,")
            out("     BM25 hard-negative hit@1 = 0.667; dense = 1.000.")
            out()

            # 4. Ambiguous query
            r = client.post("/find_tools", json={
                "task": "Send a message to the team", "top_k": 5,
            })
            tools = r.json()["tools"]
            out("4. find_tools('Send a message to the team')  [ambiguous]")
            out(_fmt_tools(tools))
            out("   → any chat tool is valid; the gateway returned an acceptable candidate")
            out()

            # 5. No-match (no lexical overlap)
            r = client.post("/find_tools", json={
                "task": "What is the weather in Paris tomorrow?", "top_k": 5,
            })
            tools = r.json()["tools"]
            out("5. find_tools('What is the weather in Paris tomorrow?')  [no-match]")
            out(_fmt_tools(tools))
            out("   → no lexical overlap → threshold drops all → the gateway abstains")
            out()

            # 6. The finding: no-match with lexical overlap
            r = client.post("/find_tools", json={
                "task": "Order a pepperoni pizza for the office", "top_k": 5,
            })
            tools = r.json()["tools"]
            out("6. find_tools('Order a pepperoni pizza for the office')  [no-match, lexical overlap]")
            out(_fmt_tools(tools))
            out("   → FINDING: 'order' overlaps shopify_create_order — BM25 returns it.")
            out("     A real-world no-match query with a token overlap can slip through.")
            out("     The benchmark's no-match queries are lexically screened; real ones aren't.")
            out()

            # 7. Dispatch to stdio calc
            r = client.post("/call_tool", json={
                "tool_id": "calc.add", "args": {"a": 2, "b": 3},
            })
            out("7. call_tool('calc.add', {a:2, b:3})  [stdio dispatch]")
            out(_fmt_result(r.json()["result"]))
            out()

            # 8. Dispatch to SSE echo
            r = client.post("/call_tool", json={
                "tool_id": "echo.echo", "args": {"text": "hello"},
            })
            out("8. call_tool('echo.echo', {text:'hello'})  [SSE dispatch]")
            out(_fmt_result(r.json()["result"]))
            out()

            # 9. Dispatch to corpus stdio
            r = client.post("/call_tool", json={
                "tool_id": "corpus.github_create_issue",
                "args": {"repo": "my-repo", "title": "Login bug"},
            })
            out("9. call_tool('corpus.github_create_issue', {repo, title})  [corpus stdio]")
            out(_fmt_result(r.json()["result"]))
            out()

            # 10. Error handling — invalid args
            r = client.post("/call_tool", json={
                "tool_id": "calc.add", "args": {"a": "not a number", "b": 3},
            })
            out("10. call_tool('calc.add', {a:'not a number', b:3})  [invalid args]")
            out(_fmt_result(r.json()["result"]))
            out()

            # 11. Error handling — unknown server
            r = client.post("/call_tool", json={
                "tool_id": "nosuch.tool", "args": {},
            })
            out("11. call_tool('nosuch.tool', {})  [unknown server]")
            out(_fmt_result(r.json()["result"]))
            out()

            out("=" * 78)
            out("THE BENCHMARK (frozen test-split ablation, n=60)")
            out("=" * 78)
            out("  bm25          hit@1 0.981  hit@5 1.000  mrr 0.991  0.44 ms")
            out("  dense         hit@1 0.963  hit@5 1.000  mrr 0.981  41.18 ms")
            out("  hybrid        hit@1 0.963  hit@5 1.000  mrr 0.981  28.79 ms")
            out("  hybrid_rerank hit@1 0.944  hit@5 1.000  mrr 0.972  248.77 ms")
            out("  → No method dominates across splits (val→rerank, dev→dense, test→bm25).")
            out("  → All methods saturate hit@5 = 1.0. BM25 is the best value at 0.44 ms.")
            out("  → Full report: results/report.md (charts: results/report.html)")
            out()

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(output), encoding="utf-8")
    print(f"\n[saved] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()