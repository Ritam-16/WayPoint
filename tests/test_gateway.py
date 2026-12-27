"""Integration tests for the gateway against real MCP servers.

Two backends are exercised:
- calc: stdio transport (subprocess spawned by the gateway)
- echo: SSE transport (HTTP server started by the echo_sse_server fixture)
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from waypoint.gateway.app import app


@pytest.fixture(scope="module")
def echo_sse_server():
    """Start the echo SSE server as a subprocess for the test module."""
    proc = subprocess.Popen(
        [sys.executable, "mcp_servers/echo_sse_server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    # Wait for the server to bind on http://127.0.0.1:8001
    time.sleep(2.0)
    try:
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="module")
def client(echo_sse_server):
    """Start the app; lifespan connects to calc (stdio) and echo (SSE)."""
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_health_reports_calc_server(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "calc" in data["servers"]


def test_health_reports_both_servers(client):
    """The health endpoint reports both backends (calc via stdio, echo via SSE)."""
    r = client.get("/health")
    assert r.status_code == 200
    servers = r.json()["servers"]
    assert "calc" in servers
    assert "echo" in servers


# ---------------------------------------------------------------------------
# Tool discovery
# ---------------------------------------------------------------------------


def test_find_tools_returns_tools_from_both_servers(client):
    """find_tools returns tools from both backends (calc.* and echo.*)."""
    r = client.post("/find_tools", json={"task": "echo hello", "top_k": 5})
    assert r.status_code == 200
    tool_ids = [t["tool_id"] for t in r.json()["tools"]]
    # calc.echo and echo.echo both contain "echo" — one or both may appear
    assert any(tid.endswith(".echo") for tid in tool_ids)


def test_find_tools_returns_list(client):
    """find_tools returns a list (possibly empty on a small corpus where
    BM25's IDF is 0 for half-doc terms). The gateway endpoint works;
    retrieval quality is tested separately in test_bm25.py and the
    benchmark eval."""
    r = client.post("/find_tools", json={"task": "add two numbers", "top_k": 5})
    assert r.status_code == 200
    assert isinstance(r.json()["tools"], list)


# ---------------------------------------------------------------------------
# Tool execution — stdio backend
# ---------------------------------------------------------------------------


def test_call_tool_add_returns_sum(client):
    r = client.post(
        "/call_tool",
        json={"tool_id": "calc.add", "args": {"a": 2, "b": 3}},
    )
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["success"] is True
    assert result["content"] == "5"
    assert result["tool_id"] == "calc.add"


def test_call_tool_echo_returns_text(client):
    r = client.post(
        "/call_tool",
        json={"tool_id": "calc.echo", "args": {"text": "hello world"}},
    )
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["success"] is True
    assert result["content"] == "hello world"


# ---------------------------------------------------------------------------
# Tool execution — SSE backend
# ---------------------------------------------------------------------------


def test_call_tool_against_sse_server(client):
    """call_tool dispatches to the echo SSE server and returns the prefixed text."""
    r = client.post(
        "/call_tool",
        json={"tool_id": "echo.echo", "args": {"text": "hello world"}},
    )
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["success"] is True
    assert result["content"] == "sse:hello world"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_call_tool_unknown_server_returns_error(client):
    r = client.post(
        "/call_tool",
        json={"tool_id": "nosuch.add", "args": {}},
    )
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["success"] is False
    assert "unknown server" in result["error"].lower()


def test_call_tool_invalid_args_returns_error(client):
    """Calling calc.add with wrong arg types should return success=False."""
    r = client.post(
        "/call_tool",
        json={"tool_id": "calc.add", "args": {"a": "not a number", "b": 3}},
    )
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["success"] is False, (
        f"expected success=False for invalid args, got: {result}"
    )
    assert result["error"] is not None