"""Integration test for the gateway against the real calc MCP server."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from waypoint.gateway.app import app


@pytest.fixture(scope="module")
def client():
    """Start the app (lifespan connects to the calc MCP server) for the module."""
    with TestClient(app) as c:
        yield c


def test_health_reports_calc_server(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "calc" in data["servers"]


def test_find_tools_returns_list(client):
    """find_tools returns a list (possibly empty on a 2-tool corpus where
    BM25's IDF is 0). The gateway endpoint works; retrieval quality is
    tested separately in test_bm25.py against a 4-tool fixture and in the
    benchmark eval."""
    r = client.post("/find_tools", json={"task": "add two numbers", "top_k": 5})
    assert r.status_code == 200
    assert isinstance(r.json()["tools"], list)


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