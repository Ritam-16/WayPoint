"""Minimal MCP server over SSE (HTTP) transport — the second backend.

Exposes one tool:
- echo(text): echo the text back with an "sse:" prefix

Run via SSE (HTTP):
    python mcp_servers/echo_sse_server.py
    # Listens on http://127.0.0.1:8001/sse
"""

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("echo")


@mcp.tool()
def echo(text: str) -> str:
    """Echo the given text back with an SSE prefix."""
    return f"sse:{text}"


if __name__ == "__main__":
    import uvicorn

    app = mcp.sse_app()
    uvicorn.run(app, host="127.0.0.1", port=8001)