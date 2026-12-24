"""A minimal MCP server for Waypoint's Step 6 gateway test.

Exposes two tools:
- add(a, b): add two numbers
- echo(text): echo the text back

Run via stdio (default for MCPServer):
    python mcp_servers/calc_server.py
"""

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("calc")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@mcp.tool()
def echo(text: str) -> str:
    """Echo the given text back unchanged."""
    return text


if __name__ == "__main__":
    mcp.run()  # defaults to stdio transport