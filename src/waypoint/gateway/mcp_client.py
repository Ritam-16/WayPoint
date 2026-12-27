"""MCP SDK client pool for the gateway.

Manages connections to backend MCP servers over two transports:
- stdio: subprocess spawned by the gateway (calc server)
- sse: HTTP SSE server (echo server on port 8001)

Each server runs in its own dedicated asyncio task that holds the transport
context open. This satisfies anyio's task-affinity requirement: the task
that enters a context must be the one that exits it.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Self

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client

from waypoint.corpus.schema import CallResult, Tool


class MCPClientPool:
    """Pool of MCP client sessions, one per backend server."""

    def __init__(self, config: dict) -> None:
        self._config = config
        self._sessions: dict[str, ClientSession] = {}
        self._server_tasks: dict[str, asyncio.Task] = {}
        self._tools_by_server: dict[str, list[Tool]] = {}

    @classmethod
    def from_config(cls, config_path: Path) -> Self:
        """Load pool config from a JSON file."""
        config = json.loads(config_path.read_text())
        return cls(config)

    async def __aenter__(self) -> Self:
        await self._connect_all()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        """Cancel all server tasks and wait for them to finish."""
        for task in self._server_tasks.values():
            task.cancel()
        for task in self._server_tasks.values():
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._server_tasks.clear()
        self._sessions.clear()

    async def _connect_all(self) -> None:
        """Spawn and connect to every configured backend.

        Each server runs in its own dedicated asyncio task that enters the
        transport context, initializes the ClientSession, stores the
        session, and then waits forever (until cancelled by __aexit__).

        Supports both transports:
        - stdio: StdioServerParameters(command=sys.executable, args=[...])
        - sse: sse_client(url) where url is the SSE endpoint (e.g. /sse)
        """
        for server_name, spec in self._config["servers"].items():
            transport = spec.get("transport", "stdio")
            if transport not in ("stdio", "sse"):
                raise NotImplementedError(
                    f"transport {transport!r} not supported; use 'stdio' or 'sse'"
                )

            ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

            async def _run_server(
                name: str = server_name,
                s: dict = spec,
                ready_fut: asyncio.Future[None] = ready,
            ) -> None:
                try:
                    if s.get("transport", "stdio") == "stdio":
                        params = StdioServerParameters(
                            command=sys.executable,
                            args=s["args"],
                        )
                        async with (
                            stdio_client(params) as (read, write),
                            ClientSession(read, write) as session,
                        ):
                            await session.initialize()
                            self._sessions[name] = session
                            if not ready_fut.done():
                                ready_fut.set_result(None)
                            await asyncio.Event().wait()
                    else:  # sse
                        url = s["url"]
                        async with (
                            sse_client(url) as (read, write),
                            ClientSession(read, write) as session,
                        ):
                            await session.initialize()
                            self._sessions[name] = session
                            if not ready_fut.done():
                                ready_fut.set_result(None)
                            await asyncio.Event().wait()
                except BaseException as e:  # noqa: BLE001 — intentional broad catch for startup
                    if not ready_fut.done():
                        ready_fut.set_exception(e)

            task = asyncio.create_task(_run_server())
            self._server_tasks[server_name] = task
            await ready

    async def list_all_tools(self) -> list[Tool]:
        """List tools from every connected server, prefixed with server name."""
        all_tools: list[Tool] = []
        for server_name, session in self._sessions.items():
            result = await session.list_tools()
            tools: list[Tool] = []
            for t in result.tools:
                tool_id = f"{server_name}.{t.name}"
                tools.append(Tool(
                    tool_id=tool_id,
                    server=server_name,
                    name=t.name,
                    description=t.description or "",
                    input_schema=t.input_schema or {"type": "object", "properties": {}},
                ))
            self._tools_by_server[server_name] = tools
            all_tools.extend(tools)
        return all_tools

    async def call_tool(self, tool_id: str, args: dict) -> CallResult:
        """Dispatch a call_tool to the right backend.

        Never raises for tool errors — returns CallResult(success=False,
        error=...) instead.
        """
        t0 = time.perf_counter()
        server_name, _, original_name = tool_id.partition(".")
        if server_name not in self._sessions:
            return CallResult(
                tool_id=tool_id,
                success=False,
                error=f"unknown server {server_name!r}",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        session = self._sessions[server_name]
        try:
            result = await session.call_tool(original_name, args)
            is_error = getattr(result, "is_error", False)
            content_text = _flatten_content(result.content)
            if is_error:
                return CallResult(
                    tool_id=tool_id,
                    success=False,
                    error=content_text or "tool returned error",
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            return CallResult(
                tool_id=tool_id,
                success=True,
                content=content_text,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as e:  # noqa: BLE001 — intentional: return CallResult on any tool error
            return CallResult(
                tool_id=tool_id,
                success=False,
                error=f"{type(e).__name__}: {e}",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )


def _flatten_content(content) -> str:
    """Turn MCP content blocks into a single string."""
    if not content:
        return ""
    parts = []
    for block in content:
        if hasattr(block, "text"):
            parts.append(block.text)
        elif hasattr(block, "model_dump"):
            parts.append(json.dumps(block.model_dump()))
        else:
            parts.append(str(block))
    return "\n".join(parts)