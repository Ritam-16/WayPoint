"""FastAPI app for the Waypoint gateway.

Endpoints:
- POST /find_tools  {task: str, top_k?: int} -> {tools: [Tool, ...]}
- POST /call_tool   {tool_id: str, args: dict} -> {result: CallResult}
- GET  /health      -> {status: "ok", servers: [...]}

Startup: connects to backend MCP servers (from config/backends.json) and
creates the WaypointMetaTools with an expose-all baseline retriever.

In Steps 7-9 the retriever is replaced with BM25 / dense / hybrid / rerank.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from waypoint.config import settings
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.corpus.schema import CallResult, Tool
from waypoint.eval.baselines import ExposeAllRetriever
from waypoint.gateway.mcp_client import MCPClientPool
from waypoint.gateway.meta_tools import WaypointMetaTools

_backends_path = Path(settings.backends_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: connect to backends, build the meta-tools. Shutdown: close."""
    pool = MCPClientPool.from_config(_backends_path)
    await pool.__aenter__()
    try:
        tools = await pool.list_all_tools()
        registry = InMemoryToolRegistry(tools)
        retriever = ExposeAllRetriever(registry)  # Step 6 baseline
        app.state.pool = pool
        app.state.meta_tools = WaypointMetaTools(retriever, pool)
        app.state.registry = registry
        yield
    finally:
        await pool.__aexit__(None, None, None)


app = FastAPI(title="Waypoint", lifespan=lifespan)


class FindToolsRequest(BaseModel):
    task: str
    top_k: int = 5


class FindToolsResponse(BaseModel):
    tools: list[dict]


class CallToolRequest(BaseModel):
    tool_id: str
    args: dict = {}


class CallToolResponse(BaseModel):
    result: dict


@app.get("/health")
async def health() -> dict:
    pool: MCPClientPool = app.state.pool
    servers = list(pool._sessions.keys())
    return {"status": "ok", "servers": servers}


@app.post("/find_tools", response_model=FindToolsResponse)
async def find_tools(req: FindToolsRequest) -> FindToolsResponse:
    meta: WaypointMetaTools = app.state.meta_tools
    tools: list[Tool] = await meta.find_tools(req.task, top_k=req.top_k)
    return FindToolsResponse(tools=[t.model_dump() for t in tools])


@app.post("/call_tool", response_model=CallToolResponse)
async def call_tool(req: CallToolRequest) -> CallToolResponse:
    meta: WaypointMetaTools = app.state.meta_tools
    result: CallResult = await meta.call_tool(req.tool_id, req.args)
    return CallToolResponse(result=result.model_dump())