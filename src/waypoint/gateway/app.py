"""FastAPI application for the Waypoint gateway.

Endpoints:
- POST /find_tools  {task: str, top_k?: int} -> {tools: [...]}
- POST /call_tool   {tool_id: str, args: dict} -> {result: {...}}
- POST /agent_run   {task: str, top_k?: int} -> agent execution result
- GET  /health      -> {status: "ok", servers: [...]}

The agent flow:
1. Retrieve relevant tools using Waypoint.
2. Ask Gemini to select a tool and generate arguments.
3. Validate the selected tool and its arguments.
4. Dispatch the call through the MCP gateway.
5. Return the execution result.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from jsonschema import ValidationError as JSONSchemaValidationError
from jsonschema import validate
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env",
    override=True,
)

# ---------------------------------------------------------------------
# Waypoint imports
# ---------------------------------------------------------------------

from waypoint.config import settings
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.corpus.schema import CallResult, Tool
from waypoint.gateway.mcp_client import MCPClientPool
from waypoint.gateway.meta_tools import WaypointMetaTools
from waypoint.retrieval.bm25 import BM25Retriever


_backends_path = Path(settings.backends_path)


# ---------------------------------------------------------------------
# MCP lifecycle
# ---------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Connect to MCP backends and initialize Waypoint."""

    pool = MCPClientPool.from_config(_backends_path)

    await pool.__aenter__()

    try:
        tools = await pool.list_all_tools()

        registry = InMemoryToolRegistry(tools)

        retriever = BM25Retriever(registry)

        app.state.pool = pool
        app.state.meta_tools = WaypointMetaTools(retriever, pool)
        app.state.registry = registry

        yield

    finally:
        await pool.__aexit__(None, None, None)


# ---------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------

app = FastAPI(
    title="Waypoint",
    description="MCP tool retrieval and execution gateway",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ritam-16.github.io",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------
# Request and response models
# ---------------------------------------------------------------------

class FindToolsRequest(BaseModel):
    task: str
    top_k: int = Field(default=5, ge=1, le=200)


class FindToolsResponse(BaseModel):
    tools: list[dict[str, Any]]


class CallToolRequest(BaseModel):
    tool_id: str
    args: dict[str, Any] = Field(default_factory=dict)


class CallToolResponse(BaseModel):
    result: dict[str, Any]


class AgentRunRequest(BaseModel):
    task: str
    top_k: int = Field(default=5, ge=1, le=200)


class AgentRunResponse(BaseModel):
    task: str
    retrieved_tools: list[dict[str, Any]]
    selected_tool_id: str | None
    selection_reason: str | None
    call_result: dict[str, Any] | None
    trace: list[str]


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def _tool_to_dict(tool: Tool) -> dict[str, Any]:
    """Convert a Waypoint tool into a JSON-compatible dictionary."""

    return {
        "tool_id": tool.tool_id,
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }


def _validate_tool_arguments(
    tool: Tool,
    args: dict[str, Any],
) -> str | None:
    """Validate generated arguments against the tool's JSON Schema.

    Returns None when valid, otherwise an explanatory error.
    """

    try:
        schema = tool.input_schema

        if not isinstance(schema, dict):
            return "Tool input schema is not a valid JSON object"

        validate(instance=args, schema=schema)

        return None

    except JSONSchemaValidationError as exc:
        return f"Invalid tool arguments: {exc.message}"

    except Exception as exc:
        return (
            f"Tool schema validation error: "
            f"{type(exc).__name__}: {exc}"
        )


# ---------------------------------------------------------------------
# Gemini tool selection
# ---------------------------------------------------------------------

async def _gemini_pick_tool(
    task: str,
    tools: list[dict[str, Any]],
    model: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """Ask Gemini to select the best retrieved tool and generate arguments.

    Uses Google's Gemini REST API through HTTPX. Auth is sent via the
    ?key= query parameter — the x-goog-api-key header is rejected for
    AQ. keys with 401 ACCESS_TOKEN_TYPE_UNSUPPORTED on generateContent.
    """

    import httpx

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not api_key:
        return {
            "tool_id": None,
            "args": {},
            "reason": "GEMINI_API_KEY not configured",
        }

    tool_list = json.dumps(tools, indent=2)

    prompt = f"""You are an AI agent responsible for selecting
the most appropriate tool for a user request.

USER TASK:
{task}

AVAILABLE TOOLS:
{tool_list}

INSTRUCTIONS:
1. Select only a tool from the supplied list.
2. Use the exact tool_id provided.
3. Generate arguments matching the selected tool's input schema.
4. Do not invent unavailable parameters.
5. If no tool is suitable, abstain.
6. Do not execute the tool yourself.

Return only valid JSON using this structure:

{{
    "tool_id": "exact_tool_id",
    "args": {{}},
    "reason": "Brief explanation"
}}

If no tool is suitable, return:

{{
    "tool_id": null,
    "args": {{}},
    "reason": "Explanation for abstaining"
}}
"""

    # ?key= query-param auth — the x-goog-api-key header is rejected for
    # AQ. keys on generateContent with 401 ACCESS_TOKEN_TYPE_UNSUPPORTED.
    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{model}:generateContent?key={api_key}"
    )

    headers = {
        "Content-Type": "application/json",
    }

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
        },
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload,
            )

        if response.status_code != 200:
            return {
                "tool_id": None,
                "args": {},
                "reason": (
                    f"Gemini HTTP {response.status_code}: "
                    f"{response.text[:500]}"
                ),
            }

        data = response.json()

        candidates = data.get("candidates", [])

        if not candidates:
            return {
                "tool_id": None,
                "args": {},
                "reason": "Gemini returned no candidates",
            }

        candidate = candidates[0]

        parts = candidate.get("content", {}).get("parts", [])

        if not parts or not parts[0].get("text"):
            return {
                "tool_id": None,
                "args": {},
                "reason": (
                    "Gemini returned no text. "
                    f"Finish reason: {candidate.get('finishReason')}"
                ),
            }

        result = json.loads(parts[0]["text"])

        if not isinstance(result, dict):
            raise ValueError(
                "Gemini response must be a JSON object"
            )

        tool_id = result.get("tool_id")

        if tool_id is None:
            return {
                "tool_id": None,
                "args": {},
                "reason": result.get(
                    "reason",
                    "Gemini abstained",
                ),
            }

        if not isinstance(tool_id, str):
            raise ValueError("Invalid tool_id returned by Gemini")

        args = result.get("args", {})

        if not isinstance(args, dict):
            raise ValueError(
                "Gemini returned invalid tool arguments"
            )

        return {
            "tool_id": tool_id,
            "args": args,
            "reason": result.get("reason", ""),
        }

    except (
        httpx.HTTPError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        return {
            "tool_id": None,
            "args": {},
            "reason": (
                f"Gemini error: {type(exc).__name__}: {exc}"
            ),
        }


# ---------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------

@app.get("/health")
async def health() -> dict[str, Any]:
    """Return gateway health and connected MCP servers."""

    pool: MCPClientPool = app.state.pool

    servers = list(pool._sessions.keys())

    return {
        "status": "ok",
        "servers": servers,
    }


# ---------------------------------------------------------------------
# Find tools endpoint
# ---------------------------------------------------------------------

@app.post(
    "/find_tools",
    response_model=FindToolsResponse,
)
async def find_tools(
    req: FindToolsRequest,
) -> FindToolsResponse:
    """Retrieve relevant tools for a task."""

    meta: WaypointMetaTools = app.state.meta_tools

    tools = await meta.find_tools(
        req.task,
        top_k=req.top_k,
    )

    return FindToolsResponse(
        tools=[_tool_to_dict(tool) for tool in tools]
    )


# ---------------------------------------------------------------------
# Call tool endpoint
# ---------------------------------------------------------------------

@app.post(
    "/call_tool",
    response_model=CallToolResponse,
)
async def call_tool(
    req: CallToolRequest,
) -> CallToolResponse:
    """Execute a selected MCP tool."""

    meta: WaypointMetaTools = app.state.meta_tools

    result: CallResult = await meta.call_tool(
        req.tool_id,
        req.args,
    )

    return CallToolResponse(
        result=result.model_dump()
    )


# ---------------------------------------------------------------------
# Agent execution endpoint
# ---------------------------------------------------------------------

@app.post(
    "/agent_run",
    response_model=AgentRunResponse,
)
async def agent_run(
    req: AgentRunRequest,
) -> AgentRunResponse:
    """Execute the complete Waypoint agent loop.

    1. Retrieve tools.
    2. Ask Gemini to select a tool.
    3. Validate the selected tool.
    4. Validate generated arguments.
    5. Execute the MCP tool.
    6. Return the result and execution trace.
    """

    meta: WaypointMetaTools = app.state.meta_tools

    trace: list[str] = []

    # -------------------------------------------------------------
    # Step 1: Retrieve relevant tools
    # -------------------------------------------------------------

    tools = await meta.find_tools(
        req.task,
        top_k=req.top_k,
    )

    trace.append(
        f"1. find_tools('{req.task}', top_k={req.top_k}) "
        f"-> {len(tools)} tools"
    )

    tool_schemas = [
        _tool_to_dict(tool)
        for tool in tools
    ]

    if not tools:
        return AgentRunResponse(
            task=req.task,
            retrieved_tools=[],
            selected_tool_id=None,
            selection_reason=(
                "No tools retrieved. Waypoint abstained."
            ),
            call_result=None,
            trace=trace,
        )

    # -------------------------------------------------------------
    # Step 2: Ask Gemini to select a tool
    # -------------------------------------------------------------

    pick = await _gemini_pick_tool(
        req.task,
        tool_schemas,
    )

    selected_tool_id = pick.get("tool_id")

    trace.append(
        f"2. Gemini selected: {selected_tool_id} "
        f"- {pick.get('reason', '')}"
    )

    if not selected_tool_id:
        return AgentRunResponse(
            task=req.task,
            retrieved_tools=tool_schemas,
            selected_tool_id=None,
            selection_reason=pick.get(
                "reason",
                "Gemini abstained",
            ),
            call_result=None,
            trace=trace,
        )

    # -------------------------------------------------------------
    # Step 3: Verify selected tool belongs to retrieved set
    # -------------------------------------------------------------

    selected = next(
        (
            tool
            for tool in tools
            if tool.tool_id == selected_tool_id
        ),
        None,
    )

    if selected is None:
        return AgentRunResponse(
            task=req.task,
            retrieved_tools=tool_schemas,
            selected_tool_id=selected_tool_id,
            selection_reason=(
                "Gemini selected a tool outside the retrieved set. "
                "Execution rejected."
            ),
            call_result=None,
            trace=trace,
        )

    # -------------------------------------------------------------
    # Step 4: Validate generated arguments
    # -------------------------------------------------------------

    args = pick.get("args", {})

    validation_error = _validate_tool_arguments(
        selected,
        args,
    )

    if validation_error:
        trace.append(
            f"3. Argument validation failed: {validation_error}"
        )

        return AgentRunResponse(
            task=req.task,
            retrieved_tools=tool_schemas,
            selected_tool_id=selected.tool_id,
            selection_reason=validation_error,
            call_result=None,
            trace=trace,
        )

    trace.append(
        f"3. Argument validation successful for "
        f"'{selected.tool_id}'"
    )

    # -------------------------------------------------------------
    # Step 5: Execute the selected MCP tool
    # -------------------------------------------------------------

    trace.append(
        f"4. call_tool('{selected.tool_id}')"
    )

    call_result: CallResult = await meta.call_tool(
        selected.tool_id,
        args,
    )

    trace.append(
        f"5. Tool execution completed: "
        f"success={call_result.success}"
    )

    # -------------------------------------------------------------
    # Step 6: Return complete result
    # -------------------------------------------------------------

    return AgentRunResponse(
        task=req.task,
        retrieved_tools=tool_schemas,
        selected_tool_id=selected.tool_id,
        selection_reason=pick.get("reason", ""),
        call_result=call_result.model_dump(),
        trace=trace,
    )