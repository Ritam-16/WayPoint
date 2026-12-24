"""Data models for tools, queries, retrieved results, and outcomes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class Tool(BaseModel):
    """An MCP-style tool definition."""
    tool_id: str                     # canonical: "server.tool_name"
    server: str                      # backend MCP server name
    name: str                        # original tool name on the server
    description: str
    input_schema: dict               # JSON Schema for arguments
    layer: Literal["real", "synthetic", "decoy"] | None = None
    domain: str | None = None        # e.g. "search", "comms", "code"


class Query(BaseModel):
    """A benchmark query with acceptable-tool labels."""
    query_id: str
    text: str
    acceptable_tool_ids: list[str]   # empty list = no-match query
    query_class: Literal[
        "easy", "hard_negative", "ambiguous", "no_match", "cross_server"
    ]
    paraphrase_group: str | None = None


class RetrievedTool(BaseModel):
    """A tool returned by a retriever, with its score."""
    tool_id: str
    score: float
    rank: int                        # 1-based
    retriever_name: str


class CallResult(BaseModel):
    """Result of executing a tool via ToolExecutor."""
    tool_id: str
    success: bool
    content: str | None = None
    error: str | None = None
    latency_ms: float
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

class Outcome(BaseModel):
    """Outcome record for history routing (deferred, but typed now)."""
    tool_id: str
    success: bool
    useful: bool | None = None
    latency_ms: float


class Metrics(BaseModel):
    """Benchmark metrics for one retriever configuration."""
    retriever_name: str
    registry_version: str = ""
    hit_at_1: float
    hit_at_5: float
    mrr: float
    no_match_precision: float
    no_match_recall: float
    mean_latency_ms: float
    p95_latency_ms: float = 0.0
    per_class: dict[str, dict[str, float]]