"""Interface contracts for Waypoint.

These protocols define the boundaries between components so that deferred
features (history routing, semantic caching, dashboard) can be added as new
implementations or decorators without modifying the core retrieval pipeline.

Rule: a Retriever implementation must NOT import HistoryStore or Cache.
Those compose around the retriever, not inside it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from waypoint.corpus.schema import (
    Tool,
    Query,
    RetrievedTool,
    CallResult,
    Metrics,
    Outcome,
)


@runtime_checkable
class ToolRegistry(Protocol):
    """Register, store, and retrieve tool metadata."""

    def register(self, tool: Tool) -> None:
        """Add a tool. Raises if tool_id already exists."""
        ...

    def get(self, tool_id: str) -> Tool:
        """Return the tool for tool_id. Raises KeyError if absent."""
        ...

    def list_all(self) -> list[Tool]:
        """Return all registered tools."""
        ...

    def version(self) -> str:
        """Return a version string for this registry snapshot.

        Used for cache invalidation: if the registry version changes,
        cached retrievals may be stale.
        """
        ...


@runtime_checkable
class Retriever(Protocol):
    """Return ranked candidate tools for a query.

    Implementations must be pure: given the same (query, registry version),
    they return the same results. No side effects, no I/O beyond the index.
    """

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        """Return up to top_k tools ranked by relevance, best first."""
        ...

    def name(self) -> str:
        """Human-readable name for reports (e.g. 'bm25', 'hybrid+rerank')."""
        ...


@runtime_checkable
class ToolExecutor(Protocol):
    """Invoke a selected tool via its backend MCP server."""

    async def execute(self, tool_id: str, args: dict) -> CallResult:
        """Execute tool_id with args.

        Never raises for tool errors; returns CallResult with success=False
        and an error message instead.
        """
        ...

    async def list_backend_tools(self) -> list[Tool]:
        """Discover tools from connected MCP servers."""
        ...


@runtime_checkable
class Evaluator(Protocol):
    """Compute benchmark metrics for a retriever configuration."""

    async def evaluate(
        self,
        retriever: Retriever,
        queries: list[Query],
        top_k: int,
    ) -> Metrics:
        """Return Hit@1, Hit@5, MRR, no-match precision/recall, latency."""
        ...


@runtime_checkable
class HistoryStore(Protocol):
    """Persist query → outcome records. DEFERRED — not implemented in v1."""

    def record(self, query: Query, tool_id: str, outcome: Outcome) -> None:
        ...

    def success_prior(self, query: Query, tool_id: str) -> float:
        """Return Beta-smoothed success prior in [0, 1].
        Returns 0.5 if no history exists.
        """
        ...


@runtime_checkable
class Cache(Protocol):
    """Cache retrieval results. DEFERRED — not implemented in v1.

    Cache keys must include the registry version so stale entries are
    never served.
    """

    def get(
        self, query: Query, registry_version: str
    ) -> list[RetrievedTool] | None:
        ...

    def put(
        self,
        query: Query,
        registry_version: str,
        results: list[RetrievedTool],
    ) -> None:
        ...