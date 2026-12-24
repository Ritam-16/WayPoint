"""The two meta-tools the agent calls: find_tools and call_tool.

In Step 6:
- find_tools uses the expose-all baseline (returns all registered tools).
  Steps 7-9 replace the retriever with BM25 / dense / hybrid / rerank.
- call_tool dispatches to the MCPClientPool.
"""

from __future__ import annotations

from waypoint.corpus.schema import CallResult, Query, Tool
from waypoint.gateway.mcp_client import MCPClientPool
from waypoint.interfaces import Retriever


class WaypointMetaTools:
    """Holds the retriever and executor, exposes the two meta-tools."""

    def __init__(
        self,
        retriever: Retriever,
        pool: MCPClientPool,
    ) -> None:
        self._retriever = retriever
        self._pool = pool

    async def find_tools(
        self, task: str, top_k: int = 5
    ) -> list[Tool]:
        """Find tools relevant to `task`. Returns tool schemas.

        The Query needs a query_id and query_class for the retriever's
        internal tracking; for the gateway, we generate a synthetic
        Query with a generated id and class "easy" (the class is only
        used for eval, not for retrieval).
        """
        import uuid

        q = Query(
            query_id=f"gw_{uuid.uuid4().hex[:8]}",
            text=task,
            acceptable_tool_ids=[],  # not used at retrieval time
            query_class="easy",  # only used for eval, not for retrieval
        )
        retrieved = await self._retriever.retrieve(q, top_k=top_k)
        # Retrieve returns RetrievedTool (tool_id, score, rank, retriever_name)
        # Gateway wants full Tool schemas. Look them up from the pool.
        all_tools = await self._pool.list_all_tools()
        by_id = {t.tool_id: t for t in all_tools}
        return [by_id[r.tool_id] for r in retrieved if r.tool_id in by_id]

    async def call_tool(
        self, tool_id: str, args: dict
    ) -> CallResult:
        """Invoke a tool by ID. Never raises for tool errors."""
        return await self._pool.call_tool(tool_id, args)