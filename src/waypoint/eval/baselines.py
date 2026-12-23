"""Baselines for the eval harness.

The expose-all baseline: all tools are returned for every query. At the
retrieval level this is trivial — Hit@5 is high whenever the acceptable tool
is in the first 5 of the registry. The meaningful expose-all comparison is
at the agent-selection level (Step 10).

This class exists to confirm the harness runs end-to-end.
"""

from __future__ import annotations

from waypoint.corpus.schema import Query, RetrievedTool, Tool
from waypoint.interfaces import ToolRegistry


class ExposeAllRetriever:
    """Returns all tools in registry order. Not a real retrieval method."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        tools: list[Tool] = self._registry.list_all()
        return [
            RetrievedTool(
                tool_id=t.tool_id,
                score=1.0,
                rank=i + 1,
                retriever_name=self.name(),
            )
            for i, t in enumerate(tools[:top_k])
        ]

    def name(self) -> str:
        return "expose_all"