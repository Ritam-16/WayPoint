"""In-memory ToolRegistry implementation backed by a list of Tools.

This is the first implementation of the ToolRegistry interface from Step 1.
A SQL-backed implementation may replace it in Phase 2; the interface stays
the same.
"""

from __future__ import annotations

import hashlib
import json

from waypoint.corpus.schema import Tool


class InMemoryToolRegistry:
    """ToolRegistry backed by a dict keyed on tool_id."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self._version: str | None = None
        if tools:
            for tool in tools:
                self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.tool_id in self._tools:
            raise ValueError(f"tool_id already registered: {tool.tool_id!r}")
        self._tools[tool.tool_id] = tool
        self._version = None  # invalidate cached version

    def get(self, tool_id: str) -> Tool:
        if tool_id not in self._tools:
            raise KeyError(tool_id)
        return self._tools[tool_id]

    def list_all(self) -> list[Tool]:
        return list(self._tools.values())

    def version(self) -> str:
        """Deterministic version: hash of sorted (tool_id, description, schema).

        Changes whenever a tool is added, removed, or has its description or
        schema changed — matching the semantics frozen in BENCHMARK.md §11.
        """
        if self._version is None:
            payload = [
                {
                    "tool_id": t.tool_id,
                    "description": t.description,
                    "input_schema": t.input_schema,
                }
                for t in sorted(self._tools.values(), key=lambda x: x.tool_id)
            ]
            blob = json.dumps(payload, sort_keys=True).encode("utf-8")
            self._version = hashlib.sha256(blob).hexdigest()[:12]
        return self._version

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, tool_id: str) -> bool:
        return tool_id in self._tools