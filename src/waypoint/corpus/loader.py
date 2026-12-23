"""Load tool corpus and query datasets from JSONL files."""

from __future__ import annotations

import json
from pathlib import Path

from waypoint.corpus.schema import Query, Tool


def load_tools(path: Path) -> list[Tool]:
    """Load tools from a JSONL file. Raises on malformed lines or duplicates."""
    tools: list[Tool] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                tool = Tool.model_validate(raw)
            except Exception as e:
                raise ValueError(f"{path}:{line_no}: invalid tool — {e}") from e
            if tool.tool_id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate tool_id {tool.tool_id!r}")
            seen_ids.add(tool.tool_id)
            tools.append(tool)

    if not tools:
        raise ValueError(f"{path}: no tools loaded")
    return tools


def load_queries(path: Path) -> list[Query]:
    """Load queries from a JSONL file. Raises on malformed lines or duplicates."""
    queries: list[Query] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                query = Query.model_validate(raw)
            except Exception as e:
                raise ValueError(f"{path}:{line_no}: invalid query — {e}") from e
            if query.query_id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate query_id {query.query_id!r}")
            seen_ids.add(query.query_id)
            queries.append(query)

    if not queries:
        raise ValueError(f"{path}: no queries loaded")
    return queries


def write_tools(path: Path, tools: list[Tool]) -> None:
    """Write tools to a JSONL file, one per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for tool in tools:
            f.write(tool.model_dump_json() + "\n")


def write_queries(path: Path, queries: list[Query]) -> None:
    """Write queries to a JSONL file, one per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for query in queries:
            f.write(query.model_dump_json() + "\n")