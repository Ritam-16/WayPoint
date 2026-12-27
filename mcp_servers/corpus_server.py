"""MCP server exposing the full 200-tool benchmark corpus.

Loads data/corpus/tools_v1.jsonl and registers every tool. Each handler's
signature is built from the tool's input_schema.properties, so the MCP
server's validation accepts the args the gateway sends.

The handler returns a synthetic confirmation — the point is to exercise
the gateway's discovery and dispatch against a realistic catalog, not to
perform real side effects.

Parameter names that are Python keywords (e.g. "from") are sanitized by
appending a trailing underscore; the MCP server's validation uses the
sanitized signature. Tool names are prefixed with "corpus_" (via the
tool_id's dot replaced with underscore) so they don't collide with the
calc/echo backends.

Run via stdio:
    python mcp_servers/corpus_server.py
"""

from __future__ import annotations

import inspect
import json
import keyword
from pathlib import Path

from mcp.server.mcpserver import MCPServer

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")

mcp = MCPServer("corpus")

# JSON Schema type -> Python type
_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}

# Python keywords cannot be parameter names — sanitize by appending "_".
_KEYWORD_RENAMES: dict[str, str] = {kw: f"{kw}_" for kw in keyword.kwlist}


def _load_tools() -> list[dict]:
    tools: list[dict] = []
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tools.append(json.loads(line))
    return tools


def _sanitize_param_name(name: str) -> str:
    """Return a valid Python identifier for a schema property name.

    Python keywords (from, class, import, ...) get a trailing underscore.
    Names that aren't valid identifiers at all (e.g. starting with a digit)
    are prefixed with "p_".
    """
    if name in _KEYWORD_RENAMES:
        return _KEYWORD_RENAMES[name]
    if not name.isidentifier():
        return f"p_{name}"
    return name


def _make_handler(tool_id: str, description: str, schema: dict):
    """Build a handler whose signature matches the tool's input schema.

    The signature declares each schema property as a KEYWORD_ONLY
    parameter. Python-keyword names are sanitized (from -> from_). The
    handler body accepts **kwargs to receive the sanitized keyword args.
    """
    props = schema.get("properties", {}) or {}

    def _handler(**kwargs):
        return (
            f"[corpus demo] invoked {tool_id} "
            f"with args {json.dumps(kwargs, sort_keys=True)}"
        )

    params = []
    for name, prop in props.items():
        safe_name = _sanitize_param_name(name)
        py_type = _TYPE_MAP.get(prop.get("type", "string"), str)
        params.append(
            inspect.Parameter(
                safe_name,
                inspect.Parameter.KEYWORD_ONLY,
                default=None,
                annotation=py_type,
            )
        )

    # No **kwargs in the signature — the declared properties are the
    # accepted args. The handler body still accepts **kwargs to receive
    # the sanitized keyword args.
    _handler.__signature__ = inspect.Signature(params)
    _handler.__name__ = tool_id.replace(".", "_")
    _handler.__doc__ = description
    return _handler


for _spec in _load_tools():
    _handler = _make_handler(
        _spec["tool_id"],
        _spec.get("description", ""),
        _spec.get("input_schema", {}),
    )
    mcp.add_tool(
        _handler,
        name=_spec["tool_id"].replace(".", "_"),
        description=_spec.get("description", ""),
    )


if __name__ == "__main__":
    mcp.run()  # stdio transport