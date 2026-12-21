"""Tests for the tool corpus: loader, registry, and corpus invariants.

These tests enforce the invariants frozen in docs/BENCHMARK.md §1.
If any test fails, the corpus is not ready for Step 4.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from waypoint.corpus.loader import load_tools, write_tools
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.corpus.schema import Tool

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")

pytestmark = pytest.mark.skipif(
    not CORPUS_PATH.exists(),
    reason=f"{CORPUS_PATH} not built yet — run scripts/build_corpus.py",
)


# ---------------------------------------------------------------------------
# Corpus invariants (from docs/BENCHMARK.md §1)
# ---------------------------------------------------------------------------


def test_corpus_loads():
    tools = load_tools(CORPUS_PATH)
    assert len(tools) == 200


def test_layer_counts():
    tools = load_tools(CORPUS_PATH)
    layers = Counter(t.layer for t in tools)
    assert layers["real"] == 50, f"expected 50 real, got {layers['real']}"
    assert layers["synthetic"] == 100, f"expected 100 synthetic, got {layers['synthetic']}"
    assert layers["decoy"] == 50, f"expected 50 decoy, got {layers['decoy']}"


def test_unique_tool_ids():
    tools = load_tools(CORPUS_PATH)
    ids = [t.tool_id for t in tools]
    assert len(ids) == len(set(ids)), "duplicate tool_ids in corpus"


def test_tool_id_format():
    tools = load_tools(CORPUS_PATH)
    for t in tools:
        parts = t.tool_id.split(".")
        assert len(parts) == 2, f"tool_id must be server.name, got {t.tool_id!r}"
        assert all(p.strip() for p in parts), f"empty part in {t.tool_id!r}"
        assert " " not in t.tool_id, f"space in {t.tool_id!r}"


def test_all_tools_have_domain():
    tools = load_tools(CORPUS_PATH)
    allowed = {"search", "comms", "code", "files", "data", "research", "other"}
    for t in tools:
        assert t.domain in allowed, f"{t.tool_id}: bad domain {t.domain!r}"


def test_all_schemas_are_valid_json_schema_objects():
    tools = load_tools(CORPUS_PATH)
    for t in tools:
        assert isinstance(t.input_schema, dict), f"{t.tool_id}: schema not a dict"
        assert t.input_schema.get("type") == "object", \
            f"{t.tool_id}: schema type must be 'object'"
        assert "properties" in t.input_schema, f"{t.tool_id}: no properties"
        assert isinstance(t.input_schema["properties"], dict)


def test_domain_coverage_spans_all_domains():
    tools = load_tools(CORPUS_PATH)
    domains = {t.domain for t in tools}
    assert domains == {"search", "comms", "code", "files", "data", "research", "other"}


# ---------------------------------------------------------------------------
# Loader behavior
# ---------------------------------------------------------------------------


def test_loader_rejects_duplicate_tool_ids(tmp_path: Path):
    t = Tool(
        tool_id="a.b", server="a", name="b",
        description="x", input_schema={"type": "object", "properties": {}},
    )
    path = tmp_path / "dup.jsonl"
    with path.open("w") as f:
        f.write(t.model_dump_json() + "\n")
        f.write(t.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="duplicate tool_id"):
        load_tools(path)


def test_loader_rejects_malformed_line(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not valid json\n")
    with pytest.raises(ValueError, match="invalid tool"):
        load_tools(path)


def test_loader_rejects_empty_file(tmp_path: Path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="no tools loaded"):
        load_tools(path)


def test_write_then_load_roundtrips(tmp_path: Path):
    tools = [
        Tool(tool_id="x.y", server="x", name="y",
             description="d", input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="a.b", server="a", name="b",
             description="e", input_schema={"type": "object", "properties": {}}),
    ]
    path = tmp_path / "rt.jsonl"
    write_tools(path, tools)
    loaded = load_tools(path)
    assert [t.tool_id for t in loaded] == ["x.y", "a.b"]


# ---------------------------------------------------------------------------
# Registry behavior
# ---------------------------------------------------------------------------


def test_registry_register_and_get():
    reg = InMemoryToolRegistry()
    t = Tool(tool_id="x.y", server="x", name="y",
             description="d", input_schema={"type": "object", "properties": {}})
    reg.register(t)
    assert reg.get("x.y") == t
    assert len(reg) == 1
    assert "x.y" in reg


def test_registry_rejects_duplicate():
    reg = InMemoryToolRegistry()
    t = Tool(tool_id="x.y", server="x", name="y",
             description="d", input_schema={"type": "object", "properties": {}})
    reg.register(t)
    with pytest.raises(ValueError, match="already registered"):
        reg.register(t)


def test_registry_get_missing_raises_keyerror():
    reg = InMemoryToolRegistry()
    with pytest.raises(KeyError):
        reg.get("nope.nope")


def test_registry_version_changes_on_register():
    reg = InMemoryToolRegistry()
    t1 = Tool(tool_id="a.b", server="a", name="b",
              description="one", input_schema={"type": "object", "properties": {}})
    reg.register(t1)
    v1 = reg.version()

    t2 = Tool(tool_id="a.c", server="a", name="c",
              description="two", input_schema={"type": "object", "properties": {}})
    reg.register(t2)
    v2 = reg.version()
    assert v1 != v2


def test_registry_version_changes_on_description_change():
    reg = InMemoryToolRegistry()
    t1 = Tool(tool_id="a.b", server="a", name="b",
              description="one", input_schema={"type": "object", "properties": {}})
    reg.register(t1)
    v1 = reg.version()

    # Simulate a description change by rebuilding with new description
    reg2 = InMemoryToolRegistry()
    t2 = Tool(tool_id="a.b", server="a", name="b",
              description="one changed", input_schema={"type": "object", "properties": {}})
    reg2.register(t2)
    v2 = reg2.version()
    assert v1 != v2


def test_registry_version_stable_for_same_corpus():
    tools = load_tools(CORPUS_PATH)
    reg1 = InMemoryToolRegistry(tools)
    reg2 = InMemoryToolRegistry(list(reversed(tools)))
    assert reg1.version() == reg2.version(), "version should be order-independent"


def test_registry_full_corpus():
    tools = load_tools(CORPUS_PATH)
    reg = InMemoryToolRegistry(tools)
    assert len(reg) == 200
    assert len(reg.list_all()) == 200
    # version is 12-char hex
    v = reg.version()
    assert len(v) == 12
    assert all(c in "0123456789abcdef" for c in v)