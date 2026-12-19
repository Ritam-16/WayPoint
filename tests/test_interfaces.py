"""Verify the six interface contracts and data models."""

import inspect

from waypoint.corpus.schema import (
    Tool,
    Query,
    RetrievedTool,
    CallResult,
    Outcome,
    Metrics,
)
from waypoint.interfaces import (
    ToolRegistry,
    Retriever,
    ToolExecutor,
    Evaluator,
    HistoryStore,
    Cache,
)


def test_six_protocols_exist():
    for proto in (
        ToolRegistry,
        Retriever,
        ToolExecutor,
        Evaluator,
        HistoryStore,
        Cache,
    ):
        assert inspect.isclass(proto), f"{proto} should be a class/protocol"
        members = {m for m in dir(proto) if not m.startswith("_")}
        assert members, f"{proto.__name__} has no public methods"


def test_retriever_has_required_methods():
    assert hasattr(Retriever, "retrieve")
    assert hasattr(Retriever, "name")


def test_tool_schema_roundtrips():
    t = Tool(
        tool_id="github.create_issue",
        server="github",
        name="create_issue",
        description="Create a repository issue",
        input_schema={
            "type": "object",
            "properties": {"title": {"type": "string"}},
        },
        layer="real",
        domain="code",
    )
    assert Tool.model_validate(t.model_dump()) == t


def test_query_allows_empty_acceptable_set():
    q = Query(
        query_id="q_001",
        text="Find tomorrow's weather",
        acceptable_tool_ids=[],
        query_class="no_match",
    )
    assert q.acceptable_tool_ids == []


def test_metrics_model_roundtrips():
    m = Metrics(
        retriever_name="bm25",
        hit_at_1=0.0,
        hit_at_5=0.0,
        mrr=0.0,
        no_match_precision=0.0,
        no_match_recall=0.0,
        mean_latency_ms=0.0,
        per_class={},
    )
    assert Metrics.model_validate(m.model_dump()) == m