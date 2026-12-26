"""Unit tests for the cross-encoder reranker."""

from __future__ import annotations

import pytest

from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.corpus.schema import Query, RetrievedTool, Tool
from waypoint.retrieval.rerank import RerankRetriever


class FakeInnerRetriever:
    def __init__(self, ranked_ids: list[str]):
        self._ranked_ids = ranked_ids

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        return [
            RetrievedTool(
                tool_id=tid, score=1.0, rank=i + 1,
                retriever_name="fake_inner",
            )
            for i, tid in enumerate(self._ranked_ids[:top_k])
        ]

    def name(self) -> str:
        return "fake_inner"


class FakeCrossEncoder:
    """Returns a score based on a substring match in the doc."""

    def __init__(self, scores_by_doc_substring: dict[str, float]):
        self._scores = scores_by_doc_substring

    def predict(self, pairs):
        out = []
        for query_text, doc_text in pairs:
            score = 0.0
            for substring, s in self._scores.items():
                if substring in doc_text:
                    score = s
                    break
            out.append(score)
        return out


def _registry() -> InMemoryToolRegistry:
    return InMemoryToolRegistry([
        Tool(tool_id="a.one", server="a", name="one",
             description="alpha tool", input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="b.two", server="b", name="two",
             description="beta tool", input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="c.three", server="c", name="three",
             description="gamma tool", input_schema={"type": "object", "properties": {}}),
    ])


def _query(text: str = "alpha") -> Query:
    return Query(query_id="q_test", text=text, acceptable_tool_ids=[], query_class="easy")


@pytest.mark.asyncio
async def test_rerank_reorders_by_cross_encoder_score():
    inner = FakeInnerRetriever(["a.one", "b.two", "c.three"])
    # Cross-encoder says: "gamma tool" is the best, "alpha tool" second
    model = FakeCrossEncoder({"gamma tool": 0.9, "alpha tool": 0.5})
    reranker = RerankRetriever(inner, _registry(), model=model)
    results = await reranker.retrieve(_query("alpha"), top_k=5)
    ids = [r.tool_id for r in results]
    assert ids[0] == "c.three"  # highest cross-encoder score
    assert ids[1] == "a.one"    # second
    assert ids[2] == "b.two"


@pytest.mark.asyncio
async def test_rerank_empty_inner_returns_empty():
    inner = FakeInnerRetriever([])
    reranker = RerankRetriever(
        inner, _registry(), model=FakeCrossEncoder({}),
    )
    assert (await reranker.retrieve(_query(), top_k=5)) == []


@pytest.mark.asyncio
async def test_rerank_respects_rerank_top_k():
    inner = FakeInnerRetriever(["a.one", "b.two", "c.three"])
    model = FakeCrossEncoder({"alpha tool": 0.5, "beta tool": 0.4, "gamma tool": 0.3})
    reranker = RerankRetriever(
        inner, _registry(), model=model, rerank_top_k=2,
    )
    results = await reranker.retrieve(_query("alpha"), top_k=10)
    assert len(results) == 2


@pytest.mark.asyncio
async def test_rerank_name():
    reranker = RerankRetriever(
        FakeInnerRetriever([]), _registry(), model=FakeCrossEncoder({}),
    )
    assert reranker.name() == "hybrid_rerank"