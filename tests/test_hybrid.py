"""Unit tests for the hybrid (RRF) retriever."""

from __future__ import annotations

import pytest

from waypoint.corpus.schema import Query, RetrievedTool
from waypoint.retrieval.hybrid import HybridRetriever


class FakeRetriever:
    """A retriever that returns a fixed ranked list of tool_ids."""

    def __init__(self, name: str, ranked_ids: list[str]):
        self._name = name
        self._ranked_ids = ranked_ids

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        return [
            RetrievedTool(
                tool_id=tid, score=1.0 / (i + 1), rank=i + 1,
                retriever_name=self._name,
            )
            for i, tid in enumerate(self._ranked_ids[:top_k])
        ]

    def name(self) -> str:
        return self._name


def _query(text: str = "test") -> Query:
    return Query(
        query_id="q_test", text=text,
        acceptable_tool_ids=[], query_class="easy",
    )


@pytest.mark.asyncio
async def test_hybrid_rrf_fusion_basic():
    bm25 = FakeRetriever("bm25", ["a", "b", "c"])
    dense = FakeRetriever("dense", ["b", "a", "d"])
    hybrid = HybridRetriever(bm25, dense, rrf_k=60)
    results = await hybrid.retrieve(_query(), top_k=5)
    # RRF: a = 1/61 + 1/62, b = 1/62 + 1/61 -> tie, broken by tool_id -> a first
    # c = 1/63, d = 1/63 -> tie, broken by tool_id -> c before d
    ids = [r.tool_id for r in results]
    assert ids[0] == "a"
    assert ids[1] == "b"
    assert set(ids[2:4]) == {"c", "d"}


@pytest.mark.asyncio
async def test_hybrid_abstains_when_both_abstain():
    bm25 = FakeRetriever("bm25", [])
    dense = FakeRetriever("dense", [])
    hybrid = HybridRetriever(bm25, dense)
    results = await hybrid.retrieve(_query(), top_k=5)
    assert results == []


@pytest.mark.asyncio
async def test_hybrid_abstains_when_either_abstains():
    """Both retrievers must return results for the hybrid to return results."""
    bm25 = FakeRetriever("bm25", ["a", "b"])
    dense = FakeRetriever("dense", [])
    hybrid = HybridRetriever(bm25, dense)
    assert (await hybrid.retrieve(_query(), top_k=5)) == []

    bm25 = FakeRetriever("bm25", [])
    dense = FakeRetriever("dense", ["a", "b"])
    hybrid = HybridRetriever(bm25, dense)
    assert (await hybrid.retrieve(_query(), top_k=5)) == []


@pytest.mark.asyncio
async def test_hybrid_name():
    hybrid = HybridRetriever(
        FakeRetriever("bm25", []), FakeRetriever("dense", []),
    )
    assert hybrid.name() == "hybrid"