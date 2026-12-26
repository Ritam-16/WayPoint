"""Unit tests for the dense retriever.

The embedding model is loaded once at module scope and injected into every
DenseRetriever via the `model=` parameter, so the test suite doesn't reload
the model or re-embed the documents per test.
"""

from __future__ import annotations

import pytest
from sentence_transformers import SentenceTransformer

from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.corpus.schema import Query, Tool
from waypoint.retrieval.dense import DenseRetriever


@pytest.fixture(scope="module")
def model() -> SentenceTransformer:
    return SentenceTransformer("BAAI/bge-small-en-v1.5")


@pytest.fixture(scope="module")
def small_registry() -> InMemoryToolRegistry:
    tools = [
        Tool(
            tool_id="github.create_issue",
            server="github", name="create_issue",
            description="Create a new issue in a GitHub repository.",
            input_schema={"type": "object", "properties": {
                "title": {"type": "string"},
                "body": {"type": "string"},
            }},
        ),
        Tool(
            tool_id="github.search_issues",
            server="github", name="search_issues",
            description="Search existing issues in a GitHub repository.",
            input_schema={"type": "object", "properties": {
                "query": {"type": "string"},
            }},
        ),
        Tool(
            tool_id="slack.send_message",
            server="slack", name="send_message",
            description="Send a message to a Slack channel.",
            input_schema={"type": "object", "properties": {
                "channel": {"type": "string"},
                "text": {"type": "string"},
            }},
        ),
        Tool(
            tool_id="drive.upload_file",
            server="drive", name="upload_file",
            description="Upload a file to Google Drive.",
            input_schema={"type": "object", "properties": {
                "name": {"type": "string"},
                "content": {"type": "string"},
            }},
        ),
    ]
    return InMemoryToolRegistry(tools)


@pytest.fixture(scope="module")
def retriever(
    small_registry: InMemoryToolRegistry,
    model: SentenceTransformer,
) -> DenseRetriever:
    return DenseRetriever(small_registry, model=model, score_threshold=0.0)


def _query(text: str, qid: str = "q_test") -> Query:
    return Query(
        query_id=qid, text=text,
        acceptable_tool_ids=[], query_class="easy",
    )


@pytest.mark.asyncio
async def test_dense_ranks_create_issue_for_create_query(retriever):
    results = await retriever.retrieve(_query("create a new issue"), top_k=5)
    assert results, "expected at least one result"
    assert results[0].tool_id == "github.create_issue"
    assert results[0].rank == 1
    assert results[0].retriever_name == "dense"


@pytest.mark.asyncio
async def test_dense_ranks_send_message_for_send_query(retriever):
    results = await retriever.retrieve(_query("send a message to the team"), top_k=5)
    assert results[0].tool_id == "slack.send_message"


@pytest.mark.asyncio
async def test_dense_respects_top_k(retriever):
    results = await retriever.retrieve(_query("issue"), top_k=2)
    assert len(results) <= 2


@pytest.mark.asyncio
async def test_dense_results_are_ranked_1_to_n(retriever):
    results = await retriever.retrieve(_query("issue"), top_k=5)
    ranks = [r.rank for r in results]
    assert ranks == list(range(1, len(results) + 1))


@pytest.mark.asyncio
async def test_dense_scores_are_descending(retriever):
    results = await retriever.retrieve(_query("issue"), top_k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_dense_empty_query_returns_empty(retriever):
    results = await retriever.retrieve(_query(""), top_k=5)
    assert results == []


@pytest.mark.asyncio
async def test_dense_score_threshold_drops_weak_matches(
    small_registry, model
):
    """With a high threshold, no results qualify."""
    high = DenseRetriever(
        small_registry, model=model, score_threshold=0.99,
    )
    assert (await high.retrieve(_query("issue"), top_k=5)) == []


@pytest.mark.asyncio
async def test_dense_score_range(retriever):
    """Cosine similarity scores are in [-1, 1]."""
    results = await retriever.retrieve(_query("issue"), top_k=5)
    for r in results:
        assert -1.0 <= r.score <= 1.0


@pytest.mark.asyncio
async def test_dense_ties_broken_by_tool_id(small_registry, model):
    """When two tools tie on score, they are ordered by tool_id."""
    tools = [
        Tool(tool_id="b.dup", server="b", name="dup",
             description="duplicate description text",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="a.dup", server="a", name="dup",
             description="duplicate description text",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="c.other", server="c", name="other",
             description="a totally different description about other things",
             input_schema={"type": "object", "properties": {}}),
    ]
    reg = InMemoryToolRegistry(tools)
    retriever = DenseRetriever(reg, model=model, score_threshold=0.0)
    results = await retriever.retrieve(_query("duplicate description"), top_k=5)
    # a.dup and b.dup have identical docs -> identical embeddings -> identical scores
    # Tie broken by tool_id lexicographically: a.dup < b.dup.
    ids = [r.tool_id for r in results]
    assert ids[:2] == ["a.dup", "b.dup"]


@pytest.mark.asyncio
async def test_dense_abstains_on_unrelated_query(small_registry, model):
    """A high threshold on an unrelated query returns an empty list."""
    retriever = DenseRetriever(
        small_registry, model=model, score_threshold=0.9,
    )
    results = await retriever.retrieve(
        _query("zebra giraffe"), top_k=5,
    )
    assert results == []