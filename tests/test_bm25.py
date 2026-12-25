"""Unit tests for the BM25 retriever."""

from __future__ import annotations

import pytest

from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.corpus.schema import Query, Tool
from waypoint.retrieval.bm25 import BM25Retriever, tokenize

# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------


def test_tokenize_lowercases():
    assert tokenize("Hello WORLD") == ["hello", "world"]


def test_tokenize_splits_on_dot_and_underscore():
    assert tokenize("github.create_issue") == ["github", "create", "issue"]


def test_tokenize_drops_punctuation_and_short_tokens():
    # "a" and "b" are < 3 chars and dropped
    assert tokenize("add(a, b) -> int") == ["add", "int"]


def test_tokenize_empty_string():
    assert tokenize("") == []


def test_tokenize_drops_short_words():
    assert tokenize("a an to of in the") == []
    assert tokenize("order a pizza") == ["order", "pizza"]


# ---------------------------------------------------------------------------
# Retrieval on a small fixture
# ---------------------------------------------------------------------------


@pytest.fixture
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


@pytest.fixture
def retriever(small_registry: InMemoryToolRegistry) -> BM25Retriever:
    return BM25Retriever(small_registry)


def _query(text: str, qid: str = "q_test") -> Query:
    return Query(
        query_id=qid, text=text,
        acceptable_tool_ids=[], query_class="easy",
    )


@pytest.mark.asyncio
async def test_bm25_ranks_create_issue_for_create_query(retriever):
    """'create an issue' should rank github.create_issue first."""
    results = await retriever.retrieve(_query("create an issue"), top_k=5)
    assert results, "expected at least one result"
    assert results[0].tool_id == "github.create_issue"
    assert results[0].rank == 1
    assert results[0].retriever_name == "bm25"


@pytest.mark.asyncio
async def test_bm25_ranks_send_message_for_send_query(retriever):
    """'send a message' should rank slack.send_message first."""
    results = await retriever.retrieve(_query("send a message"), top_k=5)
    assert results[0].tool_id == "slack.send_message"


@pytest.mark.asyncio
async def test_bm25_returns_empty_for_no_overlap_query(retriever):
    """A query with no lexical overlap abstains (returns [])."""
    results = await retriever.retrieve(_query("zebra giraffe"), top_k=5)
    assert results == []


@pytest.mark.asyncio
async def test_bm25_respects_top_k(retriever):
    """top_k caps the number of returned results."""
    results = await retriever.retrieve(_query("issue"), top_k=2)
    assert len(results) <= 2


@pytest.mark.asyncio
async def test_bm25_results_are_ranked_1_to_n(retriever):
    """Ranks are 1-based and sequential."""
    results = await retriever.retrieve(_query("issue"), top_k=5)
    ranks = [r.rank for r in results]
    assert ranks == list(range(1, len(results) + 1))


@pytest.mark.asyncio
async def test_bm25_scores_are_descending(retriever):
    """Scores are non-increasing."""
    results = await retriever.retrieve(_query("issue"), top_k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_bm25_ties_broken_by_tool_id():
    """When two tools tie on score, they are ordered by tool_id.

    Uses a 5-document fixture (2 matching + 3 non-matching) so BM25Okapi's
    IDF for the query term 'tool' is positive (n=2, N=5). The two matching
    docs have identical content and are inserted in reverse lexical order,
    so the tie-break by tool_id is the only thing that determines order.
    """
    tools = [
        Tool(tool_id="b.tool", server="b", name="tool",
             description="a tool that does things",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="a.tool", server="a", name="tool",
             description="a tool that does things",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="c.other", server="c", name="other",
             description="unrelated description one",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="d.other", server="d", name="other",
             description="unrelated description two",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="e.other", server="e", name="other",
             description="unrelated description three",
             input_schema={"type": "object", "properties": {}}),
    ]
    reg = InMemoryToolRegistry(tools)
    retriever = BM25Retriever(reg)
    results = await retriever.retrieve(_query("tool"), top_k=5)
    # Both a.tool and b.tool have identical docs -> identical score.
    # Tie broken by tool_id lexicographically: a.tool < b.tool.
    ids = [r.tool_id for r in results]
    assert ids[:2] == ["a.tool", "b.tool"]


@pytest.mark.asyncio
async def test_bm25_empty_query_returns_empty(retriever):
    """An empty query abstains."""
    results = await retriever.retrieve(_query(""), top_k=5)
    assert results == []


@pytest.mark.asyncio
async def test_bm25_score_threshold_drops_weak_matches(retriever):
    """With a high threshold, weak matches are dropped."""
    # With default threshold 0.0, "issue" returns results.
    low = await retriever.retrieve(_query("issue"), top_k=5)
    assert len(low) > 0
    # With a very high threshold, nothing passes.
    high_retriever = BM25Retriever(
        retriever._registry, score_threshold=100.0,
    )
    high = await high_retriever.retrieve(_query("issue"), top_k=5)
    assert high == []


@pytest.mark.asyncio
async def test_bm25_score_threshold_is_configurable():
    """The score_threshold parameter is stored and applied."""
    tools = [
        Tool(tool_id="a.one", server="a", name="one",
             description="alpha beta gamma",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="b.two", server="b", name="two",
             description="delta epsilon zeta",
             input_schema={"type": "object", "properties": {}}),
        Tool(tool_id="c.three", server="c", name="three",
             description="eta theta iota",
             input_schema={"type": "object", "properties": {}}),
    ]
    reg = InMemoryToolRegistry(tools)
    retriever_default = BM25Retriever(reg)
    retriever_high = BM25Retriever(reg, score_threshold=100.0)
    # "alpha" appears in 1 of 3 docs -> positive IDF -> positive score
    assert (await retriever_default.retrieve(_query("alpha"), top_k=5))
    assert (await retriever_high.retrieve(_query("alpha"), top_k=5)) == []