"""Integration test for the evaluation harness with the expose-all baseline."""

from __future__ import annotations

from pathlib import Path

import pytest

from waypoint.corpus.loader import load_tools
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.eval.baselines import ExposeAllRetriever
from waypoint.eval.harness import RetrievalEvaluator, load_split

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")
QUERIES_PATH = Path("data/queries/queries_v1.jsonl")
SPLITS_PATH = Path("data/queries/splits.json")

pytestmark = pytest.mark.skipif(
    not QUERIES_PATH.exists(),
    reason="queries not built yet",
)


@pytest.fixture
def registry():
    return InMemoryToolRegistry(load_tools(CORPUS_PATH))


@pytest.mark.asyncio
async def test_expose_all_runs_end_to_end(registry):
    """The expose-all baseline runs, produces Metrics, and doesn't crash."""
    queries = load_split("val", QUERIES_PATH, SPLITS_PATH)
    retriever = ExposeAllRetriever(registry)
    evaluator = RetrievalEvaluator(registry)

    metrics = await evaluator.evaluate(retriever, queries, top_k=50)

    assert metrics.retriever_name == "expose_all"
    assert 0.0 <= metrics.hit_at_1 <= 1.0
    assert 0.0 <= metrics.hit_at_5 <= 1.0
    assert 0.0 <= metrics.mrr <= 1.0
    assert metrics.mean_latency_ms >= 0.0
    assert isinstance(metrics.per_class, dict)


@pytest.mark.asyncio
async def test_expose_all_with_top_k_200_has_mrr_above_zero(registry):
    """With top_k=200 all tools are returned, so every non-no-match query
    has its acceptable tool somewhere in the list, so MRR > 0."""
    queries = load_split("val", QUERIES_PATH, SPLITS_PATH)
    retriever = ExposeAllRetriever(registry)
    evaluator = RetrievalEvaluator(registry)

    metrics = await evaluator.evaluate(retriever, queries, top_k=200)
    assert metrics.mrr > 0.0, "with all tools returned, MRR should be > 0"

@pytest.mark.asyncio
async def test_expose_all_has_p95_and_registry_version(registry):
    """The Metrics object includes p95_latency_ms and registry_version."""
    queries = load_split("val", QUERIES_PATH, SPLITS_PATH)
    retriever = ExposeAllRetriever(registry)
    evaluator = RetrievalEvaluator(registry)

    metrics = await evaluator.evaluate(retriever, queries, top_k=200)

    assert metrics.p95_latency_ms >= 0.0
    assert metrics.registry_version != "", "registry_version must be set"
    assert len(metrics.registry_version) == 12, "version is 12-char hex"