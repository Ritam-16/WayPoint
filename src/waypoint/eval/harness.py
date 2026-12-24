"""The evaluation harness: run a retriever over a split and compute metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path

from waypoint.corpus.loader import load_queries
from waypoint.corpus.schema import Metrics, Query
from waypoint.eval.metrics import aggregate_metrics
from waypoint.interfaces import Retriever, ToolRegistry


class RetrievalEvaluator:
    """Evaluator implementation: runs a retriever over queries, computes metrics."""

    def __init__(self, registry: ToolRegistry) -> None:
        self._registry = registry

    async def evaluate(
        self,
        retriever: Retriever,
        queries: list[Query],
        top_k: int = 50,
    ) -> Metrics:
        acceptable_by_query: dict[str, set[str]] = {}
        retrieved_by_query: dict[str, list[str]] = {}
        query_class_by_query: dict[str, str] = {}

        latencies_ms: list[float] = []

        for q in queries:
            acceptable_by_query[q.query_id] = set(q.acceptable_tool_ids)
            query_class_by_query[q.query_id] = q.query_class

            t0 = time.perf_counter()
            results = await retriever.retrieve(q, top_k=top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies_ms.append(elapsed_ms)

            retrieved_by_query[q.query_id] = [r.tool_id for r in results]

        agg = aggregate_metrics(
            acceptable_by_query=acceptable_by_query,
            retrieved_by_query=retrieved_by_query,
            query_class_by_query=query_class_by_query,
        )

        mean_latency = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
        p95_latency = (
            sorted(latencies_ms)[int(0.95 * len(latencies_ms))]
            if len(latencies_ms) >= 2
            else mean_latency
    )

        return Metrics(
            retriever_name=retriever.name(),
            registry_version=self._registry.version(),
            hit_at_1=agg.get("hit_at_1", 0.0),
            hit_at_5=agg.get("hit_at_5", 0.0),
            mrr=agg.get("mrr", 0.0),
            no_match_precision=agg.get("no_match_precision", 0.0),
            no_match_recall=agg.get("no_match_recall", 0.0),
            mean_latency_ms=mean_latency,
            p95_latency_ms=p95_latency,
            per_class=agg.get("per_class", {}),
    )


def load_split(split_name: str, queries_path: Path, splits_path: Path) -> list[Query]:
    """Load the queries belonging to a named split (dev/val/test)."""
    queries = load_queries(queries_path)
    splits = json.loads(splits_path.read_text())
    if split_name not in splits:
        raise ValueError(f"unknown split {split_name!r}; expected one of {list(splits)}")
    ids = set(splits[split_name])
    selected = [q for q in queries if q.query_id in ids]
    if not selected:
        raise ValueError(f"split {split_name!r} contains no queries")
    return selected


async def run_eval(
    retriever: Retriever,
    registry: ToolRegistry,
    split: str,
    queries_path: Path = Path("data/queries/queries_v1.jsonl"),
    splits_path: Path = Path("data/queries/splits.json"),
    top_k: int = 50,
) -> Metrics:
    """Convenience: load split, run evaluator, return Metrics."""
    queries = load_split(split, queries_path, splits_path)
    evaluator = RetrievalEvaluator(registry)
    return await evaluator.evaluate(retriever, queries, top_k=top_k)