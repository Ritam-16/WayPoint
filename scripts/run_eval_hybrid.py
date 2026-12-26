"""Run hybrid and hybrid+rerank retrievers against the benchmark splits.

Usage:
    python scripts/run_eval_hybrid.py --split val
    python scripts/run_eval_hybrid.py --split dev
    python scripts/run_eval_hybrid.py --split test
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from waypoint.config import settings
from waypoint.corpus.loader import load_tools
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.eval.harness import run_eval
from waypoint.retrieval.bm25 import TUNED_SCORE_THRESHOLD as BM25_THRESHOLD
from waypoint.retrieval.bm25 import BM25Retriever
from waypoint.retrieval.dense import TUNED_SCORE_THRESHOLD as DENSE_THRESHOLD
from waypoint.retrieval.dense import DenseRetriever
from waypoint.retrieval.hybrid import HybridRetriever
from waypoint.retrieval.rerank import RerankRetriever

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "val", "test", "all"], default="all")
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    registry = InMemoryToolRegistry(load_tools(CORPUS_PATH))

    bm25 = BM25Retriever(registry, score_threshold=BM25_THRESHOLD)
    dense = DenseRetriever(
        registry,
        model_name=settings.embedding_model,
        score_threshold=DENSE_THRESHOLD,
    )
    hybrid = HybridRetriever(bm25, dense, rrf_k=settings.rrf_k)
    rerank = RerankRetriever(
        hybrid,
        registry,
        model_name=settings.reranker_model,
        candidate_k=50,
        rerank_top_k=5,
    )

    splits = ["dev", "val"] if args.split == "all" else [args.split]
    for split in splits:
        for label, retriever in [("hybrid", hybrid), ("hybrid_rerank", rerank)]:
            metrics = await run_eval(retriever, registry, split=split, top_k=args.top_k)
            print(f"=== split: {split} | retriever: {label} ===")
            print(metrics.model_dump_json(indent=2))
            print()


if __name__ == "__main__":
    asyncio.run(main())