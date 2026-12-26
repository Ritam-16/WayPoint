"""Run the dense retriever against the benchmark splits.

Usage:
    python scripts/run_eval_dense.py --split val
    python scripts/run_eval_dense.py --split val --sweep-thresholds 0.5 0.6 0.7 0.8
    python scripts/run_eval_dense.py --split test   # evaluation only, no sweep
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from waypoint.config import settings
from waypoint.corpus.loader import load_tools
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.eval.harness import run_eval
from waypoint.retrieval.dense import TUNED_SCORE_THRESHOLD, DenseRetriever

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")


async def eval_one(split: str, threshold: float, top_k: int) -> None:
    registry = InMemoryToolRegistry(load_tools(CORPUS_PATH))
    retriever = DenseRetriever(
        registry,
        model_name=settings.embedding_model,
        score_threshold=threshold,
    )
    metrics = await run_eval(retriever, registry, split=split, top_k=top_k)
    print(f"=== split: {split} | threshold: {threshold} ===")
    print(metrics.model_dump_json(indent=2))
    print()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["dev", "val", "test", "all"], default="all",
    )
    parser.add_argument(
        "--threshold", type=float, default=TUNED_SCORE_THRESHOLD,
    )
    parser.add_argument(
        "--sweep-thresholds", type=float, nargs="+", default=None,
    )
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    # Guard: threshold tuning on the test split is not allowed.
    if args.sweep_thresholds and args.split == "test":
        parser.error(
            "Threshold tuning on the test split is not allowed. "
            "Use --split val instead."
        )

    splits = ["dev", "val"] if args.split == "all" else [args.split]
    if args.sweep_thresholds:
        for t in args.sweep_thresholds:
            for split in splits:
                await eval_one(split, t, args.top_k)
    else:
        for split in splits:
            await eval_one(split, args.threshold, args.top_k)


if __name__ == "__main__":
    asyncio.run(main())