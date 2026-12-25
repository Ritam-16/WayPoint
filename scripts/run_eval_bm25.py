"""Run the BM25 retriever against the benchmark splits.

Usage:
    python scripts/run_eval_bm25.py
    python scripts/run_eval_bm25.py --split val --threshold 1.0
    python scripts/run_eval_bm25.py --sweep-thresholds 0.0 0.5 1.0 2.0
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from waypoint.corpus.loader import load_tools
from waypoint.corpus.registry import InMemoryToolRegistry
from waypoint.eval.harness import run_eval
from waypoint.retrieval.bm25 import BM25Retriever, TUNED_SCORE_THRESHOLD

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")


async def eval_one(split: str, threshold: float, top_k: int) -> None:
    registry = InMemoryToolRegistry(load_tools(CORPUS_PATH))
    retriever = BM25Retriever(registry, score_threshold=threshold)
    metrics = await run_eval(retriever, registry, split=split, top_k=top_k)
    print(f"=== split: {split} | threshold: {threshold} ===")
    print(metrics.model_dump_json(indent=2))
    print()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "val", "test", "all"], default="all")
    parser.add_argument("--threshold", type=float, default=TUNED_SCORE_THRESHOLD,)
    parser.add_argument("--sweep-thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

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