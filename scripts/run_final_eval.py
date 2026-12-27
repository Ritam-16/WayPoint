"""Final evaluation on the test split — the frozen ablation.

Runs all four retrieval configurations on the test split, once. No tuning.
Thresholds and models are frozen (BM25 threshold=5.0, dense threshold=0.7,
RRF k=60, rerank candidate_k=50 / top_k=5).

Usage:
    python scripts/run_final_eval.py
"""

from __future__ import annotations

import asyncio
import json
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
RESULTS_PATH = Path("results/final_eval.json")


async def main() -> None:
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

    configs = [
        ("bm25", bm25),
        ("dense", dense),
        ("hybrid", hybrid),
        ("hybrid_rerank", rerank),
    ]

    all_metrics = {}
    for name, retriever in configs:
        metrics = await run_eval(retriever, registry, split="test", top_k=50)
        all_metrics[name] = metrics.model_dump()
        print(f"=== test | {name} ===")
        print(metrics.model_dump_json(indent=2))
        print()

    # Save raw results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(all_metrics, indent=2))

    # Print markdown summary table
    print("=" * 80)
    print("FINAL ABLATION TABLE — TEST SPLIT (n=60)")
    print("=" * 80)
    print()
    print("| Method | Hit@1 | Hit@5 | MRR | No-match precision | No-match recall | Latency mean (ms) | Latency p95 (ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, m in all_metrics.items():
        print(
            f"| {name} | {m['hit_at_1']:.3f} | {m['hit_at_5']:.3f} | "
            f"{m['mrr']:.3f} | {m['no_match_precision']:.3f} | "
            f"{m['no_match_recall']:.3f} | {m['mean_latency_ms']:.2f} | "
            f"{m['p95_latency_ms']:.2f} |"
        )
    print()
    print("Per-class hit@1 (test split):")
    print()
    print("| Class | n | " + " | ".join(name for name, _ in configs) + " |")
    print("|---|---|" + "|".join("---" for _ in configs) + "|")
    classes = ["easy", "hard_negative", "ambiguous", "cross_server", "no_match"]
    for cls in classes:
        row = [cls]
        n = None
        for name, m in all_metrics.items():
            pc = m["per_class"].get(cls)
            if pc is None:
                row.append("—")
                continue
            if n is None:
                n = int(pc.get("count", 0))
            if cls == "no_match":
                row.append(f"{pc.get('no_match_hit_rate', 0.0):.3f}")
            else:
                row.append(f"{pc.get('hit_at_1', 0.0):.3f}")
        print(f"| {row[0]} | {n if n is not None else 0} | " + " | ".join(row[1:]) + " |")
    print()
    print(f"Raw results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())