"""Hybrid retriever: BM25 + dense fused with Reciprocal Rank Fusion (RRF).

Implements the Retriever protocol. Both child retrievers are queried with
the same query; their ranked lists are fused by RRF:

    score(d) = sum over retrievers r of 1 / (k + rank_r(d))

where k is the RRF constant (default 60, from config.py).

Abstention rule: the hybrid abstains (returns []) unless BOTH child
retrievers found results. This fixes BM25's no-match weakness: dense
abstains on all no-match queries at threshold 0.7, so the hybrid abstains
whenever dense does. On real matches, dense returns results (dev/val
hit@5 = 1.0 at threshold 0.7), so the hybrid returns fused results.

Note: RRF fuses by *rank*, not by raw score, so the two retrievers'
score scales (BM25 unbounded, dense cosine in [-1, 1]) don't need
normalization.
"""

from __future__ import annotations

from waypoint.corpus.schema import Query, RetrievedTool
from waypoint.interfaces import Retriever


class HybridRetriever:
    """RRF fusion of a lexical and a dense retriever."""

    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        rrf_k: int = 60,
    ) -> None:
        self._bm25 = bm25
        self._dense = dense
        self._rrf_k = rrf_k

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        bm25_results = await self._bm25.retrieve(query, top_k=top_k)
        dense_results = await self._dense.retrieve(query, top_k=top_k)

        # Abstain unless BOTH retrievers found results.
        if not bm25_results or not dense_results:
            return []

        rrf_scores: dict[str, float] = {}
        for results in (bm25_results, dense_results):
            for r in results:
                rrf_scores[r.tool_id] = rrf_scores.get(r.tool_id, 0.0) + (
                    1.0 / (self._rrf_k + r.rank)
                )

        ranked_ids = sorted(
            rrf_scores.keys(),
            key=lambda tid: (-rrf_scores[tid], tid),
        )

        results: list[RetrievedTool] = []
        for rank, tid in enumerate(ranked_ids[:top_k], start=1):
            results.append(RetrievedTool(
                tool_id=tid,
                score=rrf_scores[tid],
                rank=rank,
                retriever_name=self.name(),
            ))
        return results

    def name(self) -> str:
        return "hybrid"