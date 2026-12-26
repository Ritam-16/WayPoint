"""Cross-encoder reranker for Waypoint.

Wraps a Retriever (typically the HybridRetriever) with a cross-encoder
rerank stage. The inner retriever returns the top-N candidates (N=50 by
default); the cross-encoder scores each (query, tool_doc) pair jointly;
the top-K (K=5 by default) by cross-encoder score are returned.

The cross-encoder model is BAAI/bge-reranker-base by default. It's slower
than the bi-encoder (each (query, doc) pair is a full forward pass) but
more accurate because it can attend to both the query and the doc together.

Rerank is a *refinement* stage: it doesn't abstain on its own — it
reranks whatever the inner retriever returned. If the inner retriever
returned [], the reranker returns [].
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from waypoint.corpus.schema import Query, RetrievedTool, Tool
from waypoint.interfaces import Retriever, ToolRegistry


class RerankRetriever:
    """Wraps a Retriever with a cross-encoder rerank stage."""

    def __init__(
        self,
        inner: Retriever,
        registry: ToolRegistry,
        model_name: str = "BAAI/bge-reranker-base",
        candidate_k: int = 50,
        rerank_top_k: int = 5,
        model: CrossEncoder | None = None,
    ) -> None:
        self._inner = inner
        self._registry = registry
        self._candidate_k = candidate_k
        self._rerank_top_k = rerank_top_k
        self._model = model if model is not None else CrossEncoder(model_name)

        # Precompute the text representation for every tool (used as the
        # cross-encoder's document input).
        self._doc_texts: dict[str, str] = {
            t.tool_id: self._document_for(t)
            for t in registry.list_all()
        }

    def _document_for(self, tool: Tool) -> str:
        parts = [tool.name, tool.description]
        props = tool.input_schema.get("properties", {})
        if isinstance(props, dict) and props:
            parts.append(" ".join(props.keys()))
        return " ".join(p for p in parts if p)

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        # Get candidates from the inner retriever.
        candidates = await self._inner.retrieve(query, top_k=self._candidate_k)
        if not candidates:
            return []

        # Build (query, doc) pairs for the cross-encoder.
        pairs = [
            (query.text, self._doc_texts.get(c.tool_id, ""))
            for c in candidates
        ]
        scores = self._model.predict(pairs)
        # scores is a numpy array of floats, one per pair

        # Rank: highest cross-encoder score first; ties broken by tool_id.
        ranked = sorted(
            zip(candidates, scores),
            key=lambda pair: (-float(pair[1]), pair[0].tool_id),
        )

        # Return at most min(top_k, rerank_top_k) results.
        n = min(top_k, self._rerank_top_k)
        results: list[RetrievedTool] = []
        for rank, (candidate, score) in enumerate(ranked[:n], start=1):
            results.append(RetrievedTool(
                tool_id=candidate.tool_id,
                score=float(score),
                rank=rank,
                retriever_name=self.name(),
            ))
        return results

    def name(self) -> str:
        return "hybrid_rerank"