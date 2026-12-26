"""Dense (embedding-based) retriever for Waypoint.

Implements the Retriever protocol. Each tool is embedded from its name +
description + schema property names. A query is embedded the same way and
retrieved by cosine similarity.

Cosine similarity range: [-1, 1]. L2 normalization makes dot product equal
to cosine similarity (it does not change the range). A threshold of 0.7 is
an empirical cutoff tuned on validation, not a universal boundary.

Embedding model: BAAI/bge-small-en-v1.5 by default. Sentence-Transformers
is used; models are cached on disk by the library.

Vector index: at 200 tools, a numpy matrix + matrix-vector multiply is
fast (sub-millisecond for the similarity step; the query embedding is
the dominant cost). No FAISS needed at this scale.

A configurable `score_threshold` is applied to cosine similarity; results
with `score < threshold` are dropped. Tune on validation, never on test
(BENCHMARK.md §8).
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from waypoint.corpus.schema import Query, RetrievedTool, Tool
from waypoint.interfaces import ToolRegistry

# Tuned on the validation split (BENCHMARK.md §8). Do not tune on test.
TUNED_SCORE_THRESHOLD = 0.7


class DenseRetriever:
    """Embedding-based retriever over the tool registry."""

    def __init__(
        self,
        registry: ToolRegistry,
        model_name: str = "BAAI/bge-small-en-v1.5",
        score_threshold: float = TUNED_SCORE_THRESHOLD,
        model: SentenceTransformer | None = None,
    ) -> None:
        self._registry = registry
        self._model_name = model_name
        self._score_threshold = score_threshold

        # Allow injecting a pre-loaded model (for tests: avoids reloading
        # the embedding model and re-embedding the documents per test).
        self._model = model if model is not None else SentenceTransformer(model_name)

        tools: list[Tool] = registry.list_all()
        self._tools: list[Tool] = tools
        self._tool_ids: list[str] = [t.tool_id for t in tools]

        documents = [self._document_for(t) for t in tools]
        embeddings = self._model.encode(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        self._doc_embeddings: np.ndarray = np.asarray(embeddings, dtype=np.float32)

    def _document_for(self, tool: Tool) -> str:
        """Build the text representation of a tool."""
        parts = [tool.name, tool.description]
        props = tool.input_schema.get("properties", {})
        if isinstance(props, dict) and props:
            parts.append(" ".join(props.keys()))
        return " ".join(p for p in parts if p)

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        """Return up to top_k tools ranked by cosine similarity, best first.

        Returns [] if the query is empty or if no tool scores at or above
        score_threshold (the retriever abstains).
        """
        text = query.text.strip()
        if not text:
            return []

        q_emb = self._model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)

        # Cosine similarity = dot product of L2-normalized vectors.
        # Scores are in [-1, 1].
        scores = self._doc_embeddings @ q_emb

        # Rank: highest score first; ties broken by tool_id lexicographically.
        ranked = sorted(
            range(len(self._tools)),
            key=lambda i: (-float(scores[i]), self._tool_ids[i]),
        )

        results: list[RetrievedTool] = []
        for rank, idx in enumerate(ranked[:top_k], start=1):
            score = float(scores[idx])
            if score < self._score_threshold:
                break
            results.append(RetrievedTool(
                tool_id=self._tool_ids[idx],
                score=score,
                rank=rank,
                retriever_name=self.name(),
            ))
        return results

    def name(self) -> str:
        return "dense"