"""BM25 retriever for Waypoint.

Implements the Retriever protocol. The corpus for BM25 is the tool catalog:
each tool is a document built from its name, description, and schema
property names. The query is tokenized the same way.

BM25Okapi is used (not BM25Plus): its IDF goes negative/zero for terms
that appear in most of the corpus, which is the signal the retriever uses
to abstain (return []) when nothing matches well enough.

A configurable `score_threshold` (default 0.0) is applied to each score;
results with `score <= threshold` are dropped. Tune the threshold on the
validation split, never on test (BENCHMARK.md §8).
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from waypoint.corpus.schema import Query, RetrievedTool, Tool
from waypoint.interfaces import ToolRegistry


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MIN_TOKEN_LEN = 3

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "have", "will",
    "can", "you", "your", "our", "its", "are", "was", "were", "not", "but",
    "all", "any", "some", "into", "onto", "upon", "than", "then", "when",
    "where", "which", "while", "who", "whom", "whose", "why", "how", "what",
    "via", "per", "out", "off", "too", "very", "just", "also", "only",
    "over", "under", "above", "below", "between", "through", "during",
    "has", "had", "been", "being", "does", "did", "doing", "done",
    "one", "two", "use", "used", "using",
}
TUNED_SCORE_THRESHOLD = 5.0


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens.

    Drops tokens shorter than 3 characters and common English stopwords
    (the, and, for, ...) so they don't produce spurious matches.
    """
    return [
        tok for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) >= _MIN_TOKEN_LEN and tok not in _STOPWORDS
    ]


class BM25Retriever:
    """BM25Okapi retriever over the tool registry.

    The document for each tool is its name + description + schema property
    names, tokenized with `tokenize`. The query is tokenized the same way.

    Retrieval is deterministic: tied scores are broken by tool_id
    lexicographically (BENCHMARK.md §4). Results with score <=
    score_threshold are dropped, so the retriever abstains (returns [])
    when nothing matches well enough.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        k1: float = 1.5,
        b: float = 0.75,
        score_threshold: float = 0.0,
    ) -> None:
        self._registry = registry
        self._k1 = k1
        self._b = b
        self._score_threshold = score_threshold

        tools: list[Tool] = registry.list_all()
        self._tools: list[Tool] = tools
        self._tool_ids: list[str] = [t.tool_id for t in tools]
        self._documents: list[list[str]] = [self._tokenize_tool(t) for t in tools]
        self._index = BM25Okapi(self._documents, k1=k1, b=b)

    def _tokenize_tool(self, tool: Tool) -> list[str]:
        """Build the token list for a tool's document."""
        parts = [tool.name, tool.description]
        props = tool.input_schema.get("properties", {})
        if isinstance(props, dict):
            parts.extend(props.keys())
        return tokenize(" ".join(parts))

    async def retrieve(self, query: Query, top_k: int) -> list[RetrievedTool]:
        """Return up to top_k tools ranked by BM25 score, best first.

        Returns [] if the query has no tokens, or if no tool scores above
        score_threshold (the retriever abstains).
        """
        tokens = tokenize(query.text)
        if not tokens:
            return []
        scores = self._index.get_scores(tokens)
        # Rank: highest score first; ties broken by tool_id lexicographically.
        ranked = sorted(
            range(len(self._tools)),
            key=lambda i: (-scores[i], self._tool_ids[i]),
        )
        results: list[RetrievedTool] = []
        for rank, idx in enumerate(ranked[:top_k], start=1):
            score = float(scores[idx])
            if score <= self._score_threshold:
                break
            results.append(RetrievedTool(
                tool_id=self._tool_ids[idx],
                score=score,
                rank=rank,
                retriever_name=self.name(),
            ))
        return results

    def name(self) -> str:
        return "bm25"