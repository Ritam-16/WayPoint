"""Scoring functions for retrieval evaluation.

Implements the scoring rules frozen in docs/BENCHMARK.md §4.
"""

from __future__ import annotations


def hit_at_k(acceptable: set[str], retrieved: list[str], k: int) -> int:
    """1 if any acceptable tool is in the top-k retrieved, else 0.

    Returns 0 for no-match queries (empty acceptable set).
    """
    if not acceptable:
        return 0
    return 1 if any(tid in acceptable for tid in retrieved[:k]) else 0


def reciprocal_rank(acceptable: set[str], retrieved: list[str]) -> float:
    """1 / rank of the first acceptable tool, or 0.0 if none in the list.

    Rank is 1-based. Returns 0.0 for no-match queries.
    """
    if not acceptable:
        return 0.0
    for rank, tid in enumerate(retrieved, start=1):
        if tid in acceptable:
            return 1.0 / rank
    return 0.0


def no_match_hit(acceptable: set[str], retrieved: list[str]) -> int:
    """1 if the system correctly abstained on a no-match query, else 0.

    Raises ValueError if called on a non-no-match query.
    """
    if acceptable:
        raise ValueError("no_match_hit called on a query with acceptable tools")
    return 1 if len(retrieved) == 0 else 0


def aggregate_metrics(
    acceptable_by_query: dict[str, set[str]],
    retrieved_by_query: dict[str, list[str]],
    query_class_by_query: dict[str, str],
    k_values: tuple[int, ...] = (1, 5),
    mrr_k: int = 50,
) -> dict:
    """Compute aggregate metrics over a set of queries.

    Returns a dict with overall metrics and a per-class breakdown.
    """
    n = len(acceptable_by_query)
    if n == 0:
        raise ValueError("no queries to aggregate")

    hits: dict[int, list[int]] = {k: [] for k in k_values}
    rrs: list[float] = []

    no_match_total = 0
    no_match_correct = 0
    # False positives for no-match precision: non-no-match queries where
    # the system incorrectly abstained (returned an empty list).
    no_match_false_positives = 0

    for qid, acceptable in acceptable_by_query.items():
        retrieved = retrieved_by_query.get(qid, [])
        if not acceptable:
            no_match_total += 1
            no_match_correct += no_match_hit(acceptable, retrieved)
            continue

        # Non-no-match query: does the system abstain?
        if len(retrieved) == 0:
            no_match_false_positives += 1

        for k in k_values:
            hits[k].append(hit_at_k(acceptable, retrieved, k))
        rrs.append(reciprocal_rank(acceptable, retrieved[:mrr_k]))

    overall = {
        f"hit_at_{k}": sum(v) / len(v) if v else 0.0
        for k, v in hits.items()
    }
    overall["mrr"] = sum(rrs) / len(rrs) if rrs else 0.0

    if no_match_total > 0:
        # Precision: TP / (TP + FP)
        # TP = no_match_correct, FP = no_match_false_positives
        denom_precision = no_match_correct + no_match_false_positives
        overall["no_match_precision"] = (
            no_match_correct / denom_precision if denom_precision > 0 else 0.0
        )
        # Recall: TP / (TP + FN) = no_match_correct / no_match_total
        overall["no_match_recall"] = no_match_correct / no_match_total
    else:
        overall["no_match_precision"] = 1.0
        overall["no_match_recall"] = 1.0

    # Per-class breakdown
    per_class: dict[str, dict[str, float]] = {}
    for cls in set(query_class_by_query.values()):
        cls_qids = [qid for qid, c in query_class_by_query.items() if c == cls]
        if not cls_qids:
            continue
        cls_acceptable = {qid: acceptable_by_query[qid] for qid in cls_qids}
        cls_retrieved = {qid: retrieved_by_query.get(qid, []) for qid in cls_qids}

        if cls == "no_match":
            correct = sum(
                no_match_hit(cls_acceptable[qid], cls_retrieved[qid])
                for qid in cls_qids
            )
            per_class[cls] = {
                "count": len(cls_qids),
                "no_match_hit_rate": correct / len(cls_qids),
            }
        else:
            cls_hits = {
                k: [hit_at_k(cls_acceptable[qid], cls_retrieved[qid], k) for qid in cls_qids]
                for k in k_values
            }
            cls_rrs = [
                reciprocal_rank(cls_acceptable[qid], cls_retrieved[qid][:mrr_k])
                for qid in cls_qids
            ]
            entry = {
                "count": len(cls_qids),
                "mrr": sum(cls_rrs) / len(cls_rrs) if cls_rrs else 0.0,
            }
            for k, v in cls_hits.items():
                entry[f"hit_at_{k}"] = sum(v) / len(v) if v else 0.0
            per_class[cls] = entry

    return {**overall, "per_class": per_class}