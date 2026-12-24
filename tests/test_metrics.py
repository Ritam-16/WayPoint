"""Unit tests for the scoring functions in waypoint.eval.metrics."""

from waypoint.eval.metrics import (
    aggregate_metrics,
    hit_at_k,
    no_match_hit,
    reciprocal_rank,
)


def test_hit_at_k_finds_acceptable():
    assert hit_at_k({"a"}, ["a", "b", "c"], k=1) == 1
    assert hit_at_k({"a"}, ["b", "a", "c"], k=5) == 1


def test_hit_at_k_misses_acceptable():
    assert hit_at_k({"a"}, ["b", "c", "d"], k=5) == 0


def test_hit_at_k_empty_acceptable_returns_zero():
    assert hit_at_k(set(), ["a", "b"], k=5) == 0


def test_hit_at_k_respects_cutoff():
    assert hit_at_k({"a"}, ["b", "c", "a"], k=2) == 0
    assert hit_at_k({"a"}, ["b", "c", "a"], k=3) == 1


def test_reciprocal_rank_first_position():
    assert reciprocal_rank({"a"}, ["a", "b", "c"]) == 1.0


def test_reciprocal_rank_second_position():
    assert reciprocal_rank({"a"}, ["b", "a", "c"]) == 0.5


def test_reciprocal_rank_third_position():
    assert reciprocal_rank({"a"}, ["b", "c", "a"]) == 1.0 / 3


def test_reciprocal_rank_not_found():
    assert reciprocal_rank({"a"}, ["b", "c", "d"]) == 0.0


def test_reciprocal_rank_multiple_acceptable_uses_first():
    assert reciprocal_rank({"a", "b"}, ["c", "b", "a"]) == 0.5


def test_no_match_hit_abstains():
    assert no_match_hit(set(), []) == 1


def test_no_match_hit_does_not_abstain():
    assert no_match_hit(set(), ["a", "b"]) == 0


def test_no_match_hit_raises_on_non_no_match():
    import pytest
    with pytest.raises(ValueError):
        no_match_hit({"a"}, ["b"])


def test_aggregate_metrics_basic():
    acceptable = {"q1": {"a"}, "q2": {"b"}, "q3": set()}
    retrieved = {
        "q1": ["a", "x", "y"],
        "q2": ["x", "b", "y"],
        "q3": [],
    }
    query_class = {"q1": "easy", "q2": "easy", "q3": "no_match"}
    agg = aggregate_metrics(acceptable, retrieved, query_class)

    assert agg["hit_at_1"] == 0.5
    assert agg["hit_at_5"] == 1.0
    assert agg["mrr"] == 0.75
    assert agg["no_match_precision"] == 1.0
    assert agg["no_match_recall"] == 1.0
    assert agg["per_class"]["easy"]["hit_at_1"] == 0.5
    assert agg["per_class"]["no_match"]["no_match_hit_rate"] == 1.0


def test_aggregate_metrics_no_match_missed():
    acceptable = {"q1": {"a"}, "q2": set()}
    retrieved = {"q1": ["a"], "q2": ["b"]}
    query_class = {"q1": "easy", "q2": "no_match"}
    agg = aggregate_metrics(acceptable, retrieved, query_class)
    assert agg["no_match_precision"] == 0.0
    assert agg["no_match_recall"] == 0.0


def test_aggregate_metrics_empty_raises():
    import pytest
    with pytest.raises(ValueError):
        aggregate_metrics({}, {}, {})

def test_aggregate_metrics_no_match_precision_differs_from_recall():
    """Precision counts false positives (non-no-match queries where the
    system abstained); recall does not. A system that abstains on a
    servable query gets precision < 1 but recall can still be 1."""
    acceptable = {
        "q1": {"a"},      # servable, but system abstains (retrieved = [])
        "q2": set(),      # no-match, system correctly abstains
        "q3": set(),      # no-match, system correctly abstains
    }
    retrieved = {
        "q1": [],         # FP: abstained on a servable query
        "q2": [],         # TP: correctly abstained
        "q3": [],         # TP: correctly abstained
    }
    query_class = {"q1": "easy", "q2": "no_match", "q3": "no_match"}
    agg = aggregate_metrics(acceptable, retrieved, query_class)
    # TP=2, FP=1, FN=0
    # precision = 2 / (2 + 1) = 0.667
    # recall = 2 / (2 + 0) = 1.0
    assert abs(agg["no_match_precision"] - 2 / 3) < 1e-9
    assert abs(agg["no_match_recall"] - 1.0) < 1e-9
    assert agg["no_match_precision"] != agg["no_match_recall"]


def test_aggregate_metrics_no_match_precision_when_no_false_positives():
    """If the system never abstains on a servable query, precision = 1.0
    (as long as no-match queries are handled correctly)."""
    acceptable = {"q1": {"a"}, "q2": set()}
    retrieved = {"q1": ["a"], "q2": []}  # q2 correctly abstained
    query_class = {"q1": "easy", "q2": "no_match"}
    agg = aggregate_metrics(acceptable, retrieved, query_class)
    assert agg["no_match_precision"] == 1.0
    assert agg["no_match_recall"] == 1.0


def test_aggregate_metrics_no_match_all_missed():
    """If the system never abstains, precision = recall = 0.0."""
    acceptable = {"q1": {"a"}, "q2": set()}
    retrieved = {"q1": ["a"], "q2": ["b"]}  # q2 should abstain but didn't
    query_class = {"q1": "easy", "q2": "no_match"}
    agg = aggregate_metrics(acceptable, retrieved, query_class)
    assert agg["no_match_precision"] == 0.0
    assert agg["no_match_recall"] == 0.0