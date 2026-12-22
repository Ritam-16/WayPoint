"""Tests for the query set: invariants, splits, and label correctness."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from waypoint.corpus.loader import load_tools, load_queries
from waypoint.corpus.registry import InMemoryToolRegistry

CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")
QUERIES_PATH = Path("data/queries/queries_v1.jsonl")
SPLITS_PATH = Path("data/queries/splits.json")

pytestmark = pytest.mark.skipif(
    not QUERIES_PATH.exists(),
    reason=f"{QUERIES_PATH} not built yet — run scripts/build_queries.py",
)


# ---------------------------------------------------------------------------
# Query invariants (from docs/BENCHMARK.md §2)
# ---------------------------------------------------------------------------


def test_query_count():
    queries = load_queries(QUERIES_PATH)
    assert len(queries) == 300


def test_unique_query_ids():
    queries = load_queries(QUERIES_PATH)
    ids = [q.query_id for q in queries]
    assert len(ids) == len(set(ids))


def test_all_query_classes_present():
    queries = load_queries(QUERIES_PATH)
    classes = Counter(q.query_class for q in queries)
    assert classes["easy"] == 138, f"expected 138 easy, got {classes['easy']}"
    assert classes["hard_negative"] == 90, f"expected 90 hard_negative, got {classes['hard_negative']}"
    assert classes["ambiguous"] == 30, f"expected 30 ambiguous, got {classes['ambiguous']}"
    assert classes["no_match"] == 30, f"expected 30 no_match, got {classes['no_match']}"
    assert classes["cross_server"] == 12, f"expected 12 cross_server, got {classes['cross_server']}"

def test_acceptable_tool_ids_exist_in_corpus():
    queries = load_queries(QUERIES_PATH)
    tools = load_tools(CORPUS_PATH)
    valid_ids = {t.tool_id for t in tools}
    for q in queries:
        for tid in q.acceptable_tool_ids:
            assert tid in valid_ids, f"{q.query_id}: acceptable tool {tid!r} not in corpus"


def test_no_match_queries_have_empty_acceptable_set():
    queries = load_queries(QUERIES_PATH)
    for q in queries:
        if q.query_class == "no_match":
            assert q.acceptable_tool_ids == [], \
                f"{q.query_id}: no_match query has acceptable tools {q.acceptable_tool_ids}"


def test_non_no_match_queries_have_acceptable_set():
    queries = load_queries(QUERIES_PATH)
    for q in queries:
        if q.query_class != "no_match":
            assert len(q.acceptable_tool_ids) >= 1, \
                f"{q.query_id}: {q.query_class} query has no acceptable tools"


def test_ambiguous_and_cross_server_have_multiple_acceptable():
    queries = load_queries(QUERIES_PATH)
    for q in queries:
        if q.query_class in ("ambiguous", "cross_server"):
            assert len(q.acceptable_tool_ids) >= 2, \
                f"{q.query_id}: {q.query_class} query should have >=2 acceptable tools"


# ---------------------------------------------------------------------------
# Split invariants
# ---------------------------------------------------------------------------


def test_splits_file_exists_and_loads():
    splits = json.loads(SPLITS_PATH.read_text())
    assert set(splits.keys()) == {"dev", "val", "test"}


def test_split_counts():
    splits = json.loads(SPLITS_PATH.read_text())
    assert len(splits["dev"]) == 180
    assert len(splits["val"]) == 60
    assert len(splits["test"]) == 60
    total = sum(len(v) for v in splits.values())
    assert total == 300


def test_every_query_in_exactly_one_split():
    queries = load_queries(QUERIES_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    all_split_ids = splits["dev"] + splits["val"] + splits["test"]
    query_ids = [q.query_id for q in queries]
    assert sorted(all_split_ids) == sorted(query_ids)


def test_no_paraphrase_group_spans_splits():
    queries = load_queries(QUERIES_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    query_split = {}
    for split_name, ids in splits.items():
        for qid in ids:
            query_split[qid] = split_name

    by_group: dict[str, set[str]] = {}
    for q in queries:
        if q.paraphrase_group:
            by_group.setdefault(q.paraphrase_group, set()).add(q.query_id)

    for group, qids in by_group.items():
        group_splits = {query_split[qid] for qid in qids}
        assert len(group_splits) <= 1, \
            f"paraphrase group {group} spans splits {group_splits}"


# ---------------------------------------------------------------------------
# Per-class split distribution
# ---------------------------------------------------------------------------


def test_each_class_distributed_across_all_splits():
    queries = load_queries(QUERIES_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    query_by_id = {q.query_id: q for q in queries}
    query_split = {}
    for split_name, ids in splits.items():
        for qid in ids:
            query_split[qid] = split_name

    for cls in ("easy", "hard_negative", "ambiguous", "no_match", "cross_server"):
        class_splits = Counter(
            query_split[q.query_id]
            for q in queries if q.query_class == cls
        )
        # Every class should appear in at least val or test (not all in dev)
        assert class_splits["dev"] + class_splits["val"] + class_splits["test"] > 0
        assert class_splits["val"] + class_splits["test"] > 0, \
            f"class {cls} has no val/test queries"