"""Tests for the query set: invariants, splits, and label correctness."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from waypoint.corpus.loader import load_queries, load_tools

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
    assert classes["easy"] == 241, f"expected 241 easy, got {classes['easy']}"
    assert classes["hard_negative"] == 16, f"expected 16 hard_negative, got {classes['hard_negative']}"
    assert classes["ambiguous"] == 10, f"expected 10 ambiguous, got {classes['ambiguous']}"
    assert classes["no_match"] == 30, f"expected 30 no_match, got {classes['no_match']}"
    assert classes["cross_server"] == 3, f"expected 3 cross_server, got {classes['cross_server']}"


def test_easy_queries_for_same_tool_share_paraphrase_group():
    """Two easy queries about the same tool must share a paraphrase_group,
    so they land in the same split."""
    queries = load_queries(QUERIES_PATH)
    by_tool: dict[str, list] = {}
    for q in queries:
        if q.query_class != "easy":
            continue
        tool_id = q.acceptable_tool_ids[0]
        by_tool.setdefault(tool_id, []).append(q)

    for tool_id, qs in by_tool.items():
        if len(qs) > 1:
            groups = {q.paraphrase_group for q in qs}
            assert len(groups) == 1, \
                f"{tool_id}: queries for same tool have different groups {groups}"
            assert None not in groups, \
                f"{tool_id}: queries for same tool have no paraphrase_group"


def test_easy_queries_for_same_tool_have_distinct_texts():
    """Two easy queries about the same tool must have different texts."""
    queries = load_queries(QUERIES_PATH)
    by_tool: dict[str, list] = {}
    for q in queries:
        if q.query_class != "easy":
            continue
        tool_id = q.acceptable_tool_ids[0]
        by_tool.setdefault(tool_id, []).append(q)

    for tool_id, qs in by_tool.items():
        if len(qs) > 1:
            texts = [q.text for q in qs]
            assert len(texts) == len(set(texts)), \
                f"{tool_id}: duplicate query texts {texts}"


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


def test_ambiguous_queries_share_action_object():
    """Every acceptable tool in an ambiguous query must share the same
    (action, object) — the query is not genuinely ambiguous otherwise."""
    import sys
    sys.path.insert(0, "scripts")
    from build_queries import _parse_tool_name

    queries = load_queries(QUERIES_PATH)
    tools = load_tools(CORPUS_PATH)
    tool_by_id = {t.tool_id: t for t in tools}

    for q in queries:
        if q.query_class != "ambiguous":
            continue
        parsed = [_parse_tool_name(tool_by_id[tid].name) for tid in q.acceptable_tool_ids]
        actions = {p[0] for p in parsed}
        objects = {p[1] for p in parsed}
        assert len(actions) == 1, f"{q.query_id}: mixed actions {actions}"
        assert len(objects) == 1, f"{q.query_id}: mixed objects {objects}"
        assert "" not in actions, f"{q.query_id}: unrecognized action"
        assert "" not in objects, f"{q.query_id}: unrecognized object"


def test_cross_server_queries_share_action_object():
    """Cross-server queries must share (action, object) AND span >=2 servers."""
    import sys
    sys.path.insert(0, "scripts")
    from build_queries import _parse_tool_name

    queries = load_queries(QUERIES_PATH)
    tools = load_tools(CORPUS_PATH)
    tool_by_id = {t.tool_id: t for t in tools}

    for q in queries:
        if q.query_class != "cross_server":
            continue
        acceptable_tools = [tool_by_id[tid] for tid in q.acceptable_tool_ids]
        parsed = [_parse_tool_name(t.name) for t in acceptable_tools]
        actions = {p[0] for p in parsed}
        objects = {p[1] for p in parsed}
        assert len(actions) == 1, f"{q.query_id}: mixed actions {actions}"
        assert len(objects) == 1, f"{q.query_id}: mixed objects {objects}"
        # Cross-server queries must span at least two servers
        servers = {t.server for t in acceptable_tools}
        assert len(servers) >= 2, \
            f"{q.query_id}: cross_server query acceptable tools on only one server: {servers}"


def test_hard_negative_queries_have_distractors():
    """Every hard-negative query's correct tool must have >=2 same-server
    distractors in the corpus (semantically close wrong tools)."""
    import sys
    sys.path.insert(0, "scripts")
    from build_queries import find_hard_negative_distractors

    queries = load_queries(QUERIES_PATH)
    tools = load_tools(CORPUS_PATH)
    tool_by_id = {t.tool_id: t for t in tools}

    for q in queries:
        if q.query_class != "hard_negative":
            continue
        correct_id = q.acceptable_tool_ids[0]
        correct = tool_by_id[correct_id]
        distractors = find_hard_negative_distractors(correct, tools, min_distractors=2)
        assert len(distractors) >= 2, \
            f"{q.query_id}: correct tool {correct_id} has <2 distractors: {distractors}"


def test_no_match_queries_have_distinct_texts():
    """No-match queries must be distinct — no cycling of templates."""
    queries = load_queries(QUERIES_PATH)
    no_match_texts = [q.text for q in queries if q.query_class == "no_match"]
    assert len(no_match_texts) == len(set(no_match_texts)), \
        f"duplicate no-match texts: {len(no_match_texts) - len(set(no_match_texts))} duplicates"


def test_no_match_queries_pass_lexical_screening():
    """No-match queries should pass the lexical screening filter (no tool's
    name+description contains all the query's significant words).

    NOTE: This confirms the generator's filter behaves consistently. It does
    NOT confirm the queries are genuinely unanswerable — that requires
    manual semantic review, documented in docs/BENCHMARK.md §3.
    """
    import sys
    sys.path.insert(0, "scripts")
    from build_queries import verify_no_match_queries

    queries = load_queries(QUERIES_PATH)
    tools = load_tools(CORPUS_PATH)
    no_match_texts = [q.text for q in queries if q.query_class == "no_match"]
    _genuine, rejected = verify_no_match_queries(tools, no_match_texts)
    assert len(rejected) == 0, f"no-match queries that a tool could serve: {rejected}"


def test_paraphrase_group_has_one_query_class():
    """Every paraphrase group must contain queries of a single class."""
    queries = load_queries(QUERIES_PATH)
    by_group: dict[str, set[str]] = {}
    for q in queries:
        if q.paraphrase_group:
            by_group.setdefault(q.paraphrase_group, set()).add(q.query_class)
    for group, classes in by_group.items():
        assert len(classes) == 1, \
            f"{group}: contains multiple query classes {classes}"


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
    query_split = {}
    for split_name, ids in splits.items():
        for qid in ids:
            query_split[qid] = split_name

    for cls in ("easy", "hard_negative", "ambiguous", "no_match", "cross_server"):
        class_splits = Counter(
            query_split[q.query_id]
            for q in queries if q.query_class == cls
        )
        assert class_splits["dev"] + class_splits["val"] + class_splits["test"] > 0
        assert class_splits["val"] + class_splits["test"] > 0, \
            f"class {cls} has no val/test queries"


def test_per_class_split_distribution_is_reasonable():
    """Each large class (n>=10) should be distributed across all three
    splits with dev in [0.4, 0.75] and test >= 0.10. Small classes (n<10)
    only need at least one query in val or test."""
    queries = load_queries(QUERIES_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    query_split = {}
    for sname, ids in splits.items():
        for qid in ids:
            query_split[qid] = sname

    from collections import defaultdict
    class_split = defaultdict(Counter)
    for q in queries:
        class_split[q.query_class][query_split[q.query_id]] += 1

    for cls, counts in class_split.items():
        n = counts["dev"] + counts["val"] + counts["test"]
        if n < 10:
            assert counts["val"] + counts["test"] > 0, \
                f"small class {cls} (n={n}) has no val/test queries"
            continue
        dev_frac = counts["dev"] / n
        test_frac = counts["test"] / n
        assert 0.4 <= dev_frac <= 0.75, \
            f"class {cls}: dev fraction {dev_frac:.2f} outside [0.4, 0.75] (n={n})"
        assert test_frac >= 0.1, \
            f"class {cls}: test fraction {test_frac:.2f} < 0.10 (n={n})"


def test_cross_server_has_test_example():
    """Every class with n >= 3 should have at least one test-split query,
    so per-class results can be reported on the held-out test set."""
    queries = load_queries(QUERIES_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    query_split = {}
    for sname, ids in splits.items():
        for qid in ids:
            query_split[qid] = sname

    from collections import defaultdict
    class_split = defaultdict(Counter)
    for q in queries:
        class_split[q.query_class][query_split[q.query_id]] += 1

    for cls, counts in class_split.items():
        n = counts["dev"] + counts["val"] + counts["test"]
        if n >= 3:
            assert counts["test"] >= 1, \
                f"class {cls} (n={n}) has no test queries; per-class test results not possible"