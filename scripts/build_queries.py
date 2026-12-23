"""Build the Waypoint query set (v1): 300 labeled queries.

Generates queries by template. Labels are correct by construction for the
easy, hard-negative, ambiguous, and cross-server classes. No-match queries
are screened lexically against the corpus: a query is rejected if any
tool's name+description contains all of its significant words. This is a
fast filter, not semantic proof — the remaining no-match queries should be
manually reviewed (see docs/BENCHMARK.md §3).

Split into 180 dev / 60 val / 60 test with paraphrase groups kept in one
split.

Run: python scripts/build_queries.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from waypoint.corpus.loader import load_tools, write_queries
from waypoint.corpus.schema import Query, Tool

SEED = 7
CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")
OUT_PATH = Path("data/queries/queries_v1.jsonl")
SPLITS_PATH = Path("data/queries/splits.json")

# ---------------------------------------------------------------------------
# Target counts (frozen in docs/BENCHMARK.md §2, v1.4)
# ---------------------------------------------------------------------------

EASY_TARGET = 241
HARD_NEG_TARGET = 16
AMBIGUOUS_TARGET = 10
NO_MATCH_TARGET = 30
CROSS_SERVER_TARGET = 3
TOTAL_TARGET = 300

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

EASY_TEMPLATES = [
    "How do I {verb}?",
    "{verb_cap} for me.",
    "I need to {verb}.",
    "Can you {verb}?",
    "Please {verb}.",
    "What's the best way to {verb}?",
]

NO_MATCH_TEMPLATES = [
    "Order a pepperoni pizza for the office.",
    "Book a flight to Tokyo next Tuesday.",
    "What's the weather in Paris tomorrow?",
    "Play some jazz music in the lobby.",
    "Turn off the lights in the kitchen.",
    "Call my mother and tell her I'll be late.",
    "Find a good Thai restaurant within walking distance.",
    "Rent a car for the weekend.",
    "Translate 'hello' into French.",
    "Buy a lottery ticket for tonight's draw.",
    "Measure the temperature of the server room.",
    "Unlock the front door of the office.",
    "Water the plants in the lobby.",
    "Make a cup of coffee.",
    "Walk the dog at 5pm.",
    "Reserve a table for four at an Italian restaurant.",
    "Fill the car's gas tank at the nearest station.",
    "Book a hotel room in Berlin for three nights.",
    "Check the tire pressure on my bicycle.",
    "Feed the cat at 7pm.",
    "Take out the trash before midnight.",
    "Buy groceries for the week.",
    "Sweep the garage floor.",
    "Fix the leaky faucet in the bathroom.",
    "Mow the lawn on Saturday morning.",
    "Charge my electric car overnight.",
    "Pick up the dry cleaning on the way home.",
    "Register for the marathon next month.",
    "Renew my passport before the trip.",
    "Book a dentist appointment for next week.",
]

# ---------------------------------------------------------------------------
# Action/object parsing for ambiguous and cross-server grouping
# ---------------------------------------------------------------------------

ACTION_VERBS = {
    "create", "send", "search", "list", "get", "upload", "query",
    "fetch", "update", "delete", "read", "write", "publish", "trigger",
    "add", "close", "share", "download", "copy", "append", "schedule",
    "find", "run", "describe", "explain", "cite", "extract", "render",
    "post", "dispatch", "forward", "reply", "move", "rename",
    "assign", "label", "comment", "reopen", "merge", "lock",
    "unlock", "pin", "unpin", "star", "unstar", "watch", "unwatch",
    "fork", "clone", "push", "pull", "commit", "revert", "diff",
}

OBJECT_NOUNS = {
    "issue", "issues", "message", "messages", "email", "emails",
    "file", "files", "folder", "folders", "page", "pages",
    "record", "records", "task", "tasks", "ticket", "tickets",
    "paper", "papers", "query", "queries", "report", "reports",
    "event", "events", "meeting", "meetings", "invoice", "invoices",
    "contact", "contacts", "deal", "deals", "payment", "payments",
    "transfer", "transfers", "channel", "channels", "user", "users",
    "member", "members", "comment", "comments", "label", "labels",
    "branch", "branches", "commit", "commits", "pull_request",
    "pull_requests", "merge_request", "merge_requests",
    "document", "documents", "spreadsheet", "spreadsheets",
    "presentation", "presentations", "database", "databases",
    "table", "tables", "bucket", "buckets", "blob", "blobs",
    "object", "objects", "image", "images", "video", "videos",
    "audio", "audios", "note", "notes", "card", "cards",
    "board", "boards", "list", "lists", "calendar", "calendars",
    "invite", "invites", "reminder", "reminders", "alert", "alerts",
}


def _parse_tool_name(name: str) -> tuple[str, str]:
    """Split a tool name into (action_verb, object_noun)."""
    parts = name.lower().split("_")
    if len(parts) < 2:
        return "", ""

    action = parts[0]
    if action not in ACTION_VERBS:
        return "", ""

    rest = "_".join(parts[1:])
    if rest in OBJECT_NOUNS:
        return action, rest

    for i in range(1, len(parts)):
        candidate = parts[i]
        if candidate in OBJECT_NOUNS:
            return action, candidate
    return "", ""

GROUP_EXCLUSIONS = {
    "datadog.create_event",  # posts monitoring events, not calendar/social events
}

def group_by_action_object(tools: list[Tool]) -> dict[tuple[str, str], list[Tool]]:
    """Group non-decoy tools by (action_verb, object_noun), then filter to
    groups whose descriptions have meaningful overlap.

    Uses a SOFT filter: average pairwise Jaccard similarity of content-word
    sets >= 0.10. This keeps genuine interchangeable groups (e.g.
    github/gitlab/bitbucket create_issue, whose descriptions all mention
    "issue" and "repository"/"project") while dropping false positives
    like (get, file) where github.get_file_contents and
    drive.get_file_metadata describe different operations.
    """
    raw: dict[tuple[str, str], list[Tool]] = {}
    for t in tools:
        if t.layer == "decoy":
            continue
        if t.tool_id in GROUP_EXCLUSIONS:
            continue
        action, obj = _parse_tool_name(t.name)
        if not action or not obj:
            continue
        raw.setdefault((action, obj), []).append(t)

    stop = {
        "the", "a", "an", "and", "or", "for", "with", "from", "to", "in",
        "on", "of", "by", "at", "is", "are", "be", "can", "will", "that",
        "this", "it", "as", "not", "but", "if", "then", "when", "which",
        "create", "send", "search", "list", "get", "upload", "post",
        "using", "into", "via", "new", "one", "all",
    }

    def content_words(t: Tool) -> set[str]:
        text = f"{t.name} {t.description}".lower()
        return set(re.findall(r"[a-z]{3,}", text)) - stop

    filtered: dict[tuple[str, str], list[Tool]] = {}
    for key, group in raw.items():
        if len(group) < 2:
            continue
        word_sets = [content_words(t) for t in group]
        pair_scores = []
        for i in range(len(word_sets)):
            for j in range(i + 1, len(word_sets)):
                if not word_sets[i] or not word_sets[j]:
                    pair_scores.append(0.0)
                    continue
                pair_scores.append(
                    len(word_sets[i] & word_sets[j]) / len(word_sets[i] | word_sets[j])
                )
        avg_jaccard = sum(pair_scores) / len(pair_scores)
        if avg_jaccard >= 0.10:
            filtered[key] = group
    return filtered


def find_hard_negative_distractors(
    tool: Tool, all_tools: list[Tool], min_distractors: int = 2
) -> list[Tool]:
    """Find same-server tools that are close in name but functionally different.

    A distractor MUST be on the same server as `tool` and differ in exactly
    one of (action, object). Cross-server siblings are NOT distractors —
    they are interchangeable alternatives.
    """
    action, obj = _parse_tool_name(tool.name)
    distractors: list[Tool] = []
    for other in all_tools:
        if other.tool_id == tool.tool_id:
            continue
        if other.server != tool.server:
            continue
        o_action, o_obj = _parse_tool_name(other.name)
        same_action = (action and o_action and action == o_action)
        same_obj = (obj and o_obj and obj == o_obj)

        if same_action and not same_obj:
            distractors.append(other)
            continue
        if not same_action and same_obj:
            distractors.append(other)
            continue

    return distractors[:min_distractors] if len(distractors) >= min_distractors else []


def _ambiguous_query_text(action: str, obj: str, rng: random.Random) -> str:
    """Build a natural-language ambiguous query from action + object."""
    obj_readable = obj.replace("_", " ")

    templates_by_action = {
        "create": [
            f"Create a new {obj_readable}.",
            f"I need to create a {obj_readable}.",
            f"Can you make a new {obj_readable}?",
        ],
        "send": [
            f"Send a {obj_readable}.",
            f"Send out a {obj_readable}.",
            f"I need to send a {obj_readable}.",
        ],
        "search": [
            f"Search for {obj_readable}.",
            f"Find some {obj_readable}.",
            f"Look up {obj_readable}.",
        ],
        "list": [
            f"List the {obj_readable}.",
            f"Show me all {obj_readable}.",
            f"What {obj_readable} do I have?",
        ],
        "get": [
            f"Get the {obj_readable}.",
            f"Fetch the {obj_readable}.",
            f"Retrieve the {obj_readable}.",
        ],
        "upload": [
            f"Upload a {obj_readable}.",
            f"Upload this {obj_readable}.",
        ],
        "query": [
            f"Run a {obj_readable}.",
            f"Execute a {obj_readable}.",
        ],
        "update": [
            f"Update the {obj_readable}.",
            f"Change the {obj_readable}.",
        ],
        "delete": [
            f"Delete the {obj_readable}.",
            f"Remove the {obj_readable}.",
        ],
        "post": [
            f"Post a {obj_readable}.",
            f"Post this {obj_readable}.",
        ],
    }

    templates = templates_by_action.get(
        action, [f"{action.capitalize()} the {obj_readable}."]
    )
    return rng.choice(templates)


def verify_no_match_queries(
    tools: list[Tool], no_match_texts: list[str]
) -> tuple[list[str], list[str]]:
    """LEXICAL SCREENING CHECK (not semantic proof of unanswerability)."""
    stop = {
        "the", "for", "and", "with", "from", "that", "this", "have",
        "will", "can", "you", "please", "need", "want", "some", "any",
        "about", "into", "out", "off", "not", "are", "was", "were",
        "its", "our", "your", "their", "his", "her",
    }

    tool_words: list[set[str]] = []
    for t in tools:
        text = f"{t.name} {t.description}".lower()
        tool_words.append(set(re.findall(r"[a-z]{3,}", text)))

    genuine: list[str] = []
    rejected: list[str] = []

    for query in no_match_texts:
        q_words = set(re.findall(r"[a-z]{3,}", query.lower())) - stop
        if not q_words:
            genuine.append(query)
            continue
        plausible = any(q_words.issubset(tw) for tw in tool_words)
        if plausible:
            rejected.append(query)
        else:
            genuine.append(query)

    return genuine, rejected


# ---------------------------------------------------------------------------
# Verb phrase helpers for easy and hard-negative queries
# ---------------------------------------------------------------------------

def _verb_phrase(tool: Tool) -> str:
    """Turn a tool into a natural verb phrase like 'create issue using github'."""
    name_parts = tool.name.split("_")
    verb = name_parts[0]
    obj = " ".join(name_parts[1:]) if len(name_parts) > 1 else ""
    server = tool.server.replace("_", " ")
    if obj:
        return f"{verb} {obj} using {server}"
    return f"{verb} using {server}"


def _hard_neg_contradiction(tool: Tool, distractors: list[Tool]) -> str:
    """Build a natural 'not just X' phrase from the distractors.

    When a distractor has a different action verb from the correct tool,
    use the action verb: "not just search for it" (search != create).
    When a distractor has the same action verb but a different object,
    use the object: "not a pull request" (pull_request != issue).
    """
    correct_action, correct_obj = _parse_tool_name(tool.name)

    phrases: list[str] = []
    for d in distractors:
        d_action, d_obj = _parse_tool_name(d.name)
        if d_action and d_action != correct_action:
            # Different action — use the action verb
            if d_action in {"search", "look up"}:
                phrases.append(f"{d_action} for it")
            else:
                phrases.append(f"{d_action} it")
        elif d_obj and d_obj != correct_obj:
            obj_readable = d_obj.replace("_", " ")
            # If the object looks plural, don't use an article
            if obj_readable.endswith("s") and not obj_readable.endswith("ss"):
                phrases.append(obj_readable)
            else:
                phrases.append(f"{_article(obj_readable)} {obj_readable}")
def _article(word: str) -> str:
    """Return 'an' if word starts with a vowel sound, else 'a'."""
    return "an" if word[0].lower() in "aeiou" else "a"
    # Dedupe, preserve order
    seen = set()
    unique = []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    if not unique:
        return "something else"
    if len(unique) == 1:
        return unique[0]
    if len(unique) == 2:
        return f"{unique[0]} or {unique[1]}"
    return f"{', '.join(unique[:-1])}, or {unique[-1]}"


def _hard_neg_query_text(tool: Tool, distractors: list[Tool], rng: random.Random) -> str:
    verb = _verb_phrase(tool)
    contradiction = _hard_neg_contradiction(tool, distractors)
    templates = [
        f"I want to {verb}, not just {contradiction}.",
        f"{verb.capitalize()} — make sure it actually does it, not just {contradiction}.",
        f"I need to {verb}. Don't just {contradiction}.",
        f"Please {verb} (not {contradiction}).",
        f"{verb.capitalize()} using the real API, not {contradiction}.",
    ]
    return rng.choice(templates)


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------

def assign_splits(queries: list[Query], rng: random.Random) -> dict:
    """Assign 180 dev / 60 val / 60 test, stratified by query_class.

    Paraphrase groups stay in one split. After per-class stratification,
    rebalance by moving whole paraphrase groups from over-full splits to
    under-full splits until all splits hit their exact targets.
    """
    TARGETS = {"dev": 180, "val": 60, "test": 60}

    groups: dict[str, list[Query]] = {}
    for q in queries:
        key = q.paraphrase_group or q.query_id
        groups.setdefault(key, []).append(q)

    group_list = list(groups.values())
    rng.shuffle(group_list)

    by_class: dict[str, list[list[Query]]] = {}
    for g in group_list:
        by_class.setdefault(g[0].query_class, []).append(g)

    splits: dict[str, list[str]] = {"dev": [], "val": [], "test": []}
    split_of_group: dict[str, str] = {}

    for cls, cls_groups in by_class.values():
        n = len(cls_groups)
        # For small classes (n <= 4), spread across all splits when possible
        # so every class can be evaluated on val and test. Paraphrase-group
        # constraint still applies (a group's queries stay together).
        if n <= 4:
            if n == 1:
                n_dev, n_val = 1, 0
            elif n == 2 or n == 3:
                n_dev, n_val = 1, 1
            else:  # n == 4
                n_dev, n_val = 2, 1
        else:
            n_dev = round(n * 0.6)
            n_val = round(n * 0.2)
        for i, g in enumerate(cls_groups):
            if i < n_dev:
                split = "dev"
            elif i < n_dev + n_val:
                split = "val"
            else:
                split = "test"
            key = g[0].paraphrase_group or g[0].query_id
            split_of_group[key] = split
            for q in g:
                splits[split].append(q.query_id)

    for _ in range(1000):
        counts = {s: len(ids) for s, ids in splits.items()}
        over = [s for s in TARGETS if counts[s] > TARGETS[s]]
        under = [s for s in TARGETS if counts[s] < TARGETS[s]]
        if not over:
            break

        moved = False
        for s_over in over:
            candidates = []
            for key, s in split_of_group.items():
                if s != s_over:
                    continue
                group_size = len([
                    q for q in queries
                    if (q.paraphrase_group or q.query_id) == key
                ])
                candidates.append((group_size, key))
            candidates.sort()

            for group_size, key in candidates:
                for s_under in under:
                    shortfall = TARGETS[s_under] - counts[s_under]
                    if group_size <= shortfall:
                        group_qids = [
                            q.query_id for q in queries
                            if (q.paraphrase_group or q.query_id) == key
                        ]
                        for qid in group_qids:
                            splits[s_over].remove(qid)
                            splits[s_under].append(qid)
                        split_of_group[key] = s_under
                        counts[s_over] -= group_size
                        counts[s_under] += group_size
                        moved = True
                        break
                if moved:
                    break
            if moved:
                break
        if not moved:
            break

    for s, target in TARGETS.items():
        assert len(splits[s]) == target, (
            f"split {s} has {len(splits[s])} queries, expected {target}"
        )

    for g in group_list:
        gids = {q.query_id for q in g}
        found = [s for s, ids in splits.items() if gids & set(ids)]
        assert len(found) <= 1, f"group {g[0].query_id} spans splits {found}"

    return splits


# ---------------------------------------------------------------------------
# build() — the main generator
# ---------------------------------------------------------------------------

def build() -> tuple[list[Query], dict]:
    rng = random.Random(SEED)
    tools = load_tools(CORPUS_PATH)

    queries: list[Query] = []
    qnum = 0

    def next_id() -> str:
        nonlocal qnum
        qnum += 1
        return f"q_{qnum:03d}"

    # --- Easy ---
    easy_tools = [t for t in tools if t.layer in ("real", "synthetic")]
    rng.shuffle(easy_tools)
    used_templates: dict[str, set[int]] = {}
    for i in range(EASY_TARGET):
        tool = easy_tools[i % len(easy_tools)]
        verb = _verb_phrase(tool)
        used = used_templates.setdefault(tool.tool_id, set())
        available = [idx for idx in range(len(EASY_TEMPLATES)) if idx not in used]
        if not available:
            available = list(range(len(EASY_TEMPLATES)))
        tpl_idx = rng.choice(available)
        used.add(tpl_idx)
        template = EASY_TEMPLATES[tpl_idx]
        text = template.format(verb=verb, verb_cap=verb.capitalize())
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=[tool.tool_id],
            query_class="easy",
            paraphrase_group=f"easy_{tool.tool_id}",
        ))

    # --- Hard-negative ---
    hard_neg_candidates: list[Tool] = []
    name_to_tools_hn: dict[str, list[Tool]] = {}
    for t in tools:
        name_to_tools_hn.setdefault(t.name, []).append(t)
    for name, group in name_to_tools_hn.values():
        if len(group) >= 2:
            for t in group:
                if t.layer in ("real", "synthetic"):
                    hard_neg_candidates.append(t)
    for t in tools:
        if t.layer == "decoy":
            siblings = [
                s for s in tools if s.server == t.server and s.layer != "decoy"
            ]
            hard_neg_candidates.extend(siblings)

    seen_hn: set[str] = set()
    unique_candidates: list[Tool] = []
    for t in hard_neg_candidates:
        if t.tool_id not in seen_hn:
            seen_hn.add(t.tool_id)
            unique_candidates.append(t)

    hard_neg_targets: list[Tool] = []
    for t in unique_candidates:
        distractors = find_hard_negative_distractors(t, tools, min_distractors=2)
        if distractors:
            hard_neg_targets.append(t)

    rng.shuffle(hard_neg_targets)

    if len(hard_neg_targets) < HARD_NEG_TARGET:
        raise AssertionError(
            f"only {len(hard_neg_targets)} hard-negative targets with >=2 "
            f"same-server distractors; need {HARD_NEG_TARGET}."
        )

    for tool in hard_neg_targets[:HARD_NEG_TARGET]:
        distractors = find_hard_negative_distractors(tool, tools, min_distractors=2)
        text = _hard_neg_query_text(tool, distractors, rng)
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=[tool.tool_id],
            query_class="hard_negative",
        ))

    # --- Ambiguous and cross-server ---
    groups = group_by_action_object(tools)
    ambiguous_groups = [
        g for g in groups.values()
        if len({t.server for t in g}) >= 2 and len(g) >= 2
    ]

    total_needed = AMBIGUOUS_TARGET + CROSS_SERVER_TARGET
    if len(ambiguous_groups) < total_needed:
        raise AssertionError(
            f"only {len(ambiguous_groups)} action/object groups spanning >=2 "
            f"servers; need {total_needed} "
            f"({AMBIGUOUS_TARGET} ambiguous + {CROSS_SERVER_TARGET} cross-server)."
        )

    rng.shuffle(ambiguous_groups)

    for group in ambiguous_groups[:AMBIGUOUS_TARGET]:
        acceptable = [t.tool_id for t in group]
        action, obj = _parse_tool_name(group[0].name)
        text = _ambiguous_query_text(action, obj, rng)
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=acceptable,
            query_class="ambiguous",
        ))

    for group in ambiguous_groups[AMBIGUOUS_TARGET:total_needed]:
        acceptable = [t.tool_id for t in group]
        action, obj = _parse_tool_name(group[0].name)
        servers = sorted({t.server for t in group})
        obj_readable = obj.replace("_", " ")
        text = (
            f"{action.capitalize()} a {obj_readable}. "
            f"Pick any of: {', '.join(servers)}."
        )
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=acceptable,
            query_class="cross_server",
        ))

    # --- No-match (30 distinct, lexically screened) ---
    genuine_no_match, rejected_no_match = verify_no_match_queries(
        tools, NO_MATCH_TEMPLATES
    )
    if rejected_no_match:
        print(
            f"  [build] rejected no-match templates "
            f"(a tool could plausibly serve them): {rejected_no_match}"
        )

    if len(genuine_no_match) < NO_MATCH_TARGET:
        raise AssertionError(
            f"only {len(genuine_no_match)} genuine no-match templates; "
            f"need {NO_MATCH_TARGET} distinct templates (no cycling)."
        )

    for template in genuine_no_match[:NO_MATCH_TARGET]:
        queries.append(Query(
            query_id=next_id(),
            text=template,
            acceptable_tool_ids=[],
            query_class="no_match",
        ))

    # --- Diagnostics and final assertion ---
    print(f"  [build] easy={sum(1 for q in queries if q.query_class == 'easy')}")
    print(f"  [build] hard_negative={sum(1 for q in queries if q.query_class == 'hard_negative')}")
    print(f"  [build] ambiguous={sum(1 for q in queries if q.query_class == 'ambiguous')}")
    print(f"  [build] no_match={sum(1 for q in queries if q.query_class == 'no_match')}")
    print(f"  [build] cross_server={sum(1 for q in queries if q.query_class == 'cross_server')}")

    assert len(queries) == TOTAL_TARGET, (
        f"expected {TOTAL_TARGET} queries, got {len(queries)}"
    )

    splits = assign_splits(queries, rng)
    return queries, splits


def main() -> None:
    queries, splits = build()
    write_queries(OUT_PATH, queries)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(json.dumps(splits, indent=2))

    print(f"Wrote {len(queries)} queries to {OUT_PATH}")
    from collections import Counter, defaultdict
    classes = Counter(q.query_class for q in queries)
    print(f"Classes:  {dict(classes)}")
    for name, ids in splits.items():
        print(f"Split {name}: {len(ids)} queries")

    # Per-class split distribution report
    split_of = {}
    for sname, ids in splits.items():
        for qid in ids:
            split_of[qid] = sname
    class_split = defaultdict(Counter)
    for q in queries:
        class_split[q.query_class][split_of[q.query_id]] += 1
    print("Per-class split distribution:")
    for cls in sorted(class_split):
        d = class_split[cls]
        total = d["dev"] + d["val"] + d["test"]
        print(f"  {cls:14s}: dev={d['dev']:3d} val={d['val']:3d} test={d['test']:3d} (n={total})")


if __name__ == "__main__":
    main()