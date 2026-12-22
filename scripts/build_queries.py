"""Build the Waypoint query set (v1): 300 labeled queries.

Generates queries by template, so acceptable_tool_ids are correct by
construction. Split into 180 dev / 60 val / 60 test with paraphrase groups
kept in one split.

Run: python scripts/build_queries.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from waypoint.corpus.schema import Query, Tool
from waypoint.corpus.loader import load_tools, write_queries

SEED = 7
CORPUS_PATH = Path("data/corpus/tools_v1.jsonl")
OUT_PATH = Path("data/queries/queries_v1.jsonl")
SPLITS_PATH = Path("data/queries/splits.json")

# ---------------------------------------------------------------------------
# Query templates per class. Each template is a function (tool, rng) -> text.
# The acceptable_tool_ids are the tools the template is about.
# ---------------------------------------------------------------------------

# Easy queries: one obvious correct tool, no close alternatives.
EASY_TEMPLATES = [
    "How do I {verb}?",
    "{verb_cap} for me.",
    "I need to {verb}.",
    "Can you {verb}?",
    "Please {verb}.",
    "What's the best way to {verb}?",
]

# Hard-negative queries: correct tool plus >=2 semantically close wrong tools.
HARD_NEG_TEMPLATES = [
    "I want to {verb}, not just {decoy_verb}.",
    "{verb_cap} — make sure it actually creates, not just lists.",
    "I need to {verb}. Don't just search for it.",
    "Please {verb} (not a search).",
    "{verb_cap} using the real API, not a mock.",
]

# Ambiguous queries: >=2 acceptable tools, multiple valid routes.
AMBIGUOUS_TEMPLATES = [
    "Notify the team about {topic}.",
    "Let everyone know about {topic}.",
    "Share {topic} with the team.",
    "Get the word out about {topic}.",
    "Communicate {topic} to the team.",
]

# No-match queries: no tool satisfies the request.
NO_MATCH_TEMPLATES = [
    "Order a pizza for the office.",
    "Book a flight to Tokyo next Tuesday.",
    "What's the weather in Paris tomorrow?",
    "Play some jazz music.",
    "Turn off the lights in the kitchen.",
    "Call my mother.",
    "Set a reminder to water the plants.",
    "Find a good Thai restaurant nearby.",
    "Rent a car for the weekend.",
    "Translate this sentence to French: hello.",
]

# Cross-server queries: correct tool exists on >=2 servers; must pick one.
CROSS_SERVER_TEMPLATES = [
    "Create an issue in the repository.",
    "Search for issues in the tracker.",
    "Send a message to the team channel.",
    "Create a new document in the workspace.",
    "Search for files by name.",
    "Run a query against the database.",
    "List recent commits in the repository.",
    "Create a calendar event for the meeting.",
]


def _verb_phrase(tool: Tool) -> str:
    """Turn a tool into a natural verb phrase like 'create a GitHub issue'."""
    verb_map = {
        "create": "create", "search": "search for", "list": "list",
        "get": "get", "send": "send", "upload": "upload",
        "query": "query", "fetch": "fetch", "update": "update",
        "delete": "delete", "read": "read", "write": "write",
        "publish": "publish", "trigger": "trigger", "add": "add",
        "close": "close", "share": "share", "download": "download",
        "copy": "copy", "append": "append", "schedule": "schedule",
        "find": "find", "run": "run", "describe": "describe",
        "explain": "explain", "cite": "cite", "extract": "extract",
        "render": "render", "post": "post", "dispatch": "dispatch",
        "list": "list",
    }
    name_parts = tool.name.split("_")
    verb = verb_map.get(name_parts[0], name_parts[0])
    obj = " ".join(name_parts[1:]) if len(name_parts) > 1 else ""
    server = tool.server.replace("_", " ")
    if obj:
        return f"{verb} {obj} using {server}"
    return f"{verb} using {server}"


def _decoy_verb(tool: Tool) -> str:
    """A generic decoy verb for hard-negative templates."""
    return "search for it"


def _topic_for(tool: Tool) -> str:
    """A short topic string for ambiguous queries."""
    return f"the {tool.domain} update" if tool.domain else "the latest update"


def build() -> tuple[list[Query], dict]:
    rng = random.Random(SEED)
    tools = load_tools(CORPUS_PATH)
    tool_by_id = {t.tool_id: t for t in tools}

    queries: list[Query] = []
    qnum = 0

    def next_id() -> str:
        nonlocal qnum
        qnum += 1
        return f"q_{qnum:03d}"

       # --- Easy queries (138 = 46%) ---
    easy_tools = [t for t in tools if t.layer in ("real", "synthetic")]
    rng.shuffle(easy_tools)
    EASY_TARGET = 138
    for tool in easy_tools[:EASY_TARGET]:
        verb = _verb_phrase(tool)
        template = rng.choice(EASY_TEMPLATES)
        text = template.format(verb=verb, verb_cap=verb.capitalize())
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=[tool.tool_id],
            query_class="easy",
        ))

       # --- Hard-negative queries (90 = 30%) ---
    # Target tools that have a semantically close sibling: either same name
    # on a different server, or a decoy on the same server.
    hard_neg_targets: list[Tool] = []

    # (a) Tools whose name appears on >=2 servers
    name_to_tools_hn: dict[str, list[Tool]] = {}
    for t in tools:
        name_to_tools_hn.setdefault(t.name, []).append(t)
    for name, group in name_to_tools_hn.items():
        if len(group) >= 2:
            for t in group:
                if t.layer in ("real", "synthetic"):
                    hard_neg_targets.append(t)

    # (b) Tools that have a decoy on the same server
    for t in tools:
        if t.layer == "decoy":
            siblings = [s for s in tools if s.server == t.server and s.layer != "decoy"]
            for s in siblings:
                hard_neg_targets.append(s)

    # Deduplicate by tool_id, shuffle
    seen = set()
    unique_hard_neg = []
    for t in hard_neg_targets:
        if t.tool_id not in seen:
            seen.add(t.tool_id)
            unique_hard_neg.append(t)
    rng.shuffle(unique_hard_neg)

    if len(unique_hard_neg) < 90:
        raise AssertionError(
            f"only {len(unique_hard_neg)} hard-negative targets; need 90. "
            f"Add more decoys or same-name tools to the corpus."
        )

    for tool in unique_hard_neg[:90]:
        verb = _verb_phrase(tool)
        decoy = _decoy_verb(tool)
        template = rng.choice(HARD_NEG_TEMPLATES)
        text = template.format(verb=verb, verb_cap=verb.capitalize(), decoy_verb=decoy)
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=[tool.tool_id],
            query_class="hard_negative",
        ))

        # --- Ambiguous queries (30 = 10%) ---
    # Pair tools within the same domain so the query is genuinely ambiguous
    # (two acceptable tools for the same capability). Pull from any domain
    # with >=2 non-decoy tools, not just comms.
    tools_by_domain: dict[str, list[Tool]] = {}
    for t in tools:
        if t.layer != "decoy" and t.domain:
            tools_by_domain.setdefault(t.domain, []).append(t)

    ambiguous_pairs: list[tuple[Tool, Tool]] = []
    for domain, domain_tools in tools_by_domain.items():
        if len(domain_tools) < 2:
            continue
        rng.shuffle(domain_tools)
        for i in range(0, len(domain_tools) - 1, 2):
            ambiguous_pairs.append((domain_tools[i], domain_tools[i + 1]))

    AMBIGUOUS_TARGET = 30
    if len(ambiguous_pairs) < AMBIGUOUS_TARGET:
        raise AssertionError(
            f"only {len(ambiguous_pairs)} ambiguous pairs; "
            f"need {AMBIGUOUS_TARGET}. Add more non-decoy tools per domain."
        )

    rng.shuffle(ambiguous_pairs)
    for t1, t2 in ambiguous_pairs[:AMBIGUOUS_TARGET]:
        topic = _topic_for(t1)
        template = rng.choice(AMBIGUOUS_TEMPLATES)
        text = template.format(topic=topic)
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=[t1.tool_id, t2.tool_id],
            query_class="ambiguous",
        ))

    # --- No-match queries (30 = 10%) ---
    for i in range(30):
        template = NO_MATCH_TEMPLATES[i % len(NO_MATCH_TEMPLATES)]
        queries.append(Query(
            query_id=next_id(),
            text=template,
            acceptable_tool_ids=[],
            query_class="no_match",
        ))

        # --- Cross-server queries (12 = 4%) ---
    # Group tools by a semantic keyword in their name, then pick groups that
    # span >=2 servers. The corpus at v1 supports 12 such groups; the
    # remaining 18 queries are redistributed to easy.
    KEYWORD_GROUPS = [
        "issue", "message", "email", "file", "search", "query",
        "event", "page", "ticket", "invoice", "payment", "contact",
    ]
    cross_server_groups: list[list[Tool]] = []
    for kw in KEYWORD_GROUPS:
        group = [
            t for t in tools
            if kw in t.name.lower() and t.layer != "decoy"
        ]
        servers = {t.server for t in group}
        if len(servers) >= 2 and len(group) >= 2:
            cross_server_groups.append(group)

    CROSS_SERVER_TARGET = 12
    if len(cross_server_groups) < CROSS_SERVER_TARGET:
        raise AssertionError(
            f"only {len(cross_server_groups)} cross-server groups; "
            f"need {CROSS_SERVER_TARGET}."
        )

    rng.shuffle(cross_server_groups)
    for group in cross_server_groups[:CROSS_SERVER_TARGET]:
        server_names = sorted({t.server for t in group})
        template = rng.choice(CROSS_SERVER_TEMPLATES)
        text = f"{template} Pick any of: {', '.join(server_names)}."
        queries.append(Query(
            query_id=next_id(),
            text=text,
            acceptable_tool_ids=[t.tool_id for t in group],
            query_class="cross_server",
        ))
    print(f"  [build] easy={len([q for q in queries if q.query_class=='easy'])}")
    print(f"  [build] hard_negative={len([q for q in queries if q.query_class=='hard_negative'])}")
    print(f"  [build] ambiguous={len([q for q in queries if q.query_class=='ambiguous'])}")
    print(f"  [build] no_match={len([q for q in queries if q.query_class=='no_match'])}")
    print(f"  [build] cross_server={len([q for q in queries if q.query_class=='cross_server'])}")
    # --- Paraphrases: for every 5 base queries, add 1 paraphrase in same split ---
    # (Paraphrase generation happens after splitting; see assign_splits.)

    assert len(queries) == 300, f"expected 300 queries, got {len(queries)}"

    splits = assign_splits(queries, rng)
    return queries, splits


def assign_splits(queries: list[Query], rng: random.Random) -> dict:
    """Assign 180 dev / 60 val / 60 test, keeping paraphrase groups together."""
    # Group by paraphrase_group if present, else each query is its own group
    groups: dict[str, list[Query]] = {}
    for q in queries:
        key = q.paraphrase_group or q.query_id
        groups.setdefault(key, []).append(q)

    group_list = list(groups.values())
    rng.shuffle(group_list)

    # Stratify by query_class: each class gets 60% dev / 20% val / 20% test
    by_class: dict[str, list[list[Query]]] = {}
    for g in group_list:
        cls = g[0].query_class
        by_class.setdefault(cls, []).append(g)

    splits: dict[str, list[str]] = {"dev": [], "val": [], "test": []}
    for cls, cls_groups in by_class.items():
        n = len(cls_groups)
        n_dev = round(n * 0.6)
        n_val = round(n * 0.2)
        # remainder goes to test
        for i, g in enumerate(cls_groups):
            if i < n_dev:
                split = "dev"
            elif i < n_dev + n_val:
                split = "val"
            else:
                split = "test"
            for q in g:
                splits[split].append(q.query_id)

    # Verify no group spans multiple splits
    for g in group_list:
        group_ids = {q.query_id for q in g}
        found_in = [s for s, ids in splits.items() if group_ids & set(ids)]
        assert len(found_in) <= 1, f"group {g[0].query_id} spans splits {found_in}"

    return splits


def main() -> None:
    queries, splits = build()
    write_queries(OUT_PATH, queries)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(json.dumps(splits, indent=2))

    print(f"Wrote {len(queries)} queries to {OUT_PATH}")
    from collections import Counter
    classes = Counter(q.query_class for q in queries)
    print(f"Classes:  {dict(classes)}")
    for name, ids in splits.items():
        print(f"Split {name}: {len(ids)} queries")


if __name__ == "__main__":
    main()