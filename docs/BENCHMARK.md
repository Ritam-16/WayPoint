# Waypoint Benchmark — Frozen Specification

**Version:** 1.0
**Status:** Frozen on 20/12/2026
**Freeze owner:** Ritam Raha

This document freezes all methodological decisions for the Waypoint benchmark.
Any change to this document after freezing requires a new version (v1.1) and a
note explaining what changed and why.

No retrieval method may be tuned against the test split. All tuning happens
on the validation split. The test split is evaluated exactly once, after all
configurations are frozen.

---

## 1. Corpus Composition

**Total tools:** 200

| Layer | Count | Purpose |
|---|---|---|
| Real | 50 | Tools wrapped from real MCP servers (or faithful reproductions) |
| Synthetic | 100 | Tools generated to cover domains and hard-negative pairs |
| Decoy | 50 | Tools semantically close to real tools but functionally wrong |

**Fields per tool** (matches `waypoint.corpus.schema.Tool`):
- `tool_id` — canonical `server.tool_name`
- `server` — backend server name
- `name` — original tool name
- `description` — 1–2 sentences
- `input_schema` — JSON Schema for arguments
- `layer` — `real` | `synthetic` | `decoy`
- `domain` — e.g. `search`, `comms`, `code`, `files`, `data`

**Domain coverage target** (approximate, per layer):
- search/web: 15%
- comms (email, slack, chat): 15%
- code (github, gitlab, issues, PRs): 20%
- files (drive, storage): 15%
- data (databases, analytics): 15%
- research (papers, scholar): 10%
- other (calendar, tasks, etc.): 10%

**Hard-negative pairs:** At least 20 pairs of tools that are semantically
similar but functionally different. Examples:
- `github.create_issue` vs `gitlab.create_issue`
- `search_papers` vs `search_web` vs `search_news`
- `send_email` vs `send_slack_message`

Hard-negative tools are distributed across real/synthetic/decoy layers.

---

## 2. Query Composition

**Total queries:** 300

**Splits:**

| Split | Count | Use |
|---|---|---|
| Development | 180 (60%) | Build and debug the retrieval pipeline |
| Validation | 60 (20%) | Tune retrieval parameters, fusion weights, no-match threshold |
| Test | 60 (20%) | Evaluate frozen configurations once |

**Paraphrase groups:** Queries that are paraphrases of the same underlying
request belong to the same group and the same split. Grouping is done
manually before splitting. No group is split across dev/val/test.

**Query classes** (each query has exactly one class):

| Class | Definition | Target % | Actual |
|---|---|---|---|
| `easy` | One obvious correct tool; no close alternatives | 46% | 138 |
| `hard_negative` | Correct tool plus ≥2 semantically close wrong tools | 30% | 90 |
| `ambiguous` | ≥2 acceptable tools; multiple valid routes | 10% | 30 |
| `no_match` | No registered tool satisfies the request | 10% | 30 |
| `cross_server` | Correct tool exists on ≥2 servers; must pick one | 4% | 12 |

**Deviation Note:**
The corpus at v1 supports 12 cross-server groups (tools sharing a semantic keyword across ≥2 servers), not the originally targeted 30. The 18 queries originally allocated to cross_server were redistributed to easy, giving 138 easy and 12 cross-server. This deviation is documented here and does not affect the benchmark's validity — the cross-server class is still represented at sufficient scale for signal

**No-match queries:** acceptable_tool_ids is the empty list. The system
"hits" if it abstains (returns no tool above the no-match threshold).

**Paraphrase generation rule:** For every 5 base queries, generate 1
paraphrase in the same split. Total ~300 = ~250 base + ~50 paraphrases.

---

## 3. Acceptable-Tool Rules

Each query has a set of **acceptable tool IDs**. A tool is acceptable if it
**satisfies the user's stated requirements and the available context**.

**Four-way classification** (used for labeling and error analysis):

| Label | Definition |
|---|---|
| Correct | Fully satisfies the request |
| Acceptable alternative | Satisfies the request through another valid route |
| Incorrect | Cannot satisfy the request or violates an explicit constraint |
| No match | No registered tool can satisfy the request |

**Primary metric uses the acceptable set** = {Correct} ∪ {Acceptable alternative}.
The Correct vs. Acceptable distinction is retained for qualitative error analysis
only.

**Constraint rule:** A generic tool does not count as correct when the user
explicitly requests a specific type. Example: "find research papers" —
`search_web` is **not** acceptable even though it could theoretically find
papers. `search_papers` is correct; a second paper-search tool would be
acceptable.

**Labeler documentation:** Every query's acceptable set is stored in
`data/queries/queries_v1.jsonl` as `acceptable_tool_ids: [...]`.

---

## 4. Scoring Function

For a retriever configuration and a query with acceptable set A:

- **Hit@1** = 1 if the top-1 returned tool ∈ A, else 0.
- **Hit@5** = 1 if any of the top-5 returned tools ∈ A, else 0.
- **MRR** = 1 / rank of the first returned tool in A, or 0 if none in top-k.
  (k = retrieval_top_k = 50 for MRR; report MRR@50.)
- **No-match hit** = 1 if A is empty and the system abstains (no tool above
  `no_match_threshold`), else 0.
- **No-match precision** = TP / (TP + FP) over no-match queries, where a
  positive prediction is "system abstained."
- **No-match recall** = TP / (TP + FN) over no-match queries.

Aggregate metrics are the mean over all queries in the split, reported per
query class and overall.

**Ties:** If two tools have the same score, they are ranked by tool_id
lexicographically. No randomness.

**Latency:** Mean wall-clock time per `retrieve()` call, measured on the
validation split. Reported as mean and p95.

---

## 5. Annotation Protocol

**Pilot:** 50 queries, labeled independently by two annotators from the
same rubric.

**Agreement metrics** (computed on the pilot before freezing labels):

- **Exact set agreement:** fraction of queries where the two annotators'
  acceptable sets are identical.
- **Mean Jaccard similarity:** mean over queries of |A₁ ∩ A₂| / |A₁ ∪ A₂|.
- **Cohen's kappa** on the binary decision "does this query have at least
  one acceptable tool?" (yes/no).
- **Target:** kappa > 0.7. If below, tighten the rubric and re-pilot once.

**Adjudication:** All disagreements are resolved by discussion before
freezing labels. The adjudicated label is final.

**LLM as secondary annotator:** If a second human is unavailable, an LLM
may serve as the second annotator. In that case, report the agreement as
**human–LLM agreement**, not independent human agreement, and note the
limitation in the final writeup.

**Freeze rule:** Labels are frozen when all 300 queries are adjudicated and
kappa > 0.7 (or after one re-pilot if below).

---

## 6. Agent-Selection Configuration

**Agent sees top-5 retrieved tools.** For retrieval-based methods, the agent's
tool list is the top-5 returned by `find_tools`. For the expose-all baseline,
the agent sees all 200 tools.

**Agent model(s):** Two models for evaluation, e.g. GPT-4o and Claude Sonnet.
Exact models recorded in the results table. Both models run on the same
query set with the same prompt template.

**Prompt template:** Fixed, stored in `src/waypoint/eval/prompts.py`. The
prompt instructs the agent to select exactly one tool (or abstain if no
tool fits) and return its `tool_id`.

**Abstention:** The agent may return `NO_TOOL` if it believes no tool fits.
This is required for no-match queries to be scored.

**Top-1 ablation:** A separate ablation reports agent-selection accuracy
when the agent sees only top-1. This shows the cost of a tighter budget.

---

## 7. Baseline Definition

**Expose-all baseline:** All 200 tool schemas are included in the agent's
tool list. The agent selects one tool. Evaluated at the **agent-selection
level** (did the agent pick an acceptable tool?), not at the retrieval level.

**Why not Hit@5:** The baseline does not produce a ranked list, so Hit@5 is
undefined for it. In the results table, the baseline's Hit@1 and Hit@5 cells
are `N/A`, and its agent-selection accuracy is reported in the end-to-end table.

**Same model, same queries, same prompt:** The baseline uses the same agent
model(s), query set, and prompt template as the retrieval methods. The only
difference is the tool list the agent sees.

---

## 8. Ablation Configurations

Four retrieval methods, plus the baseline:

| Config | Description |
|---|---|
| `bm25` | BM25 only (k1=1.5, b=0.75 default; tuned on validation) |
| `dense` | Dense retrieval only (embedding model tuned on validation) |
| `hybrid` | BM25 + dense, fused with RRF (k=60 default; tuned on validation) |
| `hybrid_rerank` | Hybrid top-50 → cross-encoder rerank → top-5 |
| `expose_all` | Baseline: all 200 tools in agent context |

**Tuning rule:** All hyperparameters (k1, b, RRF k, embedding model, rerank
model, no-match threshold) are tuned on the **validation split only**. The
test split is evaluated once with the tuned configurations.

**Ablation table** (to be filled in Step 10):

| Method | Hit@1 | Hit@5 | MRR | Latency (ms) | Tokens |
|---|---|---|---|---|---|
| expose_all | N/A | N/A | N/A | — | — |
| bm25 | — | — | — | — | — |
| dense | — | — | — | — | — |
| hybrid | — | — | — | — | — |
| hybrid_rerank | — | — | — | — | — |

**End-to-end table** (agent-selection accuracy, both models):

| Method | Agent-selection accuracy (Model A) | Agent-selection accuracy (Model B) |
|---|---|---|
| expose_all | — | — |
| bm25 | — | — |
| dense | — | — |
| hybrid | — | — |
| hybrid_rerank | — | — |

---

## 9. Query-Class Breakdowns

Every aggregate metric is also reported per query class:

- `easy`
- `hard_negative`
- `ambiguous`
- `no_match`
- `cross_server`

**Why:** Aggregate accuracy can hide large per-class differences. A method
that improves easy queries but degrades hard negatives is not a clear win.
The per-class table is where the "when it helps and when it doesn't" story
lives.

---

## 10. Exit Criteria

**What counts as "method X helps":**

A retrieval method **helps** if, on the **validation split**:

- Hit@5 improves by ≥ 5 percentage points over the previous method in the
  chain (bm25 → dense → hybrid → hybrid_rerank), **and**
- No query class regresses by > 5 percentage points.

If a method does not meet both conditions, it is reported as "no measurable
improvement on this benchmark" and is not carried forward. The ablation table
still reports its numbers.

**What counts as a "done" project:**

- [ ] Corpus v1: 200 tools, layer-tagged, domain-tagged, hard-negative pairs documented
- [ ] Queries v1: 300 queries, labeled, split, kappa > 0.7 on pilot
- [ ] Eval harness: one command produces the metrics JSON for any config
- [ ] Gateway: `find_tools` + `call_tool` working against ≥2 real MCP servers
- [ ] Ablation: all 5 configurations evaluated on test split
- [ ] Per-class breakdown: reported for all configurations
- [ ] Token count: measured with the actual tokenizer, not estimated
- [ ] Static report: HTML/markdown with charts, generated by one command
- [ ] README: reproducibility instructions that a second person can follow

---

## 11. Registry Version Semantics

**What the version is:** A short string (e.g., a SHA-256 prefix of the sorted
tool_id list plus the sorted description hashes) that changes whenever any
tool is added, removed, or has its description/schema changed.

**When the version changes:**
- Tool added
- Tool removed
- Tool description changed
- Tool input_schema changed

**What uses the version:**
- Cache keys: `(query_hash, registry_version)`. A cache entry is valid only
  for the registry version it was created under.
- Eval logs: every result row records the registry_version so results can be
  reproduced.
- The retrieval index: rebuilt when the version changes.

**Where the version is computed:** `ToolRegistry.version()` (implementation
in Step 3). The eval harness calls `registry.version()` once per run and
records it in the metrics JSON.

---

## Change Log

| Version | Date | Change |
|---|---|---|
| 1.0 | 20/12/2026 | Initial Freeze |
| 1.1 | 22/12/2026 | Cross-server target reduced from 30 to 12 (corpus v1 supports 12 groups); 18 queries redistributed to easy |