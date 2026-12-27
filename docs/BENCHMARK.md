# Waypoint Benchmark — Frozen Specification

**Version:** 1.6
**Status:** Frozen on 27/12/2026
**Freeze owner:** Ritam Raha

This document freezes all methodological decisions for the Waypoint benchmark.
Any change to this document after freezing requires a new version (v1.x) and
a note explaining what changed and why.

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

| Class | Definition | Actual | % |
|---|---|---|---|
| `easy` | One obvious correct tool; no close alternatives | 241 | 80% |
| `hard_negative` | Correct tool plus ≥2 same-server distractors | 16 | 5% |
| `ambiguous` | ≥2 acceptable tools on ≥2 servers; multiple valid routes | 10 | 3% |
| `no_match` | No registered tool satisfies the request | 30 | 10% |
| `cross_server` | Correct tool exists on ≥2 servers; must pick one | 3 | 1% |

**Deviation note (v1.5):** Corpus v1 supports:
- 13 `(action, object)` groups spanning ≥2 servers after a content-word
  overlap filter (Jaccard ≥ 0.10) → 10 ambiguous + 3 cross-server
- 16 non-decoy tools with ≥2 same-server distractors → 16 hard-negative
- 30 distinct no-match queries that pass the lexical screening filter
- The remaining 241 queries are `easy`

The originally targeted sizes (30 ambiguous, 12 cross-server, 90 hard-negative)
were not achievable with corpus v1. The surplus was redistributed to `easy`.

**Underpowered classes:** With n=16 hard-negative, n=10 ambiguous, and n=3
cross-server, those classes are **severely underpowered**. A single query
changing its outcome moves Hit@5 by:
- ~33 percentage points for `cross_server` (n=3)
- ~10pp for `ambiguous` (n=10)
- ~6pp for `hard_negative` (n=16)

Results for those classes are **directional only**. They should be reported
with sample sizes visible and should not be used to draw statistical
conclusions. The `easy` (n=241, 80%) and `no_match` (n=30, 10%) classes carry
the primary weight of the benchmark.

**No-match queries:** acceptable_tool_ids is the empty list. The system
"hits" if it abstains (returns no tool above the no-match threshold).

**Paraphrase generation rule:** Every easy query for the same tool shares a
`paraphrase_group` identifier (`easy_<tool_id>`). Two easy queries for the
same tool use different templates so the query texts are distinct.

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

### No-match verification

No-match queries are filtered through an automated lexical check
(`verify_no_match_queries` in `scripts/build_queries.py`): a query is
rejected if any tool's name+description contains all of the query's
significant words. This is a **lexical screening check, not semantic
proof of unanswerability**. A tool could plausibly serve a query even
if its description doesn't use the exact query words (e.g., "book a
flight" could be served by "create_reservation" even though "flight"
doesn't appear). Likewise, a tool that mentions all the query words
might not actually perform the requested operation.

After the lexical filter, the remaining no-match queries are **manually
reviewed against the corpus**. The manual review is the authoritative
check; the lexical filter just reduces the manual review burden. Any
no-match query that a reviewer judges to be servable is removed from the
benchmark (or rewritten to be genuinely unanswerable).

### Manual review (v1.5)

Manual review of the template-generated queries was completed on 22/12/2026:

**Hard-negative (n=16):** All 16 queries have 2 same-server distractors that
are semantically close to the correct tool and functionally distinct. The
contradiction wording is derived from the actual distractors' action or
object: when a distractor has a different action verb from the correct tool,
the action verb is used ("not just search for it"); when a distractor shares
the correct tool's action but differs in object, the object is used ("not a
pull request or an issue"). This ensures each query's wording distinguishes
the correct tool from each distractor.

**Ambiguous (n=10):** All 10 groups have ≥2 acceptable tools that genuinely
satisfy the query. One tool (`datadog.create_event`, which posts monitoring
events, not calendar events) was excluded from the `(create, event)` group
during review; the group now contains calendar, luma, eventbrite, meetup.

**Cross-server (n=3):** All 3 groups have acceptable tools on ≥2 servers that
genuinely satisfy the query.

**No-match (n=30):** All 30 confirmed unanswerable by any tool in corpus v1.
No food, weather, home-automation, or translation tools exist in the corpus.

These manual reviews complement the automated lexical/semantic filters; they
do not replace the human annotation protocol in §5 (which remains deferred
to Step 4b).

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

### Current status (v1.5)

The query set is **template-generated and template-labeled**. The annotation
protocol above (two independent annotators, kappa > 0.7) has **not** been run
on the current 300 queries.

What has been done instead:
- Labels are correct by construction for the templates (the template knows
  the answer).
- Automated semantic filters (same-server distractors, content-word overlap
  for ambiguous/cross-server groups, lexical screening for no-match).
- **Manual review** of the 16 hard-negative, 10 ambiguous, 3 cross-server,
  and 30 no-match queries (see §3 "Manual review").

A 50-query human-annotated pilot is planned as **Step 4b**, after the
retrieval pipeline (Steps 6–9) is working. The pilot will validate the
template labels and produce a reported kappa. Until then, the benchmark
should be described as **synthetically labeled and manually reviewed** in
any writeup.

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

**Ablation table** (filled in §12):

| Method | Hit@1 | Hit@5 | MRR | Latency (ms) | Tokens |
|---|---|---|---|---|---|
| expose_all | N/A | N/A | N/A | — | — |
| bm25 | see §12 | see §12 | see §12 | see §12 | — |
| dense | see §12 | see §12 | see §12 | see §12 | — |
| hybrid | see §12 | see §12 | see §12 | see §12 | — |
| hybrid_rerank | see §12 | see §12 | see §12 | see §12 | — |

**End-to-end table** (agent-selection accuracy, both models — deferred, requires an LLM in the loop):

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

**Sample-size caution (v1.5):** The `ambiguous` (n=10), `cross_server` (n=3),
and `hard_negative` (n=16) classes are small. Per-class results for those
classes should be labeled "(directional, n=X)" in the report.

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

**Note on the Hit@5 criterion (v1.6):** On this benchmark, Hit@5 saturates
at 1.0 for all four methods on the test split (and for dense/hybrid/rerank
on val/dev). The Hit@5-improvement criterion is therefore unreachable, and
the ablation is reported at the Hit@1 and per-class Hit@1 level. See §12.

**What counts as a "done" project:**

- [x] Corpus v1: 200 tools, layer-tagged, domain-tagged, hard-negative pairs documented
- [x] Queries v1: 300 queries, labeled, split, paraphrase groups intact
- [x] Eval harness: one command produces the metrics JSON for any config
- [x] Gateway: `find_tools` + `call_tool` working against ≥2 real MCP servers (calc via stdio, echo via SSE)
- [x] Ablation: all 4 retrieval methods evaluated on test split (expose_all baseline defined at the agent-selection level in §7; the agent-selection evaluation is deferred)
- [x] Per-class breakdown: reported for all configurations
- [ ] Token count: measured with the actual tokenizer, not estimated (deferred — the retrieval-level ablation uses latency; token measurement belongs to the agent-selection evaluation in §6/§7, which requires an LLM in the loop and was not built)
- [x] Static report: HTML/markdown with charts, generated by one command (`scripts/generate_report.py`)
- [x] README: reproducibility instructions that a second person can follow
- [ ] Annotation pilot (Step 4b): 50 queries human-annotated, kappa > 0.7 (deferred — labels are template-generated + manually reviewed; the pilot was not run)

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

## 12. Results

The test split (n=60) was evaluated once, after thresholds and models were
frozen on validation (BM25 threshold 5.0, dense threshold 0.7;
bge-small-en-v1.5 for dense, bge-reranker-base for rerank; RRF k=60; rerank
candidate_k=50 / top_k=5). No tuning was done on the test split.

### Test-split ablation

| Method | Hit@1 | Hit@5 | MRR | No-match precision | No-match recall | Latency mean (ms) | Latency p95 (ms) |
|---|---|---|---|---|---|---|---|
| bm25 | 0.981 | 1.000 | 0.991 | 1.000 | 1.000 | 0.44 | 0.51 |
| dense | 0.963 | 1.000 | 0.981 | 1.000 | 1.000 | 40.92 | 85.45 |
| hybrid | 0.963 | 1.000 | 0.981 | 1.000 | 1.000 | 33.11 | 52.68 |
| hybrid_rerank | 0.944 | 1.000 | 0.972 | 1.000 | 1.000 | 215.83 | 531.44 |

### Per-class Hit@1 (test)

| Class | n | bm25 | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|---|
| easy | 48 | 1.000 | 0.958 | 0.958 | 0.958 |
| hard_negative | 3 | 0.667 | 1.000 | 1.000 | 0.667 |
| ambiguous | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| cross_server | 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| no_match | 6 | 1.000 | 1.000 | 1.000 | 1.000 |

### Three-split comparison (Hit@1)

| Method | val (n=60) | dev (n=180) | test (n=60) |
|---|---|---|---|
| bm25 | 0.907 | 0.852 | 0.981 |
| dense | 0.963 | 0.932 | 0.963 |
| hybrid | 0.926 | 0.901 | 0.963 |
| hybrid_rerank | 0.981 | 0.926 | 0.944 |

### Interpretation

- **No method dominates across splits.** Val favors `hybrid_rerank` (0.981),
  dev favors `dense` (0.932), test favors `bm25` (0.981). The differences
  are small relative to split variance.
- **Hit@5 saturates at 1.0 for all four methods on the test split.** The
  discriminating metric is Hit@1 and the per-class Hit@1 breakdown.
- **Hard-negative is directional only** (n=3 on test, n=10 on dev). Dense and
  hybrid get 3/3 on test hard-negative; BM25 and hybrid_rerank get 2/3. One
  query moves the class Hit@1 by 33pp.
- **Latency cost:** BM25 0.44ms → hybrid 33.1ms → dense 40.9ms →
  hybrid_rerank 215.8ms. The simpler BM25 is the best value on this
  benchmark: top Hit@1 at ~500× lower latency than rerank.
- **The "method X helps" rule (§10):** the Hit@5-improvement criterion is
  unreachable on this benchmark (Hit@5 = 1.0 for all methods), so the
  ablation is reported at the Hit@1 and per-class Hit@1 level. Under that
  reading: dense does not clearly beat BM25 on test (0.963 vs 0.981), hybrid
  matches dense, and rerank is worse than dense on test (0.944 vs 0.963)
  despite its val win. The honest conclusion is that **the retrieval-method
  differences are within small-sample noise on this benchmark**, and the
  latency cost of the complex methods is not justified by a measurable
  accuracy gain on the held-out test set.

### Limitations

- **Small test split (n=60).** Hit@1 differences of ±3pp are within noise.
  The hard-negative (n=3), ambiguous (n=2), and cross-server (n=1) class
  sizes make those per-class results directional only.
- **Queries are template-generated.** They share tokens with tool
  names/descriptions, which favors lexical retrieval (BM25). A
  human-annotated query set with more paraphrase would likely shift the
  balance toward dense.
- **Corpus is 200 tools.** At larger scale (thousands of tools), retrieval
  quality matters more and the latency trade-off may favor hybrid/dense.

### Full report

- [`results/report.md`](../results/report.md) — the full ablation report (markdown)
- [`results/report.html`](../results/report.html) — the report with embedded charts
- [`results/final_eval.json`](../results/final_eval.json) — the raw metrics for all four methods on the test split
- [`results/charts/`](../results/charts/) — the four chart PNGs

---

## Change Log

| Version | Date | Change |
|---|---|---|
| 1.0 | 20/12/2026 | Initial freeze |
| 1.1 | 22/12/2026 | Cross-server target reduced from 30 to 12 (corpus v1 supports 12 groups); 18 queries redistributed to easy |
| 1.2 | 23/12/2026 | Ambiguous 30→10, cross-server 12→4 (corpus v1 has 14 action/object groups); easy 138→166; labels documented as template-generated; label-correctness tests added |
| 1.3 | 23/12/2026 | Hard-negative target 90→43 (corpus v1 has 43 tools with ≥2 distractors); easy 166→213; hard-negative/ambiguous/cross-server documented as underpowered |
| 1.4 | 23/12/2026 | Stricter semantic filters: same-server hard-neg distractors (43→16), content-word group filter (14→13 groups); new distribution: easy 241, hard_negative 16, ambiguous 10, cross_server 3, no_match 30; underpowered-class note added |
| 1.5 | 23/12/2026 | Hard-negative contradiction uses action+object (fixes 3 logically-confusing queries); datadog.create_event excluded from ambiguous group; manual review documented; cross-server test-split requirement added |
| 1.6 | 27/12/2026 | Test-split ablation results frozen (4 methods, 5 metrics); §12 Results added; no tuning on test; §10 checkboxes updated; Hit@5 saturation note added to §10 |