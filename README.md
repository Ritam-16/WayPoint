# Waypoint

An intelligent tool-discovery and routing gateway for AI agents using MCP (Model Context Protocol), with a reproducible benchmark for tool retrieval across a 200-tool catalog.

## Live demo

**[→ Open the project showcase](https://ritam-16.github.io/WayPoint/)**

One page: the benchmark table, the four charts, the 11-call gateway demo, and the links.

## What this is

Waypoint sits between an AI agent and N external tools exposed via MCP. Instead of the agent seeing every tool schema (which overflows the context window and degrades selection accuracy as the tool count grows), the agent calls two meta-tools:

- `find_tools(task, top_k)` — returns the most relevant tool schemas for a task
- `call_tool(tool_id, args)` — dispatches the call to the right backend MCP server

The repository contains:

1. **The gateway** — FastAPI app + MCP SDK client pool supporting two transports (stdio, SSE), with three backend MCP servers (`calc` via stdio, `echo` via SSE, `corpus` via stdio with 200 tools)
2. **The benchmark** — a 200-tool corpus (50 real + 100 synthetic + 50 hard-negative decoys) and 300 labeled queries across 5 classes, split 180 dev / 60 val / 60 test
3. **Four retrievers** implementing a common `Retriever` protocol — BM25, dense (bge-small-en-v1.5), hybrid (RRF), hybrid + cross-encoder rerank (bge-reranker-base)
4. **The evaluation harness** — one function `evaluate(retriever, queries, top_k)` returning a `Metrics` object (hit@1, hit@5, MRR, no-match precision/recall, latency mean/p95, per-class breakdown)

## Headline result — test split (n=60, frozen thresholds)

| Method | Hit@1 | Hit@5 | MRR | No-match recall | Latency mean (ms) |
|---|---|---|---|---|---|
| **bm25** (threshold 5.0) | **0.981** | 1.000 | **0.991** | 1.000 | **0.44** |
| dense (threshold 0.7) | 0.963 | 1.000 | 0.981 | 1.000 | 41.18 |
| hybrid (RRF, k=60) | 0.963 | 1.000 | 0.981 | 1.000 | 28.79 |
| hybrid_rerank | 0.944 | 1.000 | 0.972 | 1.000 | 248.77 |

**What the numbers say:**

- **No method dominates across splits.** Val favors `hybrid_rerank` (0.981), dev favors `dense` (0.932), test favors `bm25` (0.981). The differences are small relative to split variance.
- **All four methods saturate Hit@5 = 1.0** on the test split — every method finds an acceptable tool in the top 5. The discriminating metric is Hit@1.
- **Hard-negative (n=3 test, n=10 dev) is directional only.** Dense and hybrid get 3/3 on test hard-negative; BM25 and rerank get 2/3. One query moves class Hit@1 by 33pp.
- **BM25 is the best value on this benchmark** — top Hit@1 at 0.44ms, ~500× lower latency than hybrid_rerank. The cross-encoder's cost is not justified by a measurable accuracy gain on the held-out test set.

*Accuracy metrics are deterministic (same numbers on every run). Latency varies ±10% run-to-run — the numbers above are from the most recent `run_final_eval.py` run, also in `results/final_eval.json`.*

The full ablation report is in [`results/report.md`](results/report.md) (also [`results/report.html`](results/report.html) with charts). Raw metrics are in [`results/final_eval.json`](results/final_eval.json).

## Demo — 11 calls, one command

```bash
uv run python scripts/demo.py