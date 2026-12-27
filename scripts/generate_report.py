"""Generate the Waypoint evaluation report from results/final_eval.json.

Produces:
  results/report.md          — markdown report (ablation, per-class, 3-split, caveats)
  results/report.html        — same content with embedded charts (base64 PNGs)
  results/charts/*.png       — individual chart files

Usage:
    python scripts/generate_report.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path("results/final_eval.json")
REPORT_MD = Path("results/report.md")
REPORT_HTML = Path("results/report.html")
CHARTS_DIR = Path("results/charts")

# Frozen val/dev numbers from the ablation runs (recorded in the writeup).
# The test numbers come from results/final_eval.json.
VAL_NUMBERS = {
    "bm25":          {"hit_at_1": 0.907, "hit_at_5": 1.000, "mrr": 0.944, "latency": 0.18},
    "dense":         {"hit_at_1": 0.963, "hit_at_5": 1.000, "mrr": 0.978, "latency": 22.1},
    "hybrid":        {"hit_at_1": 0.926, "hit_at_5": 1.000, "mrr": 0.960, "latency": 59.8},
    "hybrid_rerank": {"hit_at_1": 0.981, "hit_at_5": 1.000, "mrr": 0.991, "latency": 407.1},
}
DEV_NUMBERS = {
    "bm25":          {"hit_at_1": 0.852, "hit_at_5": 0.969, "mrr": 0.899, "latency": 0.22},
    "dense":         {"hit_at_1": 0.932, "hit_at_5": 1.000, "mrr": 0.961, "latency": 28.9},
    "hybrid":        {"hit_at_1": 0.901, "hit_at_5": 0.969, "mrr": 0.928, "latency": 44.8},
    "hybrid_rerank": {"hit_at_1": 0.926, "hit_at_5": 0.975, "mrr": 0.947, "latency": 424.1},
}


def _load_results() -> dict:
    return json.loads(RESULTS_PATH.read_text())


def _save_chart(fig, name: str) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def make_hit1_bar_chart(results: dict) -> Path:
    methods = list(results.keys())
    hit1 = [results[m]["hit_at_1"] for m in methods]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(methods, hit1, color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("Hit@1")
    ax.set_title("Test split: Hit@1 by method")
    for bar, v in zip(bars, hit1):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.9, color="gray", linestyle="--", linewidth=0.7)
    return _save_chart(fig, "hit_at_1_bar.png")


def make_latency_vs_accuracy_scatter(results: dict) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, r in results.items():
        ax.scatter(r["mean_latency_ms"], r["hit_at_1"], s=80, label=m)
        ax.annotate(m, (r["mean_latency_ms"], r["hit_at_1"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Mean latency per query (ms, log scale)")
    ax.set_ylabel("Hit@1")
    ax.set_title("Test split: latency vs. accuracy")
    ax.grid(True, which="both", linestyle=":", linewidth=0.5)
    return _save_chart(fig, "latency_vs_accuracy.png")


def make_per_class_chart(results: dict) -> Path:
    classes = ["easy", "hard_negative", "ambiguous", "cross_server"]
    methods = list(results.keys())
    n_methods = len(methods)
    n_classes = len(classes)
    x = np.arange(n_classes)
    width = 0.8 / n_methods

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(methods):
        vals = []
        for c in classes:
            pc = results[m]["per_class"].get(c)
            vals.append(pc.get("hit_at_1", 0.0) if pc else 0.0)
        ax.bar(x + i * width - (n_methods - 1) * width / 2, vals, width, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Hit@1")
    ax.set_title("Test split: Hit@1 by query class")
    ax.legend(loc="lower right", fontsize=8)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
    return _save_chart(fig, "per_class_hit_at_1.png")


def make_three_split_chart(results: dict) -> Path:
    methods = list(results.keys())
    splits = {
        "val": VAL_NUMBERS,
        "dev": DEV_NUMBERS,
        "test": {m: {"hit_at_1": results[m]["hit_at_1"]} for m in methods},
    }
    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (split_name, split_data) in enumerate(splits.items()):
        vals = [split_data[m]["hit_at_1"] for m in methods]
        ax.bar(x + i * width - width, vals, width, label=split_name)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.80, 1.0)
    ax.set_ylabel("Hit@1")
    ax.set_title("Hit@1 across splits (val / dev / test)")
    ax.legend()
    return _save_chart(fig, "three_split_comparison.png")


def _fmt(v: float) -> str:
    return f"{v:.3f}"


def build_markdown(results: dict) -> str:
    methods = list(results.keys())
    lines: list[str] = []
    lines.append("# Waypoint — Evaluation Report")
    lines.append("")
    lines.append("**Benchmark:** 200-tool corpus, 300 labeled queries, splits 180 dev / 60 val / 60 test.")
    lines.append("")
    lines.append("**Evaluation:** Frozen test split, n=60. Thresholds tuned on validation only "
                 "(BM25 5.0, dense 0.7). Models: bge-small-en-v1.5 (dense), bge-reranker-base (rerank).")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Final ablation — test split")
    lines.append("")
    lines.append("| Method | Hit@1 | Hit@5 | MRR | No-match precision | No-match recall | Latency mean (ms) | Latency p95 (ms) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in methods:
        r = results[m]
        lines.append(
            f"| {m} | {_fmt(r['hit_at_1'])} | {_fmt(r['hit_at_5'])} | "
            f"{_fmt(r['mrr'])} | {_fmt(r['no_match_precision'])} | "
            f"{_fmt(r['no_match_recall'])} | {r['mean_latency_ms']:.2f} | "
            f"{r['p95_latency_ms']:.2f} |"
        )
    lines.append("")
    lines.append("## 2. Per-class Hit@1 (test split)")
    lines.append("")
    classes = ["easy", "hard_negative", "ambiguous", "cross_server", "no_match"]
    lines.append("| Class | n | " + " | ".join(methods) + " |")
    lines.append("|---|---|" + "|".join("---" for _ in methods) + "|")
    for c in classes:
        n = int(results[methods[0]]["per_class"].get(c, {}).get("count", 0))
        vals = []
        for m in methods:
            pc = results[m]["per_class"].get(c)
            if not pc:
                vals.append("—")
            elif c == "no_match":
                vals.append(_fmt(pc.get("no_match_hit_rate", 0.0)))
            else:
                vals.append(_fmt(pc.get("hit_at_1", 0.0)))
        lines.append(f"| {c} | {n} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## 3. Three-split comparison (Hit@1)")
    lines.append("")
    lines.append("| Method | val (n=60) | dev (n=180) | test (n=60) |")
    lines.append("|---|---|---|---|")
    for m in methods:
        lines.append(
            f"| {m} | {_fmt(VAL_NUMBERS[m]['hit_at_1'])} | "
            f"{_fmt(DEV_NUMBERS[m]['hit_at_1'])} | {_fmt(results[m]['hit_at_1'])} |"
        )
    lines.append("")
    lines.append("## 4. Interpretation")
    lines.append("")
    lines.append("- **No method dominates across splits.** Val favors hybrid_rerank (0.981), "
                 "dev favors dense (0.932), test favors bm25 (0.981). Differences are small "
                 "relative to split variance.")
    lines.append("- **All methods saturate Hit@5 = 1.0** on the test split; the discriminating "
                 "metric is Hit@1 and the per-class Hit@1 breakdown.")
    lines.append("- **Hard-negative (n=3 on test, n=10 on dev) is directional only.** "
                 "Dense and hybrid get 3/3 on test hard-negative; bm25 and hybrid_rerank get 2/3. "
                 "One query moves the class Hit@1 by 33pp.")
    lines.append("- **Latency cost:** bm25 0.44ms → dense 40.9ms → hybrid 33.1ms → hybrid_rerank 215.8ms. "
                 "The simpler bm25 is the best value: top Hit@1 at ~500× lower latency than rerank.")
    lines.append("")
    lines.append("## 5. Limitations")
    lines.append("")
    lines.append("- **Small test split (n=60).** Hit@1 differences of ±3pp are within noise. "
                 "The hard-negative (n=3), ambiguous (n=2), and cross-server (n=1) class sizes "
                 "make those per-class results directional only.")
    lines.append("- **Queries are template-generated.** They share tokens with tool names/descriptions, "
                 "which favors lexical retrieval (bm25). A human-annotated query set with more "
                 "paraphrase would likely shift the balance toward dense.")
    lines.append("- **Corpus is 200 tools.** At larger scale (thousands of tools), retrieval quality "
                 "matters more and the latency trade-off may favor hybrid/dense.")
    lines.append("")
    lines.append("## 6. Reproducibility")
    lines.append("")
    lines.append("```")
    lines.append("uv run pytest -v                              # 110 tests")
    lines.append("uv run python scripts/run_final_eval.py      # regenerate results/final_eval.json")
    lines.append("uv run python scripts/generate_report.py      # regenerate this report")
    lines.append("```")
    lines.append("")
    lines.append(f"**Registry version:** {results[methods[0]].get('registry_version', 'unknown')}")
    lines.append("")
    return "\n".join(lines)


def build_html(results: dict, md: str, chart_paths: dict[str, Path]) -> str:
    """Minimal HTML wrapper: converts the markdown to <pre> (readable) + embeds charts."""
    charts_html = []
    for title, path in chart_paths.items():
        b64 = _chart_to_base64(path)
        charts_html.append(
            f'<figure><img src="data:image/png;base64,{b64}" alt="{title}" />'
            f'<figcaption>{title}</figcaption></figure>'
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Waypoint — Evaluation Report</title>
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
pre {{ background: #f5f5f5; padding: 1rem; overflow-x: auto; font-size: 13px; }}
figure {{ margin: 1.5rem 0; }}
figure img {{ max-width: 100%; }}
figcaption {{ font-size: 0.85rem; color: #666; text-align: center; }}
</style>
</head>
<body>
<h1>Waypoint — Evaluation Report</h1>
{"".join(charts_html)}
<pre>{md.replace("<", "&lt;").replace(">", "&gt;")}</pre>
</body>
</html>
"""


def main() -> None:
    results = _load_results()

    # Charts
    chart_paths = {
        "Hit@1 by method": make_hit1_bar_chart(results),
        "Latency vs accuracy": make_latency_vs_accuracy_scatter(results),
        "Per-class Hit@1": make_per_class_chart(results),
        "Three-split comparison": make_three_split_chart(results),
    }

    md = build_markdown(results)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(md, encoding="utf-8")

    html = build_html(results, md, chart_paths)
    REPORT_HTML.write_text(html, encoding="utf-8")

    print(f"Wrote {REPORT_MD}")
    print(f"Wrote {REPORT_HTML}")
    print(f"Wrote {len(chart_paths)} charts to {CHARTS_DIR}/")
    for path in chart_paths.values():
        print(f"  - {path}")


if __name__ == "__main__":
    main()