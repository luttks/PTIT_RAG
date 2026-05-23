"""Plotting functions for chunk evaluation results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use a clean, modern style
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_results(results_file: str | Path) -> list[dict[str, Any]]:
    """Load evaluation results from JSON."""
    with open(results_file, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────────
#  Hit@K Bar Chart
# ──────────────────────────────────────────────────────────────────────────────

def plot_hit_at_k(results: list[dict[str, Any]], save_path: str | Path | None = None) -> plt.Figure:
    """Plot grouped bar chart for Hit@1, Hit@3, Hit@5, Hit@10 across configs."""
    configs = [r["name"] for r in results]
    hit_keys = ["hit_at_1", "hit_at_3", "hit_at_5", "hit_at_10"]

    x = np.arange(len(configs))
    width = 0.18
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(13, 6))

    for i, (key, color) in enumerate(zip(hit_keys, colors)):
        values = [r.get(key, 0) for r in results]
        bars = ax.bar(x + i * width, values, width, label=key.replace("hit_at_", "Hit@"),
                      color=color, edgecolor="white", linewidth=0.7)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(configs, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Hit Rate (%)", fontsize=11)
    ax.set_title("Hit@K Performance Across Chunk Configurations", fontsize=13, fontweight="bold", pad=15)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
#  Keyword Match + Chunk Size Scatter
# ──────────────────────────────────────────────────────────────────────────────

def plot_keyword_vs_hit(results: list[dict[str, Any]], save_path: str | Path | None = None) -> plt.Figure:
    """Scatter plot: Hit@3 vs Keyword Match Rate, bubble size = chunk count."""
    fig, ax = plt.subplots(figsize=(9, 6))

    hit3 = [r.get("hit_at_3", 0) for r in results]
    kw = [r.get("keyword_match_rate", 0) for r in results]
    chunk_counts = [r.get("total_chunks", 100) for r in results]
    sizes = [c / 5 for c in chunk_counts]

    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
    for i, (h, k, sc, name) in enumerate(zip(hit3, kw, sizes, [r["name"] for r in results])):
        ax.scatter(h, k, s=sc, color=colors[i % len(colors)], zorder=3,
                   label=name, edgecolors="white", linewidths=1.2, alpha=0.85)
        ax.annotate(name, (h, k), textcoords="offset points",
                    xytext=(8, 5), fontsize=8.5)

    ax.set_xlabel("Hit@3 (%)", fontsize=11)
    ax.set_ylabel("Keyword Match Rate (%)", fontsize=11)
    ax.set_title("Retrieval Quality: Hit@3 vs Keyword Match", fontsize=13, fontweight="bold", pad=15)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.set_xlim(60, 100)
    ax.set_ylim(40, 100)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
#  Chunk Size Distribution (per config)
# ──────────────────────────────────────────────────────────────────────────────

def plot_chunk_size_distribution(
    chunk_stats: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Box plot + violin of chunk size distributions per config."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    labels = [s["name"] for s in chunk_stats]
    mean_sizes = [s.get("mean_chunk_size", 0) for s in chunk_stats]
    stds = [s.get("std_chunk_size", 0) for s in chunk_stats]
    mins = [s.get("min_chunk_size", 0) for s in chunk_stats]
    maxs = [s.get("max_chunk_size", 0) for s in chunk_stats]

    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    # Bar chart: mean ± std
    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x, mean_sizes, yerr=stds, capsize=5,
           color=colors[:len(labels)], edgecolor="white", linewidth=0.8, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Chunk Size (characters)", fontsize=11)
    ax.set_title("Mean Chunk Size ± Std Dev", fontsize=12, fontweight="bold")
    for i, (m, mi, ma) in enumerate(zip(mean_sizes, mins, maxs)):
        ax.text(i, m + stds[i] + 8, f"[{mi}–{ma}]", ha="center", va="bottom", fontsize=7.5)

    # Range plot: min / max / mean
    ax2 = axes[1]
    x2 = np.arange(len(labels))
    ax2.hlines(mean_sizes, x2 - 0.2, x2 + 0.2, colors=colors[:len(labels)],
                linewidth=3, label="Mean")
    ax2.vlines(x2, mins, maxs, colors="#cccccc", linewidth=1.5, alpha=0.6)
    ax2.scatter(x2, mins, color="gray", s=20, zorder=3, label="Min")
    ax2.scatter(x2, maxs, color="gray", s=20, zorder=3, label="Max")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax2.set_ylabel("Chunk Size (characters)", fontsize=11)
    ax2.set_title("Chunk Size Range (Min–Max)", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)

    fig.suptitle("Chunk Size Statistics Across Configurations", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
#  Heatmap: Metric x Config
# ──────────────────────────────────────────────────────────────────────────────

def plot_metrics_heatmap(results: list[dict[str, Any]], save_path: str | Path | None = None) -> plt.Figure:
    """Heatmap of normalized scores per metric per config."""
    metric_keys = [
        ("hit_at_1", "Hit@1"),
        ("hit_at_3", "Hit@3"),
        ("hit_at_5", "Hit@5"),
        ("hit_at_10", "Hit@10"),
        ("keyword_match_rate", "Keyword Match"),
        ("title_preserved_ratio", "Title Preserved"),
    ]

    configs = [r["name"] for r in results]
    labels = [l for _, l in metric_keys]
    data = np.array([[r.get(k, 0) for k, _ in metric_keys] for r in results])

    # Normalize per metric to 0-1
    data_norm = (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0) + 1e-9)

    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(data_norm.T, cmap="YlGn", aspect="auto")

    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, fontsize=10, rotation=15, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)

    # Annotate with actual values
    for i in range(len(configs)):
        for j in range(len(labels)):
            val = data[i, j]
            color = "white" if data_norm[i, j] > 0.6 else "black"
            ax.text(i, j, f"{val:.1f}", ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")

    ax.set_title("Normalized Chunk Evaluation Metrics (darker = better)", fontsize=13, fontweight="bold", pad=15)
    fig.colorbar(im, ax=ax, label="Normalized Score")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ──────────────────────────────────────────────────────────────────────────────
#  Summary Table (ASCII + PNG)
# ──────────────────────────────────────────────────────────────────────────────

def print_summary_table(results: list[dict[str, Any]]) -> None:
    """Print a formatted ASCII summary table."""
    header = (
        f"{'Config':<30} {'Hit@1':>8} {'Hit@3':>8} {'Hit@5':>8} "
        f"{'Hit@10':>8} {'Keyword':>8} {'Chunks':>8} {'MeanSz':>8}"
    )
    sep = "-" * len(header)

    print("\n" + "=" * len(header))
    print("  CHUNK EVALUATION SUMMARY")
    print("=" * len(header))
    print(header)
    print(sep)

    for r in results:
        print(
            f"{r['name']:<30} "
            f"{r.get('hit_at_1', 0):>7.1f}% "
            f"{r.get('hit_at_3', 0):>7.1f}% "
            f"{r.get('hit_at_5', 0):>7.1f}% "
            f"{r.get('hit_at_10', 0):>7.1f}% "
            f"{r.get('keyword_match_rate', 0):>7.1f}% "
            f"{r.get('total_chunks', 0):>8} "
            f"{r.get('mean_chunk_size', 0):>7.0f}"
        )
    print(sep)

    best_hit3 = max(results, key=lambda r: r.get("hit_at_3", 0))
    best_kw = max(results, key=lambda r: r.get("keyword_match_rate", 0))
    print(f"\n  Best by Hit@3:           {best_hit3['name']} ({best_hit3.get('hit_at_3', 0):.1f}%)")
    print(f"  Best by Keyword Match:    {best_kw['name']} ({best_kw.get('keyword_match_rate', 0):.1f}%)")
    print()


def plot_all(results: list[dict[str, Any]], output_dir: str | Path) -> None:
    """Generate and save all plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n  Generating plots...")

    plot_hit_at_k(results, save_path=output_dir / "01_hit_at_k.png")
    plot_keyword_vs_hit(results, save_path=output_dir / "02_keyword_vs_hit.png")
    plot_chunk_size_distribution(results, save_path=output_dir / "03_chunk_size_stats.png")
    plot_metrics_heatmap(results, save_path=output_dir / "04_metrics_heatmap.png")

    print(f"  Plots saved to: {output_dir}/")
