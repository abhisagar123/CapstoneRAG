"""plot_rgb_results.py — Generate graphs for RGB evaluation results.

Reads rgb_scores.json (output of compute_rgb_scores.py) and generates:
  1. Noise Robustness — Line chart (accuracy vs noise rate, one line per model)
  2. Negative Rejection — Bar chart (rejection rate per model)
  3. Information Integration — Line chart (accuracy vs noise rate 0/0.2/0.4)
  4. Counterfactual Robustness — Grouped bar chart (ACC, ACC_doc, ED, CR per model)

Usage:
    python scripts/plot_rgb_results.py
    python scripts/plot_rgb_results.py --scores results/rgb/rgb_scores.json
    python scripts/plot_rgb_results.py --out-dir results/rgb/plots
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['figure.dpi'] = 150

# ── Color palette — one color per model ──────────────────────────────────────
COLORS = [
    "#0A9396",  # teal
    "#E9C46A",  # gold
    "#2D9D78",  # green
    "#C1121F",  # red
    "#264653",  # dark blue
    "#F4A261",  # orange
]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def load_scores(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ── Plot 1: Noise Robustness ──────────────────────────────────────────────────
def plot_noise_robustness(scores: dict, out_dir: str):
    noise_data = scores.get("noise_robustness", {})
    noise_rates = [0.0, 0.2, 0.4, 0.6, 0.8]
    models = list(noise_data.keys())

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, model in enumerate(models):
        y = [noise_data[model].get(str(r), noise_data[model].get(r)) for r in noise_rates]
        ax.plot(noise_rates, y,
                marker=MARKERS[i % len(MARKERS)],
                color=COLORS[i % len(COLORS)],
                linewidth=2, markersize=7, label=model)

    ax.set_xlabel("Noise Ratio", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Noise Robustness — Accuracy under Different Noise Ratios", fontsize=13, fontweight="bold")
    ax.set_xticks(noise_rates)
    ax.set_xticklabels([str(r) for r in noise_rates])
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9)
    fig.tight_layout()

    out = os.path.join(out_dir, "noise_robustness.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 2: Negative Rejection ────────────────────────────────────────────────
def plot_negative_rejection(scores: dict, out_dir: str):
    rej_data = scores.get("negative_rejection", {})
    models = list(rej_data.keys())
    values = [rej_data[m] for m in models]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(models, values,
                  color=COLORS[:len(models)],
                  edgecolor="white", linewidth=0.8, width=0.55)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.8,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylabel("Rejection Rate (%)", fontsize=12)
    ax.set_title("Negative Rejection — Rejection Rate per Model", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.2 + 5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", labelsize=10)
    fig.tight_layout()

    out = os.path.join(out_dir, "negative_rejection.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 3: Information Integration ──────────────────────────────────────────
def plot_information_integration(scores: dict, out_dir: str):
    int_data = scores.get("information_integration", {})
    noise_rates = [0.0, 0.2, 0.4]
    models = list(int_data.keys())

    fig, ax = plt.subplots(figsize=(8, 5.5))

    for i, model in enumerate(models):
        y = [int_data[model].get(str(r), int_data[model].get(r)) for r in noise_rates]
        ax.plot(noise_rates, y,
                marker=MARKERS[i % len(MARKERS)],
                color=COLORS[i % len(COLORS)],
                linewidth=2, markersize=7, label=model)

    ax.set_xlabel("Noise Ratio", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Information Integration — Accuracy under Different Noise Ratios", fontsize=13, fontweight="bold")
    ax.set_xticks(noise_rates)
    ax.set_xticklabels([str(r) for r in noise_rates])
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    fig.tight_layout()

    out = os.path.join(out_dir, "information_integration.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 4: Counterfactual Robustness ─────────────────────────────────────────
def plot_counterfactual_robustness(scores: dict, out_dir: str):
    cf_data = scores.get("counterfactual_robustness", {})
    models = list(cf_data.keys())
    metrics = ["acc", "acc_doc", "ed", "cr"]
    labels  = ["ACC\n(closed-book)", "ACC_doc\n(with wrong docs)", "ED\n(error detection)", "CR\n(error correction)"]

    x = range(len(models))
    width = 0.2
    offsets = [-1.5, -0.5, 0.5, 1.5]

    fig, ax = plt.subplots(figsize=(11, 6))

    for j, (metric, label) in enumerate(zip(metrics, labels)):
        vals = [cf_data[m].get(metric, 0) or 0 for m in models]
        offset = offsets[j] * width
        bars = ax.bar([xi + offset for xi in x], vals,
                      width=width, label=label,
                      color=COLORS[j % len(COLORS)],
                      edgecolor="white", linewidth=0.6)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.5,
                        f"{val:.1f}",
                        ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(list(x))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Counterfactual Robustness — ACC, ACC_doc, ED, CR per Model",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()

    out = os.path.join(out_dir, "counterfactual_robustness.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 5: Summary heatmap ───────────────────────────────────────────────────
def plot_summary_heatmap(scores: dict, out_dir: str):
    """Single heatmap showing all key metrics across all models."""
    import numpy as np

    noise_data = scores.get("noise_robustness", {})
    rej_data   = scores.get("negative_rejection", {})
    int_data   = scores.get("information_integration", {})
    cf_data    = scores.get("counterfactual_robustness", {})

    models = list(noise_data.keys())
    col_labels = ["Noise\n(NR=0)", "Noise\n(NR=0.4)", "Noise\n(NR=0.8)",
                  "Rejection", "Integration\n(NR=0)", "Integration\n(NR=0.4)",
                  "CF: ED", "CF: CR"]

    data = []
    for m in models:
        row = [
            noise_data[m].get("0.0", noise_data[m].get(0.0, 0)),
            noise_data[m].get("0.4", noise_data[m].get(0.4, 0)),
            noise_data[m].get("0.8", noise_data[m].get(0.8, 0)),
            rej_data.get(m, 0),
            int_data[m].get("0.0", int_data[m].get(0.0, 0)),
            int_data[m].get("0.4", int_data[m].get(0.4, 0)),
            cf_data[m].get("ed", 0) or 0,
            cf_data[m].get("cr", 0) or 0,
            ]
        data.append(row)

    data = np.array(data, dtype=float)

    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=0, vmax=100)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=10)

    for i in range(len(models)):
        for j in range(len(col_labels)):
            val = data[i, j]
            color = "black" if val < 60 else "white"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, label="Score (%)", shrink=0.8)
    ax.set_title("RGB Evaluation Summary — All Models & Metrics", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out = os.path.join(out_dir, "rgb_summary_heatmap.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", default="results/rgb/rgb_scores.json",
                    help="Path to rgb_scores.json from compute_rgb_scores.py")
    ap.add_argument("--out-dir", default="results/rgb/plots",
                    help="Output directory for plots")
    args = ap.parse_args()

    if not os.path.exists(args.scores):
        print(f"ERROR: {args.scores} not found. Run compute_rgb_scores.py first.")
        return

    scores = load_scores(args.scores)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print(f"\nGenerating RGB plots → {args.out_dir}")

    plot_noise_robustness(scores, args.out_dir)
    plot_negative_rejection(scores, args.out_dir)
    plot_information_integration(scores, args.out_dir)
    plot_counterfactual_robustness(scores, args.out_dir)
    plot_summary_heatmap(scores, args.out_dir)

    print(f"\nDone! 5 plots saved to {args.out_dir}/")
    print("  - noise_robustness.png")
    print("  - negative_rejection.png")
    print("  - information_integration.png")
    print("  - counterfactual_robustness.png")
    print("  - rgb_summary_heatmap.png")


if __name__ == "__main__":
    main()