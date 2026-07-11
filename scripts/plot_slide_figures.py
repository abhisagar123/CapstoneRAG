"""Cropped, presentation-ready story figures for the progress talk.

The full pooled matrix charts (scripts/plot_pooled.py) pack ~19 configs into one strip —
great for the record, unreadable on a projector. This script renders THREE focused figures,
each showing only the 3-5 configs that carry a specific slide's story, with value labels on
the bars and large fonts. No model, no network — reads the committed pooled CSVs.

Figures (written to results/pooled/figures-slides/):
  slide3_genk_unlock.png     — GenKnowledge baseline -> +thorough-prompt -> +top-3 (the unlock)
  slide3_genk_sizecurve.png  — GenKnowledge complete_top3 across 3B/8B/9B (bigger = WORSE)
  slide4_custs_unlock.png    — CustomerSupport baseline -> +PGC -> +thorough-prompt (the unlock)
  slide5_custs_wall.png      — CustomerSupport 8B winner vs its 4 same-generator challengers (the wall)

Run:
    .venv-eda/bin/python scripts/plot_slide_figures.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")                          # headless: write files, never open a window
import matplotlib.pyplot as plt

POOLED = "results/pooled"
OUT_DIR = "results/pooled/figures-slides"

# Match the house style from src/evaluator/compare.py::plot_matrix.
METRICS = ["relevance", "utilization", "completeness", "adherence"]
COLORS = {"relevance": "#4C72B0", "utilization": "#DD8452",
          "completeness": "#55A868", "adherence": "#C44E52"}


def pull(fname, domain, config_name):
    """Return {metric: float} for one exact (file, domain, config_name) — no merge, no
    config-name collision (we name the file), so a config's 3B and 8B rows never mix."""
    with open(os.path.join(POOLED, fname), newline="") as f:
        for r in csv.DictReader(f):
            cn = r.get("config_name") or r.get("config_id")
            if r["domain"] == domain and cn == config_name:
                return {m: float(r[m]) for m in METRICS}
    raise SystemExit(f"not found: {config_name} / {domain} in {fname}")


def grouped_bars(groups, series_metrics, title, subtitle, out_name, *, ymax=0.8):
    """One grouped-bar figure. `groups` = [(xlabel, {metric: val}), ...];
    `series_metrics` = which metrics to draw as bars within each group."""
    fig, ax = plt.subplots(figsize=(max(7.5, 2.1 * len(groups)), 5.0))
    n = len(series_metrics)
    width = 0.8 / n
    x = range(len(groups))
    for j, metric in enumerate(series_metrics):
        offsets = [i + (j - (n - 1) / 2) * width for i in x]
        vals = [g[1][metric] for g in groups]
        bars = ax.bar(offsets, vals, width, label=metric, color=COLORS[metric])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels([g[0] for g in groups], fontsize=11)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("TRACe score", fontsize=12)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=26)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center",
            va="bottom", fontsize=11, color="#444")
    ax.legend(fontsize=10, ncol=n, loc="upper right", framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, out_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def main():
    print("rendering slide figures:")

    # ── Slide 3 (unlock): GenKnowledge baseline -> +thorough prompt -> +top-3 (3B) ────
    # Mirror of slide 4's before/after. Completeness climbs 0.36 -> 0.42 -> 0.66 while
    # adherence stays flat (~0.54) — coverage bought without losing grounding.
    genk_unlock = [
        ("baseline",
         pull("ragbench_matrix_n50_pooled.csv", "GenKnowledge",
              "grounded_pooled_norerank.yaml")),
        ("+ thorough\nprompt",
         pull("ragbench_matrix_n50_pooled_complete.csv", "GenKnowledge",
              "grounded_pooled_complete.yaml")),
        ("+ top-3\n(winner)",
         pull("ragbench_matrix_n50_pooled_complete_top3.csv", "GenKnowledge",
              "grounded_pooled_complete_top3.yaml")),
    ]
    grouped_bars(
        genk_unlock, METRICS,
        "GenKnowledge: the coverage unlock",
        "completeness 0.36 → 0.66 as we add the prompt then tighten to top-3; adherence holds",
        "slide3_genk_unlock.png")

    # ── Slide 3 size curve — complete_top3 on 3B / 8B / 9B ────────────────────────────
    # The star finding: completeness FALLS as the generator grows (over-summarising).
    genk = [
        ("llama3.2:3b\n(winner)",
         pull("ragbench_matrix_n50_pooled_complete_top3.csv", "GenKnowledge",
              "grounded_pooled_complete_top3.yaml")),
        ("llama3.1:8b",
         pull("ragbench_matrix_n50_pooled_complete_top3_llama8b.csv", "GenKnowledge",
              "grounded_pooled_complete_top3.yaml")),
        ("gemma2:9b",
         pull("ragbench_matrix_n50_pooled_complete_top3_gemma.csv", "GenKnowledge",
              "grounded_pooled_complete_top3_gemma.yaml")),
    ]
    grouped_bars(
        genk, METRICS,
        "GenKnowledge: bigger generator is WORSE",
        "same config (complete + top-3), only the generator changes  →  completeness falls",
        "slide3_genk_sizecurve.png")

    # ── Slide 4: CustomerSupport unlock — baseline -> +PGC -> +thorough prompt (3B) ────
    custs_unlock = [
        ("baseline\n(fixed chunks)",
         pull("ragbench_matrix_n50_pooled.csv", "CustomerSupport",
              "grounded_pooled_norerank.yaml")),
        ("+ PGC\nchunking",
         pull("ragbench_matrix_n50_pooled_pgc.csv", "CustomerSupport",
              "grounded_pooled_pgc.yaml")),
        ("+ thorough\nprompt",
         pull("ragbench_matrix_n50_pooled_pgc_complete.csv", "CustomerSupport",
              "grounded_pooled_pgc_complete.yaml")),
    ]
    grouped_bars(
        custs_unlock, METRICS,
        "CustomerSupport: the chunking unlock (levers stack)",
        "relevance +81%, completeness ×2.1 from PGC; the prompt adds on top",
        "slide4_custs_unlock.png")

    # ── Slide 5: CustomerSupport wall — 8B winner vs its 4 same-generator forks ───────
    # All four are ONE lever off the 8B winner (fair, same-generator comparison). SAC (3B)
    # and gemma (9B) are also rejected but on OTHER generators, so they're noted on the
    # slide, not mixed into this same-generator chart. Focus on the two metrics CustS lags.
    win = pull("ragbench_matrix_n50_pooled_pgc_complete_llama8b.csv", "CustomerSupport",
               "grounded_pooled_pgc_complete.yaml")
    custs_wall = [
        ("winner\npgc_complete", win),
        ("+ top_n=10",
         pull("ragbench_matrix_n50_pooled_pgc_complete_topn10.csv", "CustomerSupport",
              "grounded_pooled_pgc_complete_topn10.yaml")),
        ("+ MMR",
         pull("ragbench_matrix_n50_pooled_pgc_complete_mmr.csv", "CustomerSupport",
              "grounded_pooled_pgc_complete_mmr.yaml")),
        ("coverage\nprompt",
         pull("ragbench_matrix_n50_pooled_pgc_coverage.csv", "CustomerSupport",
              "grounded_pooled_pgc_coverage.yaml")),
        ("few-shot\nprompt",
         pull("ragbench_matrix_n50_pooled_pgc_fewshot.csv", "CustomerSupport",
              "grounded_pooled_pgc_fewshot.yaml")),
    ]
    grouped_bars(
        custs_wall, ["completeness", "adherence"],
        "CustomerSupport: nothing beats the winner (the capacity wall)",
        "4 levers, each one change off the 8B winner — none clears it (N=50)",
        "slide5_custs_wall.png", ymax=0.7)

    print("done.")


if __name__ == "__main__":
    main()
