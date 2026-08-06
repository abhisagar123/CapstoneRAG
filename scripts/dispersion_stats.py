"""dispersion_stats.py — Dispersion (std-dev), RMSE-vs-RAGBench-gold, and rank
correlation for R1 / B1 / B2 on the 100 Phase C examples.

The headline numbers in LEGAL_RAG_FINDINGS.md are means. Means hide spread.
This script computes, on the SAME stored telemetry (zero new Groq calls):

  - Per-config standard deviation of each TRACe metric across 100 examples.
  - RMSE between our per-example score and RAGBench's published gold score.
  - Spearman rank correlation between our score and RAGBench gold.
  - Per-example cross-config std (the realised "noise floor" between R1/B1/B2).

Writes docs/legal/DISPERSION_ANALYSIS.md and prints the same to stdout.
"""

import json
import math
import statistics as st
import sys
from pathlib import Path

# Repo root = parent of scripts/. Portable across machines and CI — same idiom
# as scripts/run_matrix.py and scripts/compare_reference.py.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TELEMETRY = ROOT / "results" / "telemetry" / "legal"
CONFIGS = {
    "R1": "legal_sac_dense.yaml__Legal.jsonl",
    "B1": "legal_phaseB_topn5.yaml__Legal.jsonl",
    "B2": "legal_phaseB_topn15.yaml__Legal.jsonl",
}
METRICS = ("relevance", "utilization", "completeness", "adherence")


def load_run(fname):
    """Load telemetry keyed on example_id. Rows with ``scores: null`` (judge
    skipped/failed, see src/telemetry.py) are dropped so downstream indexing
    into ``scores`` never hits a None."""
    path = TELEMETRY / fname
    if not path.exists():
        raise SystemExit(
            f"Telemetry not found: {path}\n"
            f"Run the config that produces '{fname}' first "
            f"(e.g. `python scripts/run_matrix.py` for the matching legal config), "
            f"then re-run this script."
        )
    by_id = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("scores") is None:
                continue
            by_id[d["example_id"]] = d
    return by_id


def to_float(s, metric):
    v = s[metric]
    return 1.0 if (metric == "adherence" and v is True) else (0.0 if v is False else float(v))


def rmse(xs, ys):
    n = len(xs)
    if n == 0:
        return float("nan")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(xs, ys)) / n)


def spearman(xs, ys):
    """Spearman correlation. Returns NaN if either series has zero variance."""
    n = len(xs)
    if n < 2:
        return float("nan")

    def ranks(vs):
        order = sorted(range(n), key=lambda i: vs[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vs[order[j + 1]] == vs[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    vy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / (vx * vy)


def main():
    # ----- load telemetry -----
    runs = {k: load_run(v) for k, v in CONFIGS.items()}
    common_ids = sorted(set.intersection(*[set(r.keys()) for r in runs.values()]))
    if not common_ids:
        raise SystemExit(
            "No common example_ids across R1/B1/B2 — nothing to compare. "
            "Check that all three telemetry files cover the same examples "
            "(same n/seed) and have non-null scores."
        )
    print(f"Common example_ids across R1/B1/B2: {len(common_ids)}")

    # ----- load RAGBench gold for the same 100 ids -----
    print("Loading RAGBench CUAD test split to fetch gold scores…")
    from src.data_loader import load_domain
    gold_pool = load_domain("Legal", split="test", n=None)
    gold_by_id = {ex["id"]: ex for ex in gold_pool}
    missing = [i for i in common_ids if i not in gold_by_id]
    if missing:
        print(f"WARNING: {len(missing)} ids missing from RAGBench gold (will skip them).")
    ids = [i for i in common_ids if i in gold_by_id]
    if not ids:
        raise SystemExit("No common ids matched RAGBench gold — cannot compute RMSE/ρ.")
    print(f"Joined on {len(ids)} ids.")

    # ----- per (config, metric) descriptive stats + RMSE vs gold + Spearman -----
    rows = []
    for cfg in ("R1", "B1", "B2"):
        for m in METRICS:
            ours = [to_float(runs[cfg][i]["scores"], m) for i in ids]
            gold = [to_float({m: gold_by_id[i][f"{m}_score"]}, m) for i in ids]
            mean = sum(ours) / len(ours)
            std = st.pstdev(ours) if len(ours) > 1 else float("nan")
            gold_mean = sum(gold) / len(gold)
            gold_std = st.pstdev(gold) if len(gold) > 1 else float("nan")
            err = rmse(ours, gold)
            rho = spearman(ours, gold) if m != "adherence" else float("nan")
            rows.append({
                "cfg": cfg, "metric": m,
                "our_mean": mean, "our_std": std,
                "gold_mean": gold_mean, "gold_std": gold_std,
                "rmse": err, "spearman": rho,
                "n": len(ours),
            })

    # ----- per-example cross-config std (the realised noise floor) -----
    cross_std = {m: [] for m in METRICS}
    for i in ids:
        for m in METRICS:
            vs = [to_float(runs[c][i]["scores"], m) for c in ("R1", "B1", "B2")]
            cross_std[m].append(st.pstdev(vs))

    # ----- print -----
    print()
    print(f"{'cfg':<4} {'metric':<13} {'our_mean':>9} {'our_std':>8}  {'gold_mean':>10} {'gold_std':>9}  {'RMSE':>7}  {'Spearman':>9}")
    print("-" * 88)
    for r in rows:
        rho_s = f"{r['spearman']:>9.3f}" if not math.isnan(r["spearman"]) else f"{'  n/a':>9}"
        print(f"{r['cfg']:<4} {r['metric']:<13} {r['our_mean']:>9.3f} {r['our_std']:>8.3f}  "
              f"{r['gold_mean']:>10.3f} {r['gold_std']:>9.3f}  {r['rmse']:>7.3f}  {rho_s}")

    print()
    print("Per-example cross-config std (realised noise floor between R1/B1/B2):")
    for m in METRICS:
        xs = cross_std[m]
        print(f"  {m:<13} mean={sum(xs)/len(xs):.3f}  median={st.median(xs):.3f}  max={max(xs):.3f}")

    # ----- write report -----
    out = ROOT / "docs" / "legal" / "DISPERSION_ANALYSIS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Dispersion & RMSE analysis — R1 / B1 / B2 on 100 Phase C examples\n")
    lines.append("Computed from stored telemetry (zero new API calls). Joined on `example_id`")
    lines.append("(RAGBench `id`), so the comparison is per-example, not seed-aggregated.\n")
    lines.append("## Glossary of the new statistics\n")
    lines.append("- **σ (standard deviation).** How spread out a series of numbers is around its")
    lines.append("  own mean. On TRACe metrics (0–1 scale), σ ≈ 0.4 means individual question")
    lines.append("  scores routinely deviate from the config's mean by ~0.4 points.")
    lines.append("- **RMSE (Root Mean Squared Error).** Pairs my per-example score with")
    lines.append("  RAGBench's gold per-example score on the same question ID, then takes")
    lines.append("  √(mean of squared differences). RMSE = 0 means perfect per-question agreement.")
    lines.append("- **Spearman ρ (rank correlation).** Ignores absolute values and asks \"do we")
    lines.append("  rank the easy and hard questions in the same order?\" Ranges −1 to +1.\n")
    lines.append("**Why this matters.** Means hide spread. RMSE here is *our per-example judge")
    lines.append("score vs RAGBench's published per-example gold score* — a true 1-to-1 paired")
    lines.append("series, not a proxy. A low RMSE on adherence (boolean 0/1) means our judge")
    lines.append("agrees with RAGBench on the same questions; a high RMSE on completeness")
    lines.append("(continuous) is partly mechanical (we score against retrieved subset, RAGBench")
    lines.append("scores against full doc) and partly disagreement.\n")

    lines.append("## Table — per-config descriptive stats + RMSE vs RAGBench gold\n")
    lines.append("| Config | Metric | Our mean | Our σ | Gold mean | Gold σ | RMSE | Spearman ρ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        rho = f"{r['spearman']:.3f}" if not math.isnan(r["spearman"]) else "n/a"
        lines.append(
            f"| {r['cfg']} | {r['metric']} | {r['our_mean']:.3f} | {r['our_std']:.3f} | "
            f"{r['gold_mean']:.3f} | {r['gold_std']:.3f} | {r['rmse']:.3f} | {rho} |"
        )
    lines.append("")
    lines.append("Notes:")
    lines.append("- σ is population std across the 100 examples; not a confidence interval.")
    lines.append("- RMSE is per-example, so a config can have RMSE > |our_mean − gold_mean| when")
    lines.append("  the per-example errors don't cancel.")
    lines.append("- Spearman ρ on adherence is omitted because gold adherence is boolean for most")
    lines.append("  examples and produces a degenerate rank vector.\n")

    lines.append("## Per-example cross-config dispersion (realised noise floor)\n")
    lines.append("For each example I computed the std across the three configs' scores. This is")
    lines.append("the *measured* per-question disagreement between R1, B1, B2 — the closest thing")
    lines.append("we have to an empirical noise floor.\n")
    lines.append("| Metric | mean σ across configs | median | max |")
    lines.append("|---|---:|---:|---:|")
    for m in METRICS:
        xs = cross_std[m]
        lines.append(f"| {m} | {sum(xs)/len(xs):.3f} | {st.median(xs):.3f} | {max(xs):.3f} |")
    lines.append("")
    lines.append("## How to read this\n")
    lines.append("- **Our σ vs Gold σ.** Tells me which metric is intrinsically spread out.")
    lines.append("  Completeness has high σ on both sides → CUAD answers genuinely vary by question type.")
    lines.append("- **RMSE.** Low RMSE = our judge tracks the gold judge per question. High RMSE on")
    lines.append("  retrieval-side metrics (relevance, utilization) is *expected* because our")
    lines.append("  denominator is the retrieved subset; RAGBench's is the full document.")
    lines.append("- **Spearman ρ.** Even when RMSE is structurally high, a positive ρ means we")
    lines.append("  rank questions in the same order as the gold judge — the *easy-hard* axis is")
    lines.append("  preserved even if absolute values differ.")
    lines.append("- **Cross-config σ.** This is the per-question noise floor across our three")
    lines.append("  Pareto winners. Where this is small, all three configs agree; where it's")
    lines.append("  large, the deployer's `top_n` choice matters.\n")
    out.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
