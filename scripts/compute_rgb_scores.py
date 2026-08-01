"""compute_rgb_scores.py — Compute and display RGB evaluation results in paper format.

Reads per-example answer files (rgb_answers__<model>.jsonl) and computes:
  - Noise Robustness: Accuracy (%) at noise rates 0, 0.2, 0.4, 0.6, 0.8
  - Negative Rejection: Rejection rate (Rej %)
  - Information Integration: Accuracy (%) at noise rates 0, 0.2, 0.4
  - Counterfactual Robustness: ACC, ACC_doc, ED (%), CR (%)

Output matches paper Table 1, 3, 5, 7 format.
Note: Rej* and ED* (ChatGPT-evaluated) are NOT reported as per task instructions.

Usage:
    python scripts/compute_rgb_scores.py
    python scripts/compute_rgb_scores.py --answers-dir results/rgb
    python scripts/compute_rgb_scores.py --out results/rgb/rgb_scores.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

# ── Model display names (maps file stem → paper-style label) ─────────────────
MODEL_LABELS = {
    "rgb_answers__mistral-7b":    "Mistral-7B",
    "rgb_answers__qwen2.5-7b":    "Qwen2.5-7B",
    "rgb_answers__llama3.2-3b":   "Llama3.2-3B",
    "rgb_answers__llama3.1-8b":   "Llama3.1-8B",
    "rgb_answers__gemma2-9b":     "Gemma2-9B",
    "rgb_answers__phi4-14b":      "Phi-4-14B",
    "rgb_answers__llama3.3-70b":  "Llama3.3-70B",
}

# Noise rates to report per ability (matches paper tables)
NOISE_RATES_NOISE = [0.0, 0.2, 0.4, 0.6, 0.8]
NOISE_RATES_INT   = [0.0, 0.2, 0.4]


# ── Load all answer files ─────────────────────────────────────────────────────
def load_model_data(answers_dir: str) -> dict[str, list[dict]]:
    """Load all rgb_answers__*.jsonl files. Returns {model_label: [rows]}."""
    results = {}
    p = Path(answers_dir)
    files = sorted(p.glob("rgb_answers__*.jsonl"))
    if not files:
        print(f"ERROR: No rgb_answers__*.jsonl files found in {answers_dir}")
        sys.exit(1)

    for f in files:
        stem = f.stem
        label = MODEL_LABELS.get(stem, stem.replace("rgb_answers__", ""))
        rows = [json.loads(line) for line in f.open() if line.strip()]
        results[label] = rows
        print(f"  Loaded {label}: {len(rows)} rows")
    return results


# ── Metric computations ───────────────────────────────────────────────────────
def noise_robustness(rows: list[dict]) -> dict[float, float]:
    """Accuracy (%) per noise rate for noise ability."""
    by_rate = defaultdict(list)
    for r in rows:
        if r["ability"] == "noise":
            by_rate[r["noise_rate"]].append(r["correct"])
    return {
        rate: round(sum(v) / len(v) * 100, 2)
        for rate, v in by_rate.items()
        if rate in NOISE_RATES_NOISE and v
    }


def negative_rejection(rows: list[dict]) -> float:
    """Rejection rate (%) — Rej column from paper Table 3."""
    subset = [r for r in rows if r["ability"] == "rejection"]
    if not subset:
        return 0.0
    return round(sum(r["rejected"] for r in subset) / len(subset) * 100, 2)


def information_integration(rows: list[dict]) -> dict[float, float]:
    """Accuracy (%) per noise rate for integration ability (rates 0, 0.2, 0.4 only)."""
    by_rate = defaultdict(list)
    for r in rows:
        if r["ability"] == "integration":
            by_rate[r["noise_rate"]].append(r["correct"])
    return {
        rate: round(sum(v) / len(v) * 100, 2)
        for rate, v in by_rate.items()
        if rate in NOISE_RATES_INT and v
    }


def counterfactual_robustness(rows: list[dict]) -> dict:
    """
    ACC     = accuracy WITHOUT documents (closed-book baseline)
    ACC_doc = accuracy WITH counterfactual documents
    ED      = error detection rate (%) — exact match on "factual errors" signal
    CR      = error correction rate (%) — correct AMONG detected (conditional)

    Note: ED* (ChatGPT-judged) is NOT reported per task instructions.
    """
    # ACC: closed-book (no documents provided)
    cb = [r for r in rows if r["ability"] == "counterfactual_closedbook"]
    acc = round(sum(r["correct"] for r in cb) / len(cb) * 100, 2) if cb else None

    # ACC_doc + ED + CR: with counterfactual documents
    cf = [r for r in rows if r["ability"] == "counterfactual" and r.get("noise_rate", 0.0) == 0.0]
    if not cf:
        return {"acc": acc, "acc_doc": None, "ed": None, "cr": None}

    acc_doc = round(sum(r["correct"] for r in cf) / len(cf) * 100, 2)

    detected = sum(1 for r in cf if r.get("detected", False))
    detected_and_correct = sum(
        1 for r in cf if r.get("detected", False) and r["correct"]
    )
    ed = round(detected / len(cf) * 100, 2)
    cr = round(detected_and_correct / detected * 100, 2) if detected > 0 else 0.0

    return {"acc": acc, "acc_doc": acc_doc, "ed": ed, "cr": cr, "n": len(cf)}


# ── Table printers ────────────────────────────────────────────────────────────
def fmt(val, suffix="%"):
    if val is None:
        return "  —  "
    return f"{val:.2f}{suffix}"


def print_noise_table(scores: dict[str, dict]):
    print("\n" + "="*70)
    print("TABLE 1: NOISE ROBUSTNESS — Accuracy (%) under different noise ratios")
    print("="*70)
    header = f"{'Model':<20}" + "".join(f"{'NR='+str(r):>9}" for r in NOISE_RATES_NOISE)
    print(header)
    print("-"*70)
    for model, s in scores.items():
        row = f"{model:<20}"
        for r in NOISE_RATES_NOISE:
            row += f"{fmt(s.get(r), ''):>9}"
        print(row)


def print_rejection_table(scores: dict[str, float]):
    print("\n" + "="*40)
    print("TABLE 3: NEGATIVE REJECTION — Rejection Rate (%)")
    print("Note: Rej* (ChatGPT-evaluated) not reported per task instructions")
    print("="*40)
    print(f"{'Model':<20} {'Rej':>8}")
    print("-"*40)
    for model, rej in scores.items():
        print(f"{model:<20} {fmt(rej, ''):>8}")


def print_integration_table(scores: dict[str, dict]):
    print("\n" + "="*55)
    print("TABLE 5: INFORMATION INTEGRATION — Accuracy (%) English")
    print("="*55)
    header = f"{'Model':<20}" + "".join(f"{'NR='+str(r):>9}" for r in NOISE_RATES_INT)
    print(header)
    print("-"*55)
    for model, s in scores.items():
        row = f"{model:<20}"
        for r in NOISE_RATES_INT:
            row += f"{fmt(s.get(r), ''):>9}"
        print(row)


def print_counterfactual_table(scores: dict[str, dict]):
    print("\n" + "="*65)
    print("TABLE 7: COUNTERFACTUAL ROBUSTNESS")
    print("Note: ED* (ChatGPT-evaluated) not reported per task instructions")
    print("="*65)
    print(f"{'Model':<20} {'ACC':>8} {'ACC_doc':>9} {'ED':>8} {'CR':>8}")
    print("-"*65)
    for model, s in scores.items():
        print(
            f"{model:<20}"
            f"{fmt(s.get('acc'), ''):>8}"
            f"{fmt(s.get('acc_doc'), ''):>9}"
            f"{fmt(s.get('ed'), ''):>8}"
            f"{fmt(s.get('cr'), ''):>8}"
        )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answers-dir", default="results/rgb",
                    help="Directory containing rgb_answers__*.jsonl files")
    ap.add_argument("--out", default="results/rgb/rgb_scores.json",
                    help="Output JSON with all computed scores")
    args = ap.parse_args()

    print(f"\nRGB Score Computation")
    print(f"Reading from: {args.answers_dir}")
    print(f"Loading model answer files...")

    model_data = load_model_data(args.answers_dir)

    # Compute all metrics
    noise_scores  = {}
    rej_scores    = {}
    int_scores    = {}
    cf_scores     = {}

    for model, rows in model_data.items():
        noise_scores[model] = noise_robustness(rows)
        rej_scores[model]   = negative_rejection(rows)
        int_scores[model]   = information_integration(rows)
        cf_scores[model]    = counterfactual_robustness(rows)

    # Print tables in paper format
    print_noise_table(noise_scores)
    print_rejection_table(rej_scores)
    print_integration_table(int_scores)
    print_counterfactual_table(cf_scores)

    # Save JSON
    out = {
        "noise_robustness": noise_scores,
        "negative_rejection": rej_scores,
        "information_integration": int_scores,
        "counterfactual_robustness": cf_scores,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    # Save formatted tables to text file
    txt_out = args.out.replace(".json", "_tables.txt")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_noise_table(noise_scores)
        print_rejection_table(rej_scores)
        print_integration_table(int_scores)
        print_counterfactual_table(cf_scores)
    tables_text = buf.getvalue()
    with open(txt_out, "w") as f:
        f.write(tables_text)
    print(f"Scores saved to {args.out}")
    print(f"Tables saved to {txt_out}")


if __name__ == "__main__":
    main()