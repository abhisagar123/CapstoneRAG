"""finance_judge_cross_check.py — Reviewer-concern #2 mitigation.

The Finance Phase C runs paired generator + judge as **the same** model
(llama-3.3-70b-versatile). The mentor flag: same-family self-preference inflates
the scores. This script runs F-CB on N=15 Finance examples ONCE (single
generation pass), then judges every (Q, A, retrieved-context) tuple TWICE:

  A. our locked judge  : llama-3.3-70b-versatile (same family as generator)
  B. cross judge       : openai/gpt-oss-120b (different family, larger)

Writes docs/finance/FINANCE_JUDGE_CROSS_CHECK.md with per-example deltas
+ aggregate means, and prints the headline delta table. Budget guarded.

Run:
    GROQ_API_KEY=$(cat /Users/suryateja.padala/Documents/RAG\\ iiith/project-paper/groq/apikey.secret) \\
    .venv/bin/python scripts/finance_judge_cross_check.py
"""

import json
import os
import statistics as st
import sys
from pathlib import Path

ROOT = Path("/Users/suryateja.padala/Documents/RAG iiith/project-paper/CapstoneRAG")
sys.path.insert(0, str(ROOT))

N = 15
CONFIG = ROOT / "configs" / "finance_phaseC_FB.yaml"
GEN_MODEL = "llama-3.3-70b-versatile"
JUDGES = {
    "llama-3.3-70b": "llama-3.3-70b-versatile",   # same family as generator
    "gpt-oss-120b":  "openai/gpt-oss-120b",       # different family, larger
}
METRICS = ("relevance", "utilization", "completeness", "adherence")


def to_float(v):
    if v is True:
        return 1.0
    if v is False:
        return 0.0
    return float(v)


def main():
    if not os.getenv("GROQ_API_KEY"):
        key_path = Path("/Users/suryateja.padala/Documents/RAG iiith/project-paper/groq/apikey.secret")
        if key_path.exists():
            os.environ["GROQ_API_KEY"] = key_path.read_text().strip()
        else:
            raise SystemExit("Set GROQ_API_KEY (env or /groq/apikey.secret)")

    # Lazy imports so registry side-effects happen with the key in env.
    import src  # noqa: F401
    from src.chunking import load_chunkers
    from src.embeddings import load_embedders
    from src.generation import load_generators
    from src.reranking import load_rerankers
    from src.summarization import load_summarizers
    from src.judge import load_judges
    from src.pipeline import build_pipeline
    from src.segmentation import OutputSegmenter, RegexSplitter
    from src.judge.base import scores_from_label
    from src.data_loader import load_domain
    from src.registry import build

    load_chunkers(); load_embedders(); load_generators(); load_rerankers()
    load_summarizers(); load_judges()

    import yaml
    raw = yaml.safe_load(CONFIG.read_text())
    raw["generator"] = {"type": "groq", "model": GEN_MODEL, "max_new_tokens": 256}
    from src.config import from_dict
    cfg = from_dict(raw)

    print(f"Loading {N} Finance test examples…")
    examples = load_domain("Finance", split="test", n=N, seed=42)
    print(f"Loaded {len(examples)} examples.")

    pipe = build_pipeline(cfg)
    seg = OutputSegmenter(RegexSplitter())

    judges = {name: build("judge", "groq", {"model": mid, "requests_per_minute": 25.0})
              for name, mid in JUDGES.items()}

    results = []
    for i, ex in enumerate(examples):
        print(f"\n[{i+1}/{N}] {ex['id']}  {ex['question'][:80]}", flush=True)
        # Index THIS example's docs (per_example mode) and answer.
        pipe.reset_index()
        pipe.index_documents(ex["documents"])
        out = pipe.answer(ex["question"])
        # Same keying as runner._score_one: per-chunk texts, not the joined context blob.
        context_texts = [rc.chunk.text for rc in out["sources"]]
        keyed = seg.segment(context_texts, out["answer"])

        per_judge = {}
        for name, judge in judges.items():
            try:
                label = judge.label(ex["question"], keyed)
                per_judge[name] = scores_from_label(keyed, label)
            except Exception as e:
                print(f"  judge {name} failed: {e}", flush=True)
                per_judge[name] = None
        results.append({"id": ex["id"], "question": ex["question"], "scores": per_judge})

        # Quick checkpoint dump so a crash mid-run keeps partial data
        (ROOT / "results" / "telemetry" / "legal" / "finance_judge_cross_check.partial.json"
         ).write_text(json.dumps(results, indent=2))

    # ── aggregate ─────────────────────────────────────────────────────────────
    aggregates = {}
    for name in JUDGES:
        agg = {}
        for m in METRICS:
            vals = [to_float(r["scores"][name][m]) for r in results
                    if r["scores"].get(name) is not None]
            agg[m] = {"mean": sum(vals)/len(vals) if vals else float("nan"),
                      "std": st.pstdev(vals) if len(vals) > 1 else float("nan"),
                      "n": len(vals)}
        aggregates[name] = agg

    # Per-example pairwise deltas (only on examples where BOTH judges succeeded)
    paired = [r for r in results
              if all(r["scores"].get(name) is not None for name in JUDGES)]
    deltas = {m: [] for m in METRICS}
    for r in paired:
        for m in METRICS:
            a = to_float(r["scores"]["llama-3.3-70b"][m])
            b = to_float(r["scores"]["gpt-oss-120b"][m])
            deltas[m].append(a - b)
    delta_stats = {m: {
        "mean": sum(xs)/len(xs) if xs else float("nan"),
        "abs_mean": sum(abs(x) for x in xs)/len(xs) if xs else float("nan"),
        "std": st.pstdev(xs) if len(xs) > 1 else float("nan"),
        "n": len(xs),
    } for m, xs in deltas.items()}

    # ── print ─────────────────────────────────────────────────────────────────
    print("\n=== Aggregate means (N up to {}, paired N={}) ===".format(N, len(paired)))
    print(f"{'metric':<14} {'llama-70b':>11} {'gpt-oss-120b':>13} "
          f"{'Δ (llama−gpt)':>15} {'|Δ| mean':>10}")
    for m in METRICS:
        a = aggregates["llama-3.3-70b"][m]["mean"]
        b = aggregates["gpt-oss-120b"][m]["mean"]
        d = delta_stats[m]
        print(f"{m:<14} {a:>11.3f} {b:>13.3f} "
              f"{d['mean']:>+15.3f} {d['abs_mean']:>10.3f}")

    # ── write report ──────────────────────────────────────────────────────────
    out_md = ROOT / "docs" / "finance" / "FINANCE_JUDGE_CROSS_CHECK.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Finance F-CB judge cross-check — self-bias test\n")
    lines.append(f"**N={N} Finance test examples, seed=42, per_example corpus mode.**")
    lines.append(f"Generator: `{GEN_MODEL}` (the model used in Phase C).\n")
    lines.append("Re-judges every (Q, A, retrieved-context) tuple under two judges to")
    lines.append("test the mentor's concern that paired generator+judge inflates scores")
    lines.append("via family self-preference:\n")
    lines.append(f"- **{list(JUDGES)[0]}** (`{JUDGES['llama-3.3-70b']}`) — same family as generator.")
    lines.append(f"- **{list(JUDGES)[1]}** (`{JUDGES['gpt-oss-120b']}`) — different family (OpenAI open-weights), 120B params.\n")
    lines.append(f"Generation is run ONCE; the same (answer, context) pair is judged twice.")
    lines.append(f"Paired examples (both judges succeeded): **N={len(paired)}**.\n")

    lines.append("## Headline — aggregate means per judge\n")
    lines.append("| Metric | llama-3.3-70b mean | gpt-oss-120b mean | Δ (same − cross) | |Δ| mean | Verdict |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for m in METRICS:
        a = aggregates["llama-3.3-70b"][m]["mean"]
        b = aggregates["gpt-oss-120b"][m]["mean"]
        d = delta_stats[m]
        # Flag inflation if same-family mean > cross by more than 0.05 (~1σ on most metrics).
        if abs(d["mean"]) < 0.05:
            verdict = "no inflation — within noise"
        elif d["mean"] > 0:
            verdict = "**same-family judge scores HIGHER** — self-preference signal"
        else:
            verdict = "same-family judge scores LOWER (unusual)"
        lines.append(f"| {m} | {a:.3f} | {b:.3f} | {d['mean']:+.3f} | {d['abs_mean']:.3f} | {verdict} |")
    lines.append("")
    lines.append("## Per-example deltas (paired)\n")
    lines.append("| example_id | rel Δ | util Δ | compl Δ | adh Δ |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in paired:
        row = [f"`{r['id']}`"]
        for m in METRICS:
            a = to_float(r["scores"]["llama-3.3-70b"][m])
            b = to_float(r["scores"]["gpt-oss-120b"][m])
            row.append(f"{a-b:+.2f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## How to read this\n")
    lines.append("- **Δ (same − cross)** = our reported judge's score minus the cross-family judge's score per example, averaged.")
    lines.append("- A consistent positive Δ across metrics indicates self-preference inflation; a small or signed-mixed Δ indicates the original numbers are robust to judge choice.")
    lines.append("- Adherence is binary; the |Δ| column shows the per-example flip rate (0 = perfect agreement, 1 = always disagree).\n")

    out_md.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_md}")

    # Persist the full per-example record for re-analysis without re-running.
    (ROOT / "results" / "telemetry" / "legal" / "finance_judge_cross_check.json"
     ).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
