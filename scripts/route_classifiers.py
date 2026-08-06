"""route_classifiers.py — Heuristic and LLM routers for the Legal Pareto front.

Given the three Pareto configs (R1, B1, B2) we already have per-example TRACe
scores for, this script:

  1. Defines a HEURISTIC router (regex rules on the question).
  2. Defines an LLM router (single Groq 70B call per question).
  3. Replays both routers on the 100 common Phase C examples.
  4. Computes the achieved TRACe metrics by indexing into the per-config scores.
  5. Prints the comparison and writes docs/legal/ROUTER_ANALYSIS.md.

No pipeline re-runs — we only spend tokens for the LLM router.
"""

import argparse
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TELEMETRY = ROOT / "results" / "telemetry" / "legal"
CONFIGS = {
    "R1": "legal_sac_dense.yaml__Legal.jsonl",
    "B1": "legal_phaseB_topn5.yaml__Legal.jsonl",
    "B2": "legal_phaseB_topn15.yaml__Legal.jsonl",
}

# ---------------------------------------------------------------------------
# Heuristic router
# ---------------------------------------------------------------------------
#
# Order matters: B2 (multi-clause/listing) checked first because its triggers
# are the most specific. B1 next for single-clause factual lookups. Else R1.

B2_PATTERNS = re.compile(
    r"\b(list|all|every|each|summari[sz]e|describe|enumerate|"
    r"overview|outline|what kinds|what types|which provisions|"
    r"what are the (?:obligations|terms|conditions|rights|restrictions)|"
    r"all (?:obligations|terms|conditions|rights|restrictions))\b",
    re.IGNORECASE,
)

B1_PATTERNS = re.compile(
    r"\b(what is the (?!parts?)|what does .* mean|who is the|"
    r"when does|when is|on what date|define[ds]?|"
    r"expiration date|effective date|governing law|jurisdiction|"
    r"term length|notice period|payment due|payment date|"
    r"renewal date|termination date|signing date)\b",
    re.IGNORECASE,
)


def heuristic_route(question: str) -> str:
    if B2_PATTERNS.search(question):
        return "B2"
    if B1_PATTERNS.search(question):
        return "B1"
    return "R1"


# ---------------------------------------------------------------------------
# LLM router (Groq 70B, single call)
# ---------------------------------------------------------------------------

LLM_ROUTER_PROMPT = """You route legal-contract questions to one of three retrieval modes.

PRECISION  — answer is a single specific clause or named term. The pipeline retrieves 5 chunks. Best when over-retrieval would add noise.
BALANCED   — typical mixed question; the pipeline retrieves 10 chunks.
COMPLETE   — question asks for a list, summary, or coverage across multiple clauses. The pipeline retrieves 15 chunks.

Question: {q}

Reply with exactly one word: PRECISION, BALANCED, or COMPLETE."""

LABEL_TO_CONFIG = {"PRECISION": "B1", "BALANCED": "R1", "COMPLETE": "B2"}


def llm_route(question: str, generator) -> tuple[str, str]:
    """Returns (config, raw_label)."""
    raw = generator.generate(LLM_ROUTER_PROMPT.format(q=question)).strip().upper()
    for label, cfg in LABEL_TO_CONFIG.items():
        if label in raw:
            return cfg, raw
    return "R1", raw  # fallback when the model says something weird


# ---------------------------------------------------------------------------
# Telemetry loaders + metric helpers
# ---------------------------------------------------------------------------

def load_run(fname: str) -> dict[str, dict]:
    """Key on the stable RAGBench ``example_id`` (not positional example_index),
    so routers score each question against the SAME question's stored scores
    even if two runs used a different n/seed. Rows with ``scores: null`` (judge
    skipped/failed) are dropped."""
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


def score_vec(rec):
    s = rec["scores"]
    return (s["relevance"], s["utilization"], s["completeness"],
            1.0 if s["adherence"] else 0.0)


def mean(xs): return sum(xs) / len(xs) if xs else 0.0


def aggregate(routes, runs, common):
    """routes: {idx: 'R1'|'B1'|'B2'}; returns means + routing distribution."""
    vs = [score_vec(runs[routes[i]][i]) for i in common]
    return {
        "rel": mean([v[0] for v in vs]),
        "util": mean([v[1] for v in vs]),
        "compl": mean([v[2] for v in vs]),
        "adh": mean([v[3] for v in vs]),
        "dist": Counter(routes[i] for i in common),
    }


def composite(v): return sum(v) / 4.0


def oracle_argmax(runs, common):
    chosen = {}
    margins = []
    for i in common:
        scored = {c: composite(score_vec(runs[c][i])) for c in CONFIGS}
        ranked = sorted(scored.items(), key=lambda kv: -kv[1])
        chosen[i] = ranked[0][0]
        margins.append(ranked[0][1] - ranked[1][1])
    return chosen, margins


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["heuristic", "llm", "both"], default="both")
    ap.add_argument("--llm-model", default="llama-3.3-70b-versatile")
    ap.add_argument("--out", default=str(ROOT / "docs" / "legal" / "ROUTER_ANALYSIS.md"))
    args = ap.parse_args()

    # GroqGenerator reads GROQ_API_KEY from the environment and raises a clear
    # "export it" error if unset — so no key handling is needed here (and no
    # personal secret path is committed to this public repo).

    runs = {k: load_run(v) for k, v in CONFIGS.items()}
    common = sorted(set.intersection(*[set(r.keys()) for r in runs.values()]))
    if not common:
        raise SystemExit(
            "No common example_ids across the configs — nothing to route. "
            "Check that all three telemetry files cover the same examples "
            "(same n/seed) and have non-null scores."
        )
    print(f"Replaying on {len(common)} common Phase C examples.")

    # Oracle reference
    oracle, margins = oracle_argmax(runs, common)
    print(f"Oracle margins: median={st.median(margins):.4f}, "
          f"≥0.05 (signal queries) = {sum(1 for m in margins if m >= 0.05)}/{len(common)}")

    # ---------------- Heuristic ----------------
    heur_routes = {}
    for i in common:
        q = runs["R1"][i]["question"]
        heur_routes[i] = heuristic_route(q)
    heur = aggregate(heur_routes, runs, common)
    heur_agreement = sum(1 for i in common if heur_routes[i] == oracle[i]) / len(common)
    heur_signal_agreement = sum(
        1 for (i, m) in zip(common, margins)
        if m >= 0.05 and heur_routes[i] == oracle[i]
    ) / max(1, sum(1 for m in margins if m >= 0.05))

    # ---------------- LLM ----------------
    llm_routes = {}
    llm_raw = {}
    llm_cost_start = llm_cost_end = None
    if args.mode in ("llm", "both"):
        from src.generation.groq_generator import GroqGenerator
        from src import cost_tracker
        gen = GroqGenerator(model=args.llm_model, max_new_tokens=8, temperature=0.0)
        llm_cost_start = cost_tracker.current_total()
        print(f"Running LLM router on {len(common)} questions with {args.llm_model}…")
        for n, i in enumerate(common, 1):
            q = runs["R1"][i]["question"]
            cfg, raw = llm_route(q, gen)
            llm_routes[i] = cfg
            llm_raw[i] = raw
            if n % 20 == 0:
                print(f"  {n}/{len(common)}  (last raw={raw!r})")
        llm_cost_end = cost_tracker.current_total()

    llm = aggregate(llm_routes, runs, common) if llm_routes else None
    if llm_routes:
        llm_agreement = sum(1 for i in common if llm_routes[i] == oracle[i]) / len(common)
        llm_signal_agreement = sum(
            1 for (i, m) in zip(common, margins)
            if m >= 0.05 and llm_routes[i] == oracle[i]
        ) / max(1, sum(1 for m in margins if m >= 0.05))

    # Baselines
    def single(cfg):
        return aggregate({i: cfg for i in common}, runs, common)

    R1, B1, B2 = single("R1"), single("B1"), single("B2")
    oracle_agg = aggregate(oracle, runs, common)

    # ---------------- Print summary ----------------
    def row(name, m, agree=None, signal_agree=None):
        d = m["dist"]
        dist_str = f"R1={d.get('R1',0):>3}, B1={d.get('B1',0):>3}, B2={d.get('B2',0):>3}"
        agree_str = f"  agree={agree*100:>5.1f}%" if agree is not None else ""
        sig_str = f"  signal={signal_agree*100:>5.1f}%" if signal_agree is not None else ""
        print(f"  {name:<24}  rel={m['rel']:.3f}  util={m['util']:.3f}  "
              f"compl={m['compl']:.3f}  adh={m['adh']:.3f}    {dist_str}{agree_str}{sig_str}")

    print()
    print("=" * 100)
    print("ROUTER RESULTS")
    print("=" * 100)
    row("R1 alone (default)", R1)
    row("B1 alone (precision)", B1)
    row("B2 alone (completeness)", B2)
    row("Heuristic router", heur, heur_agreement, heur_signal_agreement)
    if llm:
        row("LLM router (Groq 70B)", llm, llm_agreement, llm_signal_agreement)
    row("Oracle (argmax composite)", oracle_agg)
    if llm_cost_start is not None:
        print(f"\nLLM router spend: ${llm_cost_end - llm_cost_start:.4f}  "
              f"(cumulative ${llm_cost_end:.4f})")

    # ---------------- Write report ----------------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# Router Analysis — Heuristic and LLM classifiers over R1 / B1 / B2\n")
    lines.append(f"Replay set: 100 Phase C common examples (seed=42).\n")
    lines.append(f"Oracle margins: median={st.median(margins):.4f}, "
                 f"signal queries (margin ≥ 0.05) = "
                 f"{sum(1 for m in margins if m >= 0.05)}/{len(common)}.\n\n")

    lines.append("## Summary table\n")
    lines.append("| Policy | rel | util | compl | adh | R1 | B1 | B2 | Agree | Signal-agree |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    def md_row(name, m, agree=None, sig=None):
        d = m["dist"]
        a = f"{agree*100:.1f}%" if agree is not None else "—"
        s = f"{sig*100:.1f}%" if sig is not None else "—"
        return (f"| {name} | {m['rel']:.3f} | {m['util']:.3f} | {m['compl']:.3f} | "
                f"{m['adh']:.3f} | {d.get('R1',0)} | {d.get('B1',0)} | {d.get('B2',0)} | "
                f"{a} | {s} |")
    lines.append(md_row("R1 alone (default)", R1))
    lines.append(md_row("B1 alone (precision)", B1))
    lines.append(md_row("B2 alone (completeness)", B2))
    lines.append(md_row("Heuristic router", heur, heur_agreement, heur_signal_agreement))
    if llm:
        lines.append(md_row("LLM router (Groq 70B)", llm, llm_agreement, llm_signal_agreement))
    lines.append(md_row("Oracle (argmax composite)", oracle_agg))
    lines.append("")

    if llm_cost_start is not None:
        lines.append(f"**LLM router cost on this 100-example replay:** "
                     f"${llm_cost_end - llm_cost_start:.4f} (cumulative ${llm_cost_end:.4f}).\n")

    lines.append("## Heuristic rules (verbatim)\n")
    lines.append("```python")
    lines.append("# Order matters: first matching bucket wins.")
    lines.append("B2_PATTERNS = " + repr(B2_PATTERNS.pattern))
    lines.append("B1_PATTERNS = " + repr(B1_PATTERNS.pattern))
    lines.append("else: R1")
    lines.append("```\n")

    lines.append("## LLM router prompt (verbatim)\n")
    lines.append("```")
    lines.append(LLM_ROUTER_PROMPT.strip())
    lines.append("```\n")

    if llm:
        lines.append("## LLM raw-label distribution\n")
        raw_counter = Counter(llm_raw.values())
        lines.append("| Raw label | Count |\n|---|---:|")
        for lab, c in raw_counter.most_common():
            lines.append(f"| `{lab}` | {c} |")

    out.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
