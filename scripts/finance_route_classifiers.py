"""finance_route_classifiers.py — Heuristic + LLM routers for the Finance Pareto front.

Finance-domain twin of scripts/route_classifiers.py. The structure is
identical; only the heuristic regex patterns and the LLM-router prompt are
re-tuned for FinQA/TatQA-style numerical-reasoning questions.

Run AFTER Phase C completes. Edit CONFIGS to point at the actual Phase C
telemetry JSONL filenames, then:

    .venv/bin/python scripts/finance_route_classifiers.py --mode both

Writes docs/finance/FINANCE_ROUTER_ANALYSIS.md. Re-uses stored telemetry
(zero new generator / judge Groq calls); the LLM router itself is one
single Groq 70B call per question (~$0.001/question at the current rate).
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

# Finance telemetry lives in results/telemetry/legal/<config>.yaml__Finance.jsonl
# (the per-domain split is a known quirk in src/telemetry.py — fix is to
# parameterise DEFAULT_TELEMETRY_DIR; for now the path is hard-coded everywhere).
TELEMETRY = ROOT / "results" / "telemetry" / "legal"

# Fill these with the Phase C config filenames once Phase C results are locked.
# Convention:
#   FA1 → SAC + dense + grounded_complete + top_n=10 (Phase A anchor, Legal-stack port)
#   FA2 → SAC + dense + numeric_cot       + top_n=10 (CoT lever winner)
#   B?  → Phase B perturbation that joined the Pareto front
CONFIGS = {
    "FA1": "finance_phaseC_F1.yaml__Finance.jsonl",
    "FA2": "finance_phaseC_F2.yaml__Finance.jsonl",
    "FB":  "finance_phaseC_FB.yaml__Finance.jsonl",   # winning Phase B perturbation
}

# ---------------------------------------------------------------------------
# Heuristic router — Finance-specific patterns
# ---------------------------------------------------------------------------
#
# The Finance Pareto distinguishes three behavioural modes:
#   - NUMERIC (FA2): the question asks for a calculation — percentage change,
#     ratio, difference, count of years, total etc. The numeric_cot prompt
#     scaffold lifts adherence here.
#   - LOOKUP (FB):   the question asks for ONE specific number or named field
#     ("what was X in 2019?", "what is the carrying value of Y?"). Tighter
#     top_n (3-5) reduces distractor noise.
#   - BROAD (FA1):   the question asks for a multi-line summary, a trend, a
#     comparison across many rows. SAC+grounded_complete with top_n=10 keeps
#     completeness high.
#
# Order matters: NUMERIC checked first (most specific triggers), then LOOKUP
# (specific entity/year patterns), else BROAD.

NUMERIC_PATTERNS = re.compile(
    r"\b("
    r"percent(?:age)?\s+(?:change|increase|decrease|growth|difference)|"
    r"how (?:many|much) (?:more|less|years|quarters|periods)|"
    r"ratio|growth rate|average|mean|median|sum|total of|difference between|"
    r"net change|year[- ]over[- ]year|yoy|compound annual growth|cagr|"
    r"what (?:is|was) the .* (?:change|increase|decrease|growth|difference)|"
    r"how much (?:did|does|has) .* (?:increase|decrease|grow|change)|"
    r"calculat\w*|comput\w*"  # calculate/calculated/calculation, compute/computed/computation
    r")\b",
    re.IGNORECASE,
)

LOOKUP_PATTERNS = re.compile(
    r"\b("
    r"what (?:is|was|were) the [\w \-]{0,40}\s+(?:in|for|during|of|as of)\s+\d{4}|"
    r"what (?:is|was) the (?:carrying value|book value|fair value|face value|"
    r"net amount|gross amount|total|balance|cost|expense|revenue|income)\s+of|"
    r"as of (?:december|march|june|september|january|\d{1,2}/\d{1,2}/)|"
    r"on (?:december|march|june|september|january|\d{1,2}/\d{1,2}/)\s+\d{1,2}|"
    r"what (?:is|was) the (?:effective|expir|signing|renewal) date"
    r")\b",
    re.IGNORECASE,
)


def heuristic_route(question: str) -> str:
    if NUMERIC_PATTERNS.search(question):
        return "FA2"
    if LOOKUP_PATTERNS.search(question):
        return "FB"
    return "FA1"


# ---------------------------------------------------------------------------
# LLM router (Groq 70B, single call per question)
# ---------------------------------------------------------------------------

LLM_ROUTER_PROMPT = """You route financial-document questions to one of three RAG modes.

NUMERIC   — answer requires a calculation (percentage change, ratio, sum, growth, etc.). The pipeline uses a chain-of-thought prompt and retrieves 10 chunks. Best when the question asks "how much did X change", "what is the ratio of X to Y", "what was the percent increase".
LOOKUP    — answer is a single named number or value pulled from the context ("what was revenue in 2019?", "what is the carrying value of asset X as of December 31?"). The pipeline retrieves a tight 5 chunks to suppress hard-negative distractors.
BROAD     — question asks for a multi-row summary, a trend over many periods, or a comparative description. The pipeline retrieves 10 chunks with a grounded-completeness prompt.

Question: {q}

Reply with exactly one word: NUMERIC, LOOKUP, or BROAD."""

LABEL_TO_CONFIG = {"NUMERIC": "FA2", "LOOKUP": "FB", "BROAD": "FA1"}


def llm_route(question: str, generator) -> tuple[str, str]:
    raw = generator.generate(LLM_ROUTER_PROMPT.format(q=question)).strip().upper()
    for label, cfg in LABEL_TO_CONFIG.items():
        if label in raw:
            return cfg, raw
    return "FA1", raw  # fallback when the model says something unexpected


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
            f"Run Phase C to produce '{fname}' first, then re-run this script."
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
    ap.add_argument("--out", default=str(ROOT / "docs" / "finance" / "FINANCE_ROUTER_ANALYSIS.md"))
    args = ap.parse_args()

    # GroqGenerator reads GROQ_API_KEY from the environment and raises a clear
    # "export it" error if unset — so no key handling is needed here (and no
    # personal secret path is committed to this public repo).

    runs = {k: load_run(v) for k, v in CONFIGS.items()}
    common = sorted(set.intersection(*[set(r.keys()) for r in runs.values()]))
    if not common:
        raise SystemExit(
            "No common example_ids across the configs — nothing to route. "
            "Check that all Phase C telemetry files cover the same examples "
            "(same n/seed) and have non-null scores."
        )
    print(f"Replaying on {len(common)} common Phase C examples.")

    oracle, margins = oracle_argmax(runs, common)
    print(f"Oracle margins: median={st.median(margins):.4f}, "
          f"≥0.05 (signal queries) = {sum(1 for m in margins if m >= 0.05)}/{len(common)}")

    # Heuristic
    heur_routes = {}
    for i in common:
        q = runs[next(iter(CONFIGS))][i]["question"]
        heur_routes[i] = heuristic_route(q)
    heur = aggregate(heur_routes, runs, common)
    heur_agreement = sum(1 for i in common if heur_routes[i] == oracle[i]) / len(common)
    heur_signal_agreement = sum(
        1 for (i, m) in zip(common, margins)
        if m >= 0.05 and heur_routes[i] == oracle[i]
    ) / max(1, sum(1 for m in margins if m >= 0.05))

    # LLM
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
            q = runs[next(iter(CONFIGS))][i]["question"]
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

    def single(cfg):
        return aggregate({i: cfg for i in common}, runs, common)

    singles = {c: single(c) for c in CONFIGS}
    oracle_agg = aggregate(oracle, runs, common)

    def row(name, m, agree=None, signal_agree=None):
        d = m["dist"]
        dist_str = "  ".join(f"{k}={d.get(k,0):>3}" for k in CONFIGS)
        agree_str = f"  agree={agree*100:>5.1f}%" if agree is not None else ""
        sig_str = f"  signal={signal_agree*100:>5.1f}%" if signal_agree is not None else ""
        print(f"  {name:<28}  rel={m['rel']:.3f}  util={m['util']:.3f}  "
              f"compl={m['compl']:.3f}  adh={m['adh']:.3f}    {dist_str}{agree_str}{sig_str}")

    print()
    print("=" * 110)
    print("FINANCE ROUTER RESULTS")
    print("=" * 110)
    for c in CONFIGS:
        row(f"{c} alone", singles[c])
    row("Heuristic router", heur, heur_agreement, heur_signal_agreement)
    if llm:
        row("LLM router (Groq 70B)", llm, llm_agreement, llm_signal_agreement)
    row("Oracle (argmax composite)", oracle_agg)
    if llm_cost_start is not None:
        print(f"\nLLM router spend: ${llm_cost_end - llm_cost_start:.4f}  "
              f"(cumulative ${llm_cost_end:.4f})")

    # Write report
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Finance Router Analysis — Heuristic and LLM classifiers over the Finance Pareto front\n")
    lines.append(f"Replay set: {len(common)} common Phase C examples (seed=42, FinQA + TatQA pooled).\n")
    lines.append(f"Oracle margins: median={st.median(margins):.4f}, "
                 f"signal queries (margin ≥ 0.05) = "
                 f"{sum(1 for m in margins if m >= 0.05)}/{len(common)}.\n\n")
    lines.append("## Summary table\n")
    cfg_cols = " | ".join(CONFIGS.keys())
    lines.append(f"| Policy | rel | util | compl | adh | {cfg_cols} | Agree | Signal-agree |")
    lines.append("|---|---:|---:|---:|---:|" + "---:|" * len(CONFIGS) + "---:|---:|")

    def md_row(name, m, agree=None, sig=None):
        d = m["dist"]
        a = f"{agree*100:.1f}%" if agree is not None else "—"
        s = f"{sig*100:.1f}%" if sig is not None else "—"
        cell_dist = " | ".join(str(d.get(k, 0)) for k in CONFIGS)
        return (f"| {name} | {m['rel']:.3f} | {m['util']:.3f} | {m['compl']:.3f} | "
                f"{m['adh']:.3f} | {cell_dist} | {a} | {s} |")

    for c in CONFIGS:
        lines.append(md_row(f"{c} alone", singles[c]))
    lines.append(md_row("Heuristic router", heur, heur_agreement, heur_signal_agreement))
    if llm:
        lines.append(md_row("LLM router (Groq 70B)", llm, llm_agreement, llm_signal_agreement))
    lines.append(md_row("Oracle (argmax composite)", oracle_agg))
    lines.append("")

    if llm_cost_start is not None:
        lines.append(f"**LLM router cost on this replay:** "
                     f"${llm_cost_end - llm_cost_start:.4f} "
                     f"(cumulative ${llm_cost_end:.4f}).\n")

    lines.append("## Heuristic rules (verbatim)\n")
    lines.append("```python")
    lines.append("# Order: NUMERIC first, then LOOKUP, else BROAD.")
    lines.append("NUMERIC_PATTERNS = " + repr(NUMERIC_PATTERNS.pattern))
    lines.append("LOOKUP_PATTERNS  = " + repr(LOOKUP_PATTERNS.pattern))
    lines.append("else: BROAD")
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
