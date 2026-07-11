"""Phase 2 of the two-phase 70B experiment: SCORE a persisted answer store with ONE judge.

WHY THIS EXISTS (read generate_answers.py first): A1 grades ONE set of 70B answers with TWO
judges (local 8B + Groq gpt-oss-120b) to cross-check without self-preference. Generation
already happened ONCE (generate_answers.py wrote a full answer store). This script reads that
store and scores it with a SINGLE judge, writing a matrix CSV row per (config, domain) in the
IDENTICAL schema run_named_matrix uses — so the 70B rows drop straight into the comparison
tables beside the 3B/8B rows.

Run it ONCE PER JUDGE, into a SEPARATE CSV each time:
    # free, local — the primary scorer (locked 8B), do this first:
    .venv-eda/bin/python scripts/score_answers.py --in results/answers/a1_70b.jsonl \
        --judge-backend ollama --judge-model llama3.1:8b \
        --out results/pooled/ragbench_matrix_n50_pooled_a1_70b_judge8b.csv

    # paid, Groq — the different-family cross-check (validated in A0):
    .venv-eda/bin/python scripts/score_answers.py --in results/answers/a1_70b.jsonl \
        --judge-backend groq --judge-model openai/gpt-oss-120b \
        --out results/pooled/ragbench_matrix_n50_pooled_a1_70b_judge120b.csv

Because BOTH invocations read the SAME store and the segmenter is a deterministic regex
splitter, the two judges score BYTE-IDENTICAL keyed sentences — the only variable between the
two CSVs is the judge itself. That is exactly what makes the cross-check valid.

WHAT IT REUSES (so scoring can't drift from the 10 prior experiments):
  - _score_one from src.runner — the SAME segment -> judge.label -> scores_from_label path
    every prior experiment used. We do NOT re-implement scoring.
  - _mean + NAMED_FIELDNAMES from src.runner — identical aggregation + CSV columns.

COST SAFETY (only the Groq judge is paid; the local 8B judge is free):
  There is a latent bug in the SHARED runner we must design around, NOT edit: _score_one
  catches `except Exception` and SWALLOWS it (runner.py:60). cost_tracker.BudgetExceeded is a
  RuntimeError (an Exception), so a cap breach raised inside the judge would be swallowed and
  the loop would keep making paid calls past the cap. We fix this WITHOUT touching shared code:
    * a PRE-CALL cost gate — check cost_tracker.current_total() before each paid judge call and
      stop if already over cap. Combined with the $0.50 headroom baked into HARD_CAP_USD ($4.50
      vs the real $5), this bounds the overshoot to at most one call past the threshold.
  The local (ollama) judge records no cost, so the gate never trips for it — correct: it's free.

RESUMABLE (matters for the paid pass — the Groq DAILY token cap killed a run once before):
  Per-example scores are appended to a sidecar "scored store" (<out>.scored.jsonl) as they
  succeed. A re-run skips already-scored (config, domain, index) triples, so a cap/timeout
  interruption resumes tomorrow WITHOUT re-scoring (or, for Groq, re-paying for) what's done.
  Only SUCCESSFUL scores are persisted, so a transient judge failure is retried on the next run.
  The matrix CSV is (re)aggregated from the scored store at the end of every run — even a
  partial one — so you always get a CSV reflecting whatever has been scored so far.
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_judge(backend, model, rpm):
    """One judge, matching how run_matrix.py / the A0 launcher build theirs.

    ollama => the LOCKED local scorer (free). groq => the paid cross-check judge; we pass
    requests_per_minute so the paced 429 back-off from A0 carries over (safe on any tier).
    """
    from src.judge import load_judges
    from src.registry import build
    load_judges()
    if backend == "ollama":
        return build("judge", "ollama", {"model": model})
    if backend == "groq":
        return build("judge", "groq",
                     {"model": model, "conservative": False, "requests_per_minute": rpm})
    raise SystemExit(f"unknown --judge-backend {backend!r} (use ollama or groq)")


def _read_store(path, configs, domains):
    """Load the answer store, optionally filtered to a subset of configs/domains.

    Returns an OrderedDict keyed by (config_name, domain) -> list of answer records, preserving
    first-seen group order so the CSV rows come out in a stable order.
    """
    if not os.path.exists(path):
        raise SystemExit(f"answer store not found: {path} — run generate_answers.py first.")
    groups = OrderedDict()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if configs and not any(s in r["config_name"] for s in configs):
                continue
            if domains and r["domain"] not in domains:
                continue
            groups.setdefault((r["config_name"], r["domain"]), []).append(r)
    if not groups:
        raise SystemExit(f"no answers in {path} match configs={configs} domains={domains}.")
    return groups


def _read_scored(path):
    """(config_name, domain, example_index) -> scores dict, from the sidecar scored store.

    This is the resume ledger: only successfully-scored examples were written, so anything
    here is skipped on a re-run. Tolerates a torn final line from a crash."""
    scored = {}
    if not os.path.exists(path):
        return scored
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                scored[(r["config_name"], r["domain"], r["example_index"])] = r["scores"]
            except (json.JSONDecodeError, KeyError):
                continue
    return scored


def _append_scored(path, record):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="store", default="results/answers/a1_70b.jsonl",
                    help="answer-store JSONL written by generate_answers.py")
    ap.add_argument("--judge-backend", default="ollama", choices=["ollama", "groq"],
                    help="'ollama' = local locked 8B (free, primary); 'groq' = paid cross-check judge.")
    ap.add_argument("--judge-model", default="llama3.1:8b",
                    help="judge model id. groq cross-check = openai/gpt-oss-120b (validated in A0).")
    ap.add_argument("--out", required=True,
                    help="matrix CSV for THIS judge (use a distinct file per judge so they don't collide).")
    ap.add_argument("--configs", nargs="+", default=None,
                    help="only score answers whose config_name contains one of these substrings.")
    ap.add_argument("--domains", nargs="+", default=None, help="only score these domains.")
    ap.add_argument("--rpm", type=float, default=15.0,
                    help="Groq judge requests-per-minute pacing (ignored for ollama).")
    args = ap.parse_args()

    import src  # noqa: F401
    from src.segmentation import OutputSegmenter, RegexSplitter
    from src.runner import _score_one, _mean, NAMED_FIELDNAMES
    from src import cost_tracker
    import csv

    groups = _read_store(args.store, args.configs, args.domains)
    n_answers = sum(len(v) for v in groups.values())
    print(f"[score] store={args.store}  judge={args.judge_backend}:{args.judge_model}")
    print(f"[score] {len(groups)} (config x domain) groups, {n_answers} answers to score")
    print(f"[score] matrix CSV -> {args.out}")

    scored_path = args.out + ".scored.jsonl"          # sidecar resume ledger for THIS judge
    scored = _read_scored(scored_path)
    if scored:
        print(f"[score] resuming — {len(scored)} examples already scored (skipped).")

    judge = build_judge(args.judge_backend, args.judge_model, args.rpm)
    seg = OutputSegmenter(RegexSplitter())            # deterministic — identical keys for both judges
    is_paid = args.judge_backend == "groq"
    if is_paid:
        print("start:", cost_tracker.format_one_liner(), flush=True)

    n_new, stopped = 0, False
    try:
        for (name, domain), records in groups.items():
            for rec in records:
                key = (name, domain, rec["example_index"])
                if key in scored:
                    continue                          # already scored (resume) — skip

                # PRE-CALL COST GATE (paid judge only): stop BEFORE the next paid call if we're
                # already over cap. This is the guard against _score_one swallowing BudgetExceeded.
                if is_paid and cost_tracker.current_total() > cost_tracker.HARD_CAP_USD:
                    print(f"\n!!! cost cap reached ({cost_tracker.current_total():.4f} USD) — "
                          f"stopping before the next paid call. Scored store is saved.")
                    stopped = True
                    break

                ex_ctx = {"question": rec["question"], "_context_texts": rec["context_texts"]}
                s = _score_one(ex_ctx, rec["answer"], seg, judge)   # SAME path as every prior experiment
                if s is not None:
                    _append_scored(scored_path, {
                        "config_name": name, "domain": domain,
                        "example_index": rec["example_index"],
                        "judge_model": args.judge_model, "scores": s,
                    })
                    scored[key] = s
                    n_new += 1
                    if is_paid and n_new % 10 == 0:
                        print(f"  ... {n_new} newly scored   {cost_tracker.format_one_liner()}", flush=True)
            if stopped:
                break
    except cost_tracker.BudgetExceeded as e:
        print(f"\n!!! HARD CAP hit — stopped cleanly. Scored store is saved. {e}")
    except KeyboardInterrupt:
        print("\n[score] interrupted — scored store is saved; re-run to resume.")

    # Aggregate the scored store -> one matrix row per (config, domain), ALWAYS (even a partial
    # run produces a CSV for whatever got scored). Row schema == run_named_matrix's, so these
    # rows are drop-in comparable with the 3B/8B matrix CSVs.
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=NAMED_FIELDNAMES)
        w.writeheader()
        for (name, domain), records in groups.items():
            got = [scored[(name, domain, r["example_index"])]
                   for r in records if (name, domain, r["example_index"]) in scored]
            stages = records[0].get("stages", {})
            row = {
                "config_name": name,
                "config_id": records[0].get("config_id", ""),
                "domain": domain,
                **{k: stages.get(k, "") for k in
                   ["chunker", "embedder", "index", "retriever", "reranker",
                    "repacker", "summarizer", "prompt", "generator"]},
                "n": len(records),
                "n_scored": len(got),
                "relevance": _mean([g["relevance"] for g in got]),
                "utilization": _mean([g["utilization"] for g in got]),
                "completeness": _mean([g["completeness"] for g in got]),
                "adherence": _mean([g["adherence"] for g in got]),
                "scoring": f"done ({args.judge_model})" if got else "pending",
            }
            w.writerow(row)
            print(f"   {name} / {domain}: scored {row['n_scored']}/{row['n']}  "
                  f"rel={row['relevance']}  util={row['utilization']}  "
                  f"compl={row['completeness']}  adh={row['adherence']}")

    print(f"\n[score] done. {n_new} newly scored this run. wrote {args.out}")
    if is_paid:
        print("end:  ", cost_tracker.format_one_liner())


if __name__ == "__main__":
    main()
