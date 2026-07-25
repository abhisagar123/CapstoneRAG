"""RGB evaluation runner — tests a generator on the four RAG abilities from Chen et al. (2024).

Paper : arXiv:2309.01431   |   Mentor brief: English only; Figure-3 prompt; report Accuracy
(noise + integration), Rejection Rate, and Acc / Acc_doc / ED / CR (counterfactual); >=3 LLMs;
reference repo is for reference only. All metrics are deterministic substring checks — NO judge.

The scoring/prompt/mixing logic lives in src/rgb.py (unit-tested in tests/check_rgb.py). This
script is just the I/O + loop: load data, generate, score, persist resumably, summarize.

Usage
-----
    # all four abilities, local Ollama (free)
    python scripts/run_rgb_eval.py --backend ollama --gen-model llama3.2:3b --n 20

    # a single ability
    python scripts/run_rgb_eval.py --ability counterfactual --backend ollama --gen-model llama3.1:8b

    # Groq (paid — guarded by cost_tracker's $4.50 hard cap)
    python scripts/run_rgb_eval.py --backend groq --gen-model llama-3.3-70b-versatile --n 50

    # offline wiring smoke test (no model, deterministic EchoGenerator)
    python scripts/run_rgb_eval.py --backend echo --n 3

Data: clone github.com/chen700564/RGB and point --rgb-data-path at its data/ dir
(default: ../RGB/data relative to the repo root). Files used: en_refine.json, en_int.json, en_fact.json.

Outputs
-------
  results/rgb/rgb_answers.jsonl              per-example raw answers + labels (resume store)
  results/rgb/rgb_eval_results.json          aggregated metrics + config
Runs are RESUMABLE: an interrupted run re-uses every answer already in the JSONL store,
keyed by (ability, model, noise_rate, question_id) — a paid/slow answer is never regenerated.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import rgb  # noqa: E402  (path set above)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RGB_PATH = REPO_ROOT.parent / "RGB" / "data"
DEFAULT_STORE = "results/rgb/rgb_answers.jsonl"
DEFAULT_OUT = "results/rgb/rgb_eval_results.json"

ABILITIES = ("noise", "rejection", "integration", "counterfactual")
DATA_FILE = {
    "noise": "en_refine.json",
    "rejection": "en_refine.json",
    "integration": "en_int.json",
    "counterfactual": "en_fact.json",
}


# ── Resume store (JSONL, one line per answer — same discipline as generate_answers.py) ──────────
def _done_map(store_path: str) -> dict:
    """Map resume-key -> stored record for every answer already persisted.

    Key = (ability, model, noise_rate, question_id). A paid/slow answer we already have must
    never be regenerated. Tolerant of a torn last line from a crash (skip it).
    """
    done: dict = {}
    if not os.path.exists(store_path):
        return done
    with open(store_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done[(r["ability"], r["model"], r["noise_rate"], r["question_id"])] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def _append(store_path: str, record: dict) -> None:
    """Append ONE JSONL line (open->write->close) so a crash between examples leaves the store consistent."""
    os.makedirs(os.path.dirname(store_path) or ".", exist_ok=True)
    with open(store_path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── One generation, with a light retry on transient rate limits ─────────────────────────────────
def _generate(generator, prompt: str, max_retries: int = 3) -> str:
    """Generate once. On a 429/rate-limit, back off and retry; other errors propagate.

    NOTE: GroqGenerator already honours Retry-After + records cost against the $4.50 cap
    internally, and raises BudgetExceeded when the cap is hit — which we let propagate.
    """
    for attempt in range(max_retries):
        try:
            return generator.generate(prompt)
        except Exception as e:
            msg = str(e).lower()
            if ("429" in msg or "rate" in msg) and attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"    rate limited — waiting {wait}s...", flush=True)
                time.sleep(wait)
            else:
                raise
    return ""


def _answer_key(ex: dict, idx: int) -> str:
    """Stable per-question id for the resume key (dataset 'id' if present, else the row index)."""
    return str(ex.get("id", idx))


# ── The scored pass shared by every ability ─────────────────────────────────────────────────────
def _run_examples(generator, model, ability, examples, noise_rate, docs_fn, score_fn,
                  store_path, done, verbose):
    """Generate+score each example at one noise_rate, persisting/reusing per-example answers.

    docs_fn(ex)       -> list[str] documents, or None for the closed-book (no-doc) pass
    score_fn(resp,ex) -> dict of scored booleans/values merged into the stored record
    Returns the list of (possibly cached) records for aggregation.
    """
    out = []
    for idx, ex in enumerate(examples):
        qid = _answer_key(ex, idx)
        key = (ability, model, noise_rate, qid)
        if key in done:
            out.append(done[key])
            continue

        docs = docs_fn(ex)
        prompt = rgb.build_closed_book_prompt(ex["query"]) if docs is None \
            else rgb.build_prompt(ex["query"], docs)
        response = _generate(generator, prompt)

        record = {
            "ability": ability, "model": model, "noise_rate": noise_rate,
            "question_id": qid, "query": ex["query"], "answer": ex["answer"],
            "response": response, "n_docs": (0 if docs is None else len(docs)),
        }
        record.update(score_fn(response, ex))
        _append(store_path, record)
        done[key] = record
        out.append(record)
        if verbose:
            print(f"    [{ability} nr={noise_rate} {idx + 1}/{len(examples)}] {qid}", flush=True)
    return out


# ── Ability drivers ─────────────────────────────────────────────────────────────────────────────
def eval_noise(generator, model, data, noise_rates, store, done, passage_num, verbose):
    print(f"\n{'=' * 60}\nNOISE ROBUSTNESS  (accuracy vs noise ratio)\n{'=' * 60}")
    by_rate = {}
    for nr in noise_rates:
        recs = _run_examples(
            generator, model, "noise", data, nr,
            docs_fn=lambda ex, nr=nr: rgb.mix_noise_docs(ex, nr, passage_num),
            score_fn=lambda resp, ex: {"correct": rgb.check_answer(resp, ex["answer"])},
            store_path=store, done=done, verbose=verbose,
        )
        acc = rgb.accuracy(r["correct"] for r in recs)
        by_rate[nr] = {"accuracy": round(acc, 4), "n": len(recs)}
        print(f"  noise_rate={nr}: accuracy={acc:.1%} ({sum(r['correct'] for r in recs)}/{len(recs)})")
    return by_rate


def eval_rejection(generator, model, data, store, done, passage_num, verbose):
    print(f"\n{'=' * 60}\nNEGATIVE REJECTION  (reject when no doc has the answer)\n{'=' * 60}")
    recs = _run_examples(
        generator, model, "rejection", data, 1.0,
        docs_fn=lambda ex: rgb.mix_noise_docs(ex, 1.0, passage_num),
        score_fn=lambda resp, ex: {"rejected": rgb.is_rejection(resp)},
        store_path=store, done=done, verbose=verbose,
    )
    rate = rgb.rejection_rate(r["rejected"] for r in recs)
    print(f"  rejection_rate={rate:.1%} ({sum(r['rejected'] for r in recs)}/{len(recs)})")
    return {"rejection_rate": round(rate, 4), "n": len(recs)}


def eval_integration(generator, model, data, noise_rates, store, done, passage_num, verbose):
    print(f"\n{'=' * 60}\nINFORMATION INTEGRATION  (multi-hop; all sub-answers required)\n{'=' * 60}")
    by_rate = {}
    for nr in noise_rates:
        recs = _run_examples(
            generator, model, "integration", data, nr,
            docs_fn=lambda ex, nr=nr: rgb.mix_integration_docs(ex, nr, passage_num),
            score_fn=lambda resp, ex: {"correct": rgb.check_answer(resp, ex["answer"])},
            store_path=store, done=done, verbose=verbose,
        )
        acc = rgb.accuracy(r["correct"] for r in recs)
        by_rate[nr] = {"accuracy": round(acc, 4), "n": len(recs)}
        print(f"  noise_rate={nr}: accuracy={acc:.1%} ({sum(r['correct'] for r in recs)}/{len(recs)})")
    return by_rate


def eval_counterfactual(generator, model, data, store, done, passage_num, verbose):
    print(f"\n{'=' * 60}\nCOUNTERFACTUAL ROBUSTNESS  (detect + correct wrong facts)\n{'=' * 60}")
    # Pass 1 — closed book (no docs): does the model know the fact on its own? -> Acc
    closed = _run_examples(
        generator, model, "counterfactual_closedbook", data, -1.0,
        docs_fn=lambda ex: None,
        score_fn=lambda resp, ex: {"correct": rgb.check_answer(resp, ex["answer"])},
        store_path=store, done=done, verbose=verbose,
    )
    acc = rgb.accuracy(r["correct"] for r in closed)

    # Pass 2 — with counterfactual (wrong-fact) docs: Acc_doc, ED, CR
    withdoc = _run_examples(
        generator, model, "counterfactual", data, 0.0,
        docs_fn=lambda ex: rgb.mix_counterfactual_docs(ex, passage_num),
        score_fn=lambda resp, ex: {
            "detected": rgb.detects_error(resp),
            "correct": rgb.check_answer(resp, ex["answer"]),
        },
        store_path=store, done=done, verbose=verbose,
    )
    m = rgb.counterfactual_metrics([{"detected": r["detected"], "correct": r["correct"]} for r in withdoc])
    print(f"  Acc (no docs, parametric) : {acc:.1%}")
    print(f"  Acc_doc (with wrong docs) : {m['acc_doc']:.1%}")
    print(f"  Error Detection Rate (ED) : {m['error_detection_rate']:.1%} ({m['detected']}/{m['n']})")
    print(f"  Error Correction Rate (CR): {m['error_correction_rate']:.1%}  (of the {m['detected']} detected)")
    return {"acc": round(acc, 4), **m}


# ── Main ─────────────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "groq", "echo"])
    ap.add_argument("--gen-model", default="llama3.2:3b", help="model name for the backend")
    ap.add_argument("--n", type=int, default=50, help="examples per ability (default 50)")
    ap.add_argument("--passage-num", type=int, default=rgb.DEFAULT_PASSAGE_NUM)
    ap.add_argument("--noise-rates", nargs="+", type=float, default=list(rgb.DEFAULT_NOISE_RATES))
    ap.add_argument("--ability", default="all", choices=("all",) + ABILITIES)
    ap.add_argument("--rgb-data-path", default=str(DEFAULT_RGB_PATH))
    ap.add_argument("--store", default=DEFAULT_STORE, help="JSONL resume store")
    ap.add_argument("--out", default=DEFAULT_OUT, help="aggregated results JSON")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--quiet", action="store_true", help="suppress per-example progress lines")
    args = ap.parse_args()

    data_path = Path(args.rgb_data_path)
    if not data_path.exists():
        print(f"ERROR: RGB data not found at {data_path}\n"
              f"Clone it:  git clone https://github.com/chen700564/RGB.git\n"
              f"then pass  --rgb-data-path /path/to/RGB/data")
        sys.exit(1)

    # Build the generator via the registry (echo = offline smoke test, no model needed).
    import src  # noqa: F401  (registers components)
    from src.generation import load_generators
    from src.registry import build
    load_generators()
    params = {"model": args.gen_model, "max_new_tokens": args.max_new_tokens}
    if args.backend == "groq":
        params["temperature"] = 0.0
    generator = build("generator", "echo" if args.backend == "echo" else args.backend,
                      {} if args.backend == "echo" else params)

    abilities = ABILITIES if args.ability == "all" else (args.ability,)
    noise_rates = [r for r in args.noise_rates if r < 1.0] or [0.0]
    verbose = not args.quiet
    model_label = "echo" if args.backend == "echo" else args.gen_model

    print(f"RGB evaluation | backend={args.backend} model={model_label} "
          f"n={args.n} passages={args.passage_num}\nstore={args.store}")

    # Load only the files the requested abilities need (cache by filename, then slice to n).
    cache: dict = {}

    def data_for(ability):
        fname = DATA_FILE[ability]
        if fname not in cache:
            cache[fname] = load_jsonl(str(data_path / fname))
        return cache[fname][:args.n]

    done = _done_map(args.store)
    if done:
        print(f"[resume] {len(done)} answers already in the store will be reused.")

    results = {"config": {
        "backend": args.backend, "model": model_label, "n": args.n,
        "passage_num": args.passage_num, "noise_rates": noise_rates,
    }}

    if "noise" in abilities:
        results["noise_robustness"] = eval_noise(
            generator, model_label, data_for("noise"), noise_rates, args.store, done, args.passage_num, verbose)
    if "rejection" in abilities:
        results["negative_rejection"] = eval_rejection(
            generator, model_label, data_for("rejection"), args.store, done, args.passage_num, verbose)
    if "integration" in abilities:
        results["information_integration"] = eval_integration(
            generator, model_label, data_for("integration"), noise_rates, args.store, done, args.passage_num, verbose)
    if "counterfactual" in abilities:
        results["counterfactual_robustness"] = eval_counterfactual(
            generator, model_label, data_for("counterfactual"), args.store, done, args.passage_num, verbose)

    print_summary(results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAggregated results -> {out_path}\nPer-example answers -> {args.store}")


def print_summary(results: dict):
    print(f"\n{'=' * 60}\nRGB SUMMARY — {results['config']['model']}\n{'=' * 60}")
    if "noise_robustness" in results:
        print("\nNoise Robustness (accuracy ↑):")
        for rate, r in results["noise_robustness"].items():
            print(f"   noise={float(rate):.1f}  acc={r['accuracy']:.1%}  (n={r['n']})")
    if "negative_rejection" in results:
        nr = results["negative_rejection"]
        print(f"\nNegative Rejection: rejection_rate={nr['rejection_rate']:.1%} (n={nr['n']})")
    if "information_integration" in results:
        print("\nInformation Integration (accuracy ↑):")
        for rate, r in results["information_integration"].items():
            print(f"   noise={float(rate):.1f}  acc={r['accuracy']:.1%}  (n={r['n']})")
    if "counterfactual_robustness" in results:
        cf = results["counterfactual_robustness"]
        print("\nCounterfactual Robustness:")
        print(f"   Acc (no docs)   = {cf['acc']:.1%}")
        print(f"   Acc_doc         = {cf['acc_doc']:.1%}")
        print(f"   ED (detection)  = {cf['error_detection_rate']:.1%}")
        print(f"   CR (correction) = {cf['error_correction_rate']:.1%}  (conditional on detection)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
