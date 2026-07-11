"""Phase 1 of the two-phase 70B experiment: GENERATE ONCE, persist a full answer store.

WHY THIS EXISTS (the whole point):
  A1 scores ONE set of 70B answers with TWO judges (local 8B + Groq gpt-oss-120b) so we
  can cross-check without self-preference. If we simply ran scripts/run_matrix.py twice
  (once per judge) it would REGENERATE the answers each time — and Groq is NOT
  bit-deterministic even at temperature 0 (see groq_generator.py docstring), so the two
  judges would grade DIFFERENT text. Any disagreement would then be generator variance,
  not judge disagreement, and the cross-check would be meaningless.

  So we split generation from judging. This script does generation ONCE and writes every
  answer + the exact retrieved context to a JSONL "answer store". scripts/score_answers.py
  then reads that store and scores it with each judge separately — both judges see the
  SAME answers, and we pay the expensive 70B pass exactly once.

  Telemetry (src/telemetry.py) CANNOT be reused for this: it truncates answers to 500
  chars and never stores the retrieved context (only counts). It is a sniff-test log, not
  a faithful re-scoring artifact. This store is that artifact — the full answer + full
  context, untruncated.

WHAT IT REUSES (faithful copy, not a reinvention):
  - build_grid + config_id from src.runner (identical grid expansion + generator override
    as run_matrix.py, so A1 runs the exact same configs the local sweep did),
  - build_pipeline + the pooled/per_example indexing logic from run_experiment,
  - load_domain(..., n=N, seed=42) so we answer the SAME 50 examples as the 3B/8B runs.
  The ONLY thing it drops vs run_experiment is the judge call — we persist instead of score.

COST + SAFETY (the 70B generator is PAID):
  - Every generate() records "gen" cost via cost_tracker and raises BudgetExceeded at the
    $4.50 hard cap. We catch that and stop cleanly (the store is append-only, one line per
    example, so partial progress is always saved).
  - We ALSO pre-check current_total() before each paid call and stop if over cap — belt and
    suspenders (see score_answers.py for the full explanation of the swallow bug this guards).
  - Resumable: already-generated (config_name, domain, example_index) triples are skipped,
    so a re-run never re-pays for an answer we already have.

Run (Phase 1 only — eyeball the store before spending anything on judging):
    export GROQ_API_KEY=...
    .venv-eda/bin/python scripts/generate_answers.py \
        --backend groq --gen-model llama-3.3-70b-versatile \
        --configs grounded_pooled_pgc_complete --domains CustomerSupport --n 50
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_STORE = "results/answers/a1_70b.jsonl"


def build_gen_override(backend, model, max_new_tokens):
    """The generator stage that build_grid stamps onto every config (mirrors run_matrix.py).

    'groq' => the paid GroqGenerator (needs GROQ_API_KEY); 'ollama'/'hf' are local. This is
    what makes A1 a 70B test: the config files ship generator=ollama llama3.1:8b, and this
    override replaces it with the 70B for every config in the grid.
    """
    if backend == "ollama":
        return {"type": "ollama", "model": model, "max_new_tokens": max_new_tokens}
    if backend == "groq":
        return {"type": "groq", "model": model, "max_new_tokens": max_new_tokens}
    return {"type": "hf", "model": model, "load_in_4bit": True, "max_new_tokens": max_new_tokens}


def _done_set(store_path):
    """(config_name, domain, example_index) triples already in the store — for resume.

    A paid answer we already have must never be regenerated, so we read the existing store
    and skip anything present. Robust to a partially-written / malformed line (skip it)."""
    done = set()
    if not os.path.exists(store_path):
        return done
    with open(store_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done.add((r["config_name"], r["domain"], r["example_index"]))
            except (json.JSONDecodeError, KeyError):
                continue                      # tolerate a torn last line from a crash
    return done


def _append(store_path, record):
    """Append ONE JSONL line, open->write->close, so a crash between examples leaves the
    store consistent (same atomic-per-record discipline as telemetry.py)."""
    os.makedirs(os.path.dirname(store_path) or ".", exist_ok=True)
    with open(store_path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _stages(cfg):
    """The 9 stage TYPES, exactly as run_experiment records them in the matrix row. Stored
    per line so score_answers.py can rebuild a drop-in-comparable matrix row WITHOUT needing
    the config file again (the store is fully self-describing)."""
    return {
        "chunker": cfg.chunker.type, "embedder": cfg.embedder.type,
        "index": cfg.index.type, "retriever": cfg.retriever.type,
        "reranker": cfg.reranker.type if cfg.reranker else "none",
        "repacker": cfg.repacker.type if cfg.repacker else "none",
        "summarizer": getattr(cfg, "summarizer", None).type if getattr(cfg, "summarizer", None) else "none",
        "prompt": cfg.prompt.type, "generator": cfg.generator.type,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="groq", choices=["ollama", "hf", "groq"],
                    help="generator backend. 'groq' => paid GroqGenerator (needs GROQ_API_KEY).")
    ap.add_argument("--gen-model", default="llama-3.3-70b-versatile",
                    help="generator model id (A1 = the 70B). For --backend ollama use e.g. llama3.1:8b.")
    ap.add_argument("--domains", nargs="+", default=["CustomerSupport"])
    ap.add_argument("--n", type=int, default=50, help="examples per (config, domain); seed=42 fixes WHICH.")
    ap.add_argument("--configs", nargs="+", default=None,
                    help="only configs whose filename contains one of these substrings "
                         "(e.g. --configs grounded_pooled_pgc_complete). Default: all configs/*.yaml.")
    ap.add_argument("--out", default=DEFAULT_STORE, help="answer-store JSONL path (append-only, resumable).")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="generator answer-length cap.")
    args = ap.parse_args()

    import src  # noqa: F401 — light registry import
    from src.chunking import load_chunkers
    from src.embeddings import load_embedders
    from src.generation import load_generators
    from src.reranking import load_rerankers
    from src.summarization import load_summarizers
    from src.data_loader import load_domain
    from src.runner import build_grid, config_id, _dedup_docs
    from src.pipeline import build_pipeline
    from src import cost_tracker
    import yaml
    load_chunkers(); load_embedders(); load_generators(); load_rerankers(); load_summarizers()

    gen_override = build_gen_override(args.backend, args.gen_model, args.max_new_tokens)

    raw = {os.path.basename(p): yaml.safe_load(open(p)) for p in sorted(glob.glob("configs/*.yaml"))}
    if args.configs:
        raw = {name: c for name, c in raw.items() if any(s in name for s in args.configs)}
        if not raw:
            print(f"no configs match {args.configs} — nothing to generate.")
            return
    grid = build_grid(raw, args.domains, generator_override=gen_override)
    print(f"[generate] backend={args.backend}  gen={args.gen_model}  domains={args.domains}  "
          f"N={args.n}  configs={list(raw)}  -> {len(grid)} (config x domain) runs")
    print(f"[generate] answer store: {args.out}")

    # Example + pooled-corpus caches (identical semantics to run_matrix.py). seed=42 so we
    # answer the SAME examples the 3B/8B sweeps used → the 70B row is a like-for-like swap.
    ex_cache, corpus_cache = {}, {}

    def examples_for(cfg):
        if cfg.domain not in ex_cache:
            ex_cache[cfg.domain] = load_domain(cfg.domain, split="test", n=args.n, seed=42)
        return ex_cache[cfg.domain]

    def corpus_for(cfg):
        if cfg.index.params.get("corpus_mode") != "pooled":
            return None
        if cfg.domain not in corpus_cache:
            full = load_domain(cfg.domain, split="test", n=None)   # FULL split = the pooled corpus
            corpus_cache[cfg.domain] = [d for ex in full for d in ex["documents"]]
        return corpus_cache[cfg.domain]

    done = _done_set(args.out)
    if done:
        print(f"[generate] resuming — {len(done)} answers already in the store will be skipped.")
    print("start:", cost_tracker.format_one_liner(), flush=True)

    n_new = 0
    try:
        for name, cfg in grid:
            examples = examples_for(cfg)
            pipe = build_pipeline(cfg)
            pooled = cfg.index.params.get("corpus_mode") == "pooled"
            cid, stages = config_id(cfg), _stages(cfg)

            if pooled:
                docs = corpus_for(cfg) or [d for ex in examples for d in ex["documents"]]
                pipe.reset_index()
                n_chunks = pipe.index_documents(_dedup_docs(docs))
                print(f"  [{name} / {cfg.domain}] pooled: indexed {n_chunks} chunks", flush=True)

            for i, ex in enumerate(examples):
                if (name, cfg.domain, i) in done:
                    continue                                  # already generated (paid) — skip
                if not pooled:
                    pipe.reset_index()
                    pipe.index_documents(ex["documents"])     # per-example corpus (free, local)

                # Pre-call cap gate: stop BEFORE spending if we're already over. (The cap is
                # otherwise enforced inside generate() via BudgetExceeded, caught below.)
                if cost_tracker.current_total() > cost_tracker.HARD_CAP_USD:
                    print(f"\n!!! cost cap reached ({cost_tracker.current_total():.4f} USD) — "
                          f"stopping before the next paid call. Store is saved.")
                    raise SystemExit(0)

                out = pipe.answer(ex["question"])             # the ONE paid 70B call per example
                _append(args.out, {
                    "config_name": name,
                    "config_id": cid,
                    "domain": cfg.domain,
                    "example_index": i,
                    "example_id": ex.get("id") or f"{name}_{cfg.domain}_{i}",
                    "question": ex["question"],               # FULL — untruncated
                    "answer": out["answer"],                  # FULL — untruncated (vs telemetry's 500-char cap)
                    "context_texts": [rc.chunk.text for rc in out["sources"]],   # EXACTLY what the judge will see
                    "n_sources": len(out["sources"]),
                    "gen_model": args.gen_model,
                    "stages": stages,
                })
                n_new += 1
                if n_new % 10 == 0:
                    print(f"  ... {n_new} new answers   {cost_tracker.format_one_liner()}", flush=True)
    except cost_tracker.BudgetExceeded as e:
        print(f"\n!!! HARD CAP hit — stopped cleanly. Store is saved (append-only). {e}")

    print(f"\n[generate] done. {n_new} new answers written to {args.out}")
    print("end:  ", cost_tracker.format_one_liner())


if __name__ == "__main__":
    main()
