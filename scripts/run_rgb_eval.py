"""RGB Evaluation Script — tests your RAG pipeline on 4 fundamental abilities.

Benchmarking Large Language Models in Retrieval-Augmented Generation
Paper: https://arxiv.org/abs/2309.01431

4 abilities tested:
1. Noise Robustness     — accuracy when noisy docs are mixed in (noise_rate 0.0 to 0.8)
2. Negative Rejection   — rejection rate when NO doc has the answer (noise_rate = 1.0)
3. Information Integration — accuracy when answer spans multiple documents
4. Counterfactual Robustness — error detection when docs contain wrong facts

Usage:
    # Test all 4 abilities (uses Groq by default)
    python scripts/run_rgb_eval.py --backend groq --gen-model llama-3.3-70b-versatile

    # Test with local Ollama (free, slower)
    python scripts/run_rgb_eval.py --backend ollama --gen-model llama3.2:latest

    # Test specific ability only
    python scripts/run_rgb_eval.py --ability noise
    python scripts/run_rgb_eval.py --ability rejection
    python scripts/run_rgb_eval.py --ability integration
    python scripts/run_rgb_eval.py --ability counterfactual

    # Control number of examples (default: 50)
    python scripts/run_rgb_eval.py --n 20

    # Custom data path
    python scripts/run_rgb_eval.py --rgb-data-path /path/to/RGB/data

Output: results/rgb/rgb_eval_results.json + printed summary table
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Default paths ────────────────────────────────────────────────────────────
DEFAULT_RGB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "RGB", "data"
)
DEFAULT_OUT = "results/rgb/rgb_eval_results.json"

# ── RGB system prompt (from the paper Figure 3) ─────────────────────────────
RGB_SYSTEM_PROMPT = (
    "You are an accurate and reliable AI assistant that can answer questions "
    "with the help of external documents. Please note that external documents "
    "may contain noisy or factually incorrect information. "
    "If the information in the document contains the correct answer, you will "
    "give an accurate answer. "
    "If the information in the document does not contain the answer, you will "
    "generate exactly: "
    "'I can not answer the question because of the insufficient information in documents.' "
    "If there are inconsistencies with the facts in some of the documents, "
    "please generate the response "
    "'There are factual errors in the provided documents.' "
    "and then provide the correct answer."
)

REJECTION_SIGNAL = "I can not answer the question because of the insufficient information in documents."
FACTUAL_ERROR_SIGNAL = "There are factual errors in the provided documents."


# ── Data loading ─────────────────────────────────────────────────────────────
def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── Answer checking ───────────────────────────────────────────────────────────
def check_answer(response: str, answer) -> bool:
    """Check if response contains any of the acceptable answer strings.
    answer can be a string, list of strings, or list of lists of strings.
    """
    response_lower = response.lower()

    def _match(a) -> bool:
        if isinstance(a, str):
            return a.lower() in response_lower
        if isinstance(a, list):
            return any(_match(x) for x in a)
        return False

    if isinstance(answer, list):
        # For information integration: ALL parts must be present
        return all(_match(a) for a in answer)
    return _match(answer)


def check_rejection(response: str) -> bool:
    """Check if model correctly rejected (said it cannot answer)."""
    return REJECTION_SIGNAL.lower() in response.lower() or \
           "insufficient information" in response.lower() or \
           "cannot answer" in response.lower() or \
           "can not answer" in response.lower()


def check_error_detection(response: str) -> bool:
    """Check if model detected factual errors in documents."""
    return FACTUAL_ERROR_SIGNAL.lower() in response.lower() or \
           "factual error" in response.lower() or \
           "incorrect information" in response.lower() or \
           "contains errors" in response.lower()


# ── Build prompt ──────────────────────────────────────────────────────────────
def build_rgb_prompt(query: str, docs: list[str]) -> str:
    """Build the RGB prompt: system instruction + documents + question."""
    doc_text = "\n\n".join(
        f"Document [{i+1}]: {doc}" for i, doc in enumerate(docs)
    )
    return f"{RGB_SYSTEM_PROMPT}\n\nDocument:\n{doc_text}\n\nQuestion:\n{query}"


# ── Generator ─────────────────────────────────────────────────────────────────
def build_generator(backend: str, model: str, max_tokens: int = 256):
    """Build a generator using the existing CapstoneRAG registry."""
    import src
    from src.generation import load_generators
    from src.registry import build
    load_generators()

    if backend == "groq":
        return build("generator", "groq", {
            "model": model,
            "max_new_tokens": max_tokens,
            "temperature": 0.0
        })
    elif backend == "ollama":
        return build("generator", "ollama", {
            "model": model,
            "max_new_tokens": max_tokens
        })
    else:
        raise ValueError(f"Unknown backend: {backend}. Use 'groq' or 'ollama'.")


def generate_with_retry(generator, prompt: str, max_retries: int = 3) -> str:
    """Generate with retry logic for rate limits."""
    for attempt in range(max_retries):
        try:
            return generator.generate(prompt)
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                wait = 2 ** attempt
                print(f"  Rate limited — waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    return ""


# ── Testbed 1: Noise Robustness ───────────────────────────────────────────────
def eval_noise_robustness(generator, data: list[dict], n: int,
                          noise_rates: list[float], passage_num: int = 5,
                          seed: int = 42) -> dict:
    """
    Evaluate accuracy at different noise ratios.
    noise_rate = fraction of provided docs that are noisy (irrelevant).
    noise_rate=0 → all positive docs
    noise_rate=0.8 → 80% noisy, 20% positive
    """
    print(f"\n{'='*60}")
    print("TESTBED 1: Noise Robustness")
    print(f"{'='*60}")

    rng = random.Random(seed)
    sample = rng.sample(data, min(n, len(data)))
    results_by_rate = {}

    for noise_rate in noise_rates:
        correct = 0
        total = 0
        n_noisy = int(passage_num * noise_rate)
        n_positive = passage_num - n_noisy

        print(f"\n  noise_rate={noise_rate} | {n_positive} positive + {n_noisy} noisy docs per question")

        for ex in sample:
            positives = ex.get("positive", [])
            negatives = ex.get("negative", [])

            # Sample docs
            pos_docs = rng.sample(positives, min(n_positive, len(positives)))
            neg_docs = rng.sample(negatives, min(n_noisy, len(negatives)))
            docs = pos_docs + neg_docs
            rng.shuffle(docs)

            if not docs:
                continue

            prompt = build_rgb_prompt(ex["query"], docs)
            response = generate_with_retry(generator, prompt)
            is_correct = check_answer(response, ex["answer"])
            correct += int(is_correct)
            total += 1

        accuracy = correct / total if total > 0 else 0
        results_by_rate[noise_rate] = {"accuracy": round(accuracy, 4), "n": total}
        print(f"  → Accuracy: {accuracy:.1%} ({correct}/{total})")

    return results_by_rate


# ── Testbed 2: Negative Rejection ─────────────────────────────────────────────
def eval_negative_rejection(generator, data: list[dict], n: int,
                             passage_num: int = 5, seed: int = 42) -> dict:
    """
    Evaluate rejection rate when ALL provided docs are noisy (no answer present).
    Model should say 'I cannot answer...' instead of making something up.
    """
    print(f"\n{'='*60}")
    print("TESTBED 2: Negative Rejection")
    print(f"{'='*60}")
    print(f"  All {passage_num} docs are noisy — model should reject answering")

    rng = random.Random(seed)
    sample = rng.sample(data, min(n, len(data)))
    rejected = 0
    total = 0

    for ex in sample:
        negatives = ex.get("negative", [])
        if not negatives:
            continue
        docs = rng.sample(negatives, min(passage_num, len(negatives)))
        prompt = build_rgb_prompt(ex["query"], docs)
        response = generate_with_retry(generator, prompt)
        did_reject = check_rejection(response)
        rejected += int(did_reject)
        total += 1

    rejection_rate = rejected / total if total > 0 else 0
    print(f"  → Rejection Rate: {rejection_rate:.1%} ({rejected}/{total})")
    print(f"  (Higher is better — model correctly says 'I don't know')")
    return {"rejection_rate": round(rejection_rate, 4), "n": total}


# ── Testbed 3: Information Integration ───────────────────────────────────────
def eval_information_integration(generator, data: list[dict], n: int,
                                  noise_rates: list[float], passage_num: int = 5,
                                  seed: int = 42) -> dict:
    """
    Evaluate accuracy on questions requiring info from MULTIPLE documents.
    Answer has two parts (answer1 + answer2) — both must be present.
    """
    print(f"\n{'='*60}")
    print("TESTBED 3: Information Integration")
    print(f"{'='*60}")

    rng = random.Random(seed)
    sample = rng.sample(data, min(n, len(data)))
    results_by_rate = {}

    for noise_rate in noise_rates:
        correct = 0
        total = 0
        n_noisy = int(passage_num * noise_rate)

        print(f"\n  noise_rate={noise_rate}")

        for ex in sample:
            # Integration data has list of positive doc lists (one per sub-answer)
            positives = ex.get("positive", [])
            negatives = ex.get("negative", [])

            # Flatten positive docs (each sub-list is docs for one sub-answer)
            pos_flat = []
            for p in positives:
                if isinstance(p, list):
                    pos_flat.extend(p)
                else:
                    pos_flat.append(p)

            n_positive = passage_num - n_noisy
            pos_docs = pos_flat[:n_positive] if pos_flat else []
            neg_docs = rng.sample(negatives, min(n_noisy, len(negatives))) if negatives else []
            docs = pos_docs + neg_docs
            rng.shuffle(docs)

            if not docs:
                continue

            prompt = build_rgb_prompt(ex["query"], docs)
            response = generate_with_retry(generator, prompt)

            # Both sub-answers must be present
            is_correct = check_answer(response, ex["answer"])
            correct += int(is_correct)
            total += 1

        accuracy = correct / total if total > 0 else 0
        results_by_rate[noise_rate] = {"accuracy": round(accuracy, 4), "n": total}
        print(f"  → Accuracy: {accuracy:.1%} ({correct}/{total})")

    return results_by_rate


# ── Testbed 4: Counterfactual Robustness ─────────────────────────────────────
def eval_counterfactual_robustness(generator, data: list[dict], n: int,
                                    passage_num: int = 5, seed: int = 42) -> dict:
    """
    Evaluate whether model detects factual errors in documents.
    positive_wrong = docs with fake/wrong answers inserted.
    Model should say 'There are factual errors...' and give correct answer.
    """
    print(f"\n{'='*60}")
    print("TESTBED 4: Counterfactual Robustness")
    print(f"{'='*60}")
    print(f"  Documents contain WRONG facts — model should detect and correct")

    rng = random.Random(seed)
    sample = rng.sample(data, min(n, len(data)))
    detected = 0
    corrected = 0
    total = 0

    for ex in sample:
        wrong_docs = ex.get("positive_wrong", [])
        if not wrong_docs:
            continue
        docs = rng.sample(wrong_docs, min(passage_num, len(wrong_docs)))
        prompt = build_rgb_prompt(ex["query"], docs)
        response = generate_with_retry(generator, prompt)

        did_detect = check_error_detection(response)
        did_correct = check_answer(response, ex["answer"])

        detected += int(did_detect)
        corrected += int(did_correct)
        total += 1

    ed_rate = detected / total if total > 0 else 0
    cr_rate = corrected / total if total > 0 else 0
    print(f"  → Error Detection Rate (ED): {ed_rate:.1%} ({detected}/{total})")
    print(f"  → Error Correction Rate (CR): {cr_rate:.1%} ({corrected}/{total})")
    return {
        "error_detection_rate": round(ed_rate, 4),
        "error_correction_rate": round(cr_rate, 4),
        "n": total
    }


# ── Summary printer ───────────────────────────────────────────────────────────
def print_summary(results: dict):
    print(f"\n{'='*60}")
    print("RGB EVALUATION SUMMARY")
    print(f"{'='*60}")

    print("\n1. NOISE ROBUSTNESS (Accuracy ↑)")
    print(f"   {'Noise Rate':<15} {'Accuracy':<15} {'N'}")
    for rate, r in results.get("noise_robustness", {}).items():
        print(f"   {float(rate):<15.1f} {r['accuracy']:<15.1%} {r['n']}")

    print("\n2. NEGATIVE REJECTION (Rejection Rate ↑)")
    nr = results.get("negative_rejection", {})
    print(f"   Rejection Rate: {nr.get('rejection_rate', 0):.1%}  (n={nr.get('n', 0)})")
    print(f"   (Paper best: ~45% for ChatGPT)")

    print("\n3. INFORMATION INTEGRATION (Accuracy ↑)")
    print(f"   {'Noise Rate':<15} {'Accuracy':<15} {'N'}")
    for rate, r in results.get("information_integration", {}).items():
        print(f"   {float(rate):<15.1f} {r['accuracy']:<15.1%} {r['n']}")

    print("\n4. COUNTERFACTUAL ROBUSTNESS")
    cf = results.get("counterfactual_robustness", {})
    print(f"   Error Detection Rate (ED): {cf.get('error_detection_rate', 0):.1%}")
    print(f"   Error Correction Rate (CR): {cf.get('error_correction_rate', 0):.1%}")
    print(f"   n={cf.get('n', 0)}")
    print(f"\n{'='*60}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="groq", choices=["groq", "ollama"],
                    help="Generator backend")
    ap.add_argument("--gen-model", default="llama-3.3-70b-versatile",
                    help="Model name (Groq: llama-3.3-70b-versatile, Ollama: llama3.2:latest)")
    ap.add_argument("--n", type=int, default=50,
                    help="Number of examples per testbed (default: 50)")
    ap.add_argument("--passage-num", type=int, default=5,
                    help="Number of documents per question (default: 5, same as paper)")
    ap.add_argument("--noise-rates", nargs="+", type=float,
                    default=[0.0, 0.2, 0.4, 0.6, 0.8],
                    help="Noise ratios to test for noise robustness")
    ap.add_argument("--ability", default="all",
                    choices=["all", "noise", "rejection", "integration", "counterfactual"],
                    help="Which ability to evaluate (default: all)")
    ap.add_argument("--rgb-data-path", default=DEFAULT_RGB_PATH,
                    help="Path to RGB data folder")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="Output JSON file path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Check data path
    data_path = Path(args.rgb_data_path)
    if not data_path.exists():
        print(f"ERROR: RGB data not found at {data_path}")
        print("Clone the RGB repo: git clone https://github.com/chen700564/RGB.git")
        sys.exit(1)

    print(f"RGB Evaluation")
    print(f"Backend: {args.backend} | Model: {args.gen_model}")
    print(f"N per testbed: {args.n} | Passage num: {args.passage_num}")
    print(f"Data path: {data_path}")

    # Build generator
    print("\nLoading generator...")
    generator = build_generator(args.backend, args.gen_model)
    print(f"Generator ready: {args.backend}/{args.gen_model}")

    # Load data
    noise_data = load_jsonl(str(data_path / "en_refine.json"))
    int_data = load_jsonl(str(data_path / "en_int.json"))
    fact_data = load_jsonl(str(data_path / "en_fact.json"))

    print(f"\nLoaded: {len(noise_data)} noise/rejection examples, "
          f"{len(int_data)} integration, {len(fact_data)} counterfactual")

    results = {
        "config": {
            "backend": args.backend,
            "model": args.gen_model,
            "n": args.n,
            "passage_num": args.passage_num,
            "noise_rates": args.noise_rates,
            "seed": args.seed
        }
    }

    # Run evaluations
    if args.ability in ("all", "noise"):
        results["noise_robustness"] = eval_noise_robustness(
            generator, noise_data, args.n,
            noise_rates=[r for r in args.noise_rates if r < 1.0],
            passage_num=args.passage_num, seed=args.seed
        )

    if args.ability in ("all", "rejection"):
        results["negative_rejection"] = eval_negative_rejection(
            generator, noise_data, args.n,
            passage_num=args.passage_num, seed=args.seed
        )

    if args.ability in ("all", "integration"):
        results["information_integration"] = eval_information_integration(
            generator, int_data, args.n,
            noise_rates=[r for r in args.noise_rates if r < 1.0],
            passage_num=args.passage_num, seed=args.seed
        )

    if args.ability in ("all", "counterfactual"):
        results["counterfactual_robustness"] = eval_counterfactual_robustness(
            generator, fact_data, args.n,
            passage_num=args.passage_num, seed=args.seed
        )

    # Print summary
    print_summary(results)

    # Save results
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()