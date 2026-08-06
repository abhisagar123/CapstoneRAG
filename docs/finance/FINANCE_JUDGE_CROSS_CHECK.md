# Finance F-CB judge cross-check — self-bias test

**N=15 Finance test examples, seed=42, per_example corpus mode.**
Generator: `llama-3.3-70b-versatile` (the model used in Phase C).

Re-judges every (Q, A, retrieved-context) tuple under two judges to
test the mentor's concern that paired generator+judge inflates scores
via family self-preference:

- **llama-3.3-70b** (`llama-3.3-70b-versatile`) — same family as generator.
- **gpt-oss-120b** (`openai/gpt-oss-120b`) — different family (OpenAI open-weights), 120B params.

Generation is run ONCE; the same (answer, context) pair is judged twice.
Paired examples (both judges succeeded): **N=15**.

## Headline — aggregate means per judge

| Metric | llama-3.3-70b mean | gpt-oss-120b mean | Δ (same − cross) | |Δ| mean | Verdict |
|---|---:|---:|---:|---:|---|
| relevance | 0.569 | 0.415 | +0.155 | 0.216 | **same-family judge scores HIGHER** — self-preference signal |
| utilization | 0.340 | 0.359 | -0.019 | 0.175 | no inflation — within noise |
| completeness | 0.700 | 0.889 | -0.189 | 0.278 | same-family judge scores LOWER (unusual) |
| adherence | 0.867 | 0.800 | +0.067 | 0.067 | **same-family judge scores HIGHER** — self-preference signal |

## Per-example deltas (paired)

| example_id | rel Δ | util Δ | compl Δ | adh Δ |
|---|---:|---:|---:|---:|
| `finqa_test_213` | +0.67 | +0.00 | -0.67 | +0.00 |
| `finqa_6533` | +0.00 | +0.00 | +0.00 | +0.00 |
| `finqa_6525` | +0.44 | +0.00 | -0.67 | +1.00 |
| `finqa_6498` | +0.00 | +0.00 | +0.00 | +0.00 |
| `finqa_6524` | -0.33 | -0.67 | -0.50 | +0.00 |
| `finqa_6630` | +0.00 | +0.00 | +0.00 | +0.00 |
| `finqa_6965` | +0.00 | +0.00 | +0.00 | +0.00 |
| `finqa_6394` | +0.33 | +0.00 | +0.00 | +0.00 |
| `finqa_test_353` | +0.00 | +0.00 | +0.00 | +0.00 |
| `finqa_test_1057` | +0.00 | +0.50 | +0.67 | +0.00 |
| `finqa_7333` | +0.67 | +0.00 | -0.67 | +0.00 |
| `finqa_test_411` | -0.12 | -0.12 | +0.00 | +0.00 |
| `finqa_test_1018` | +0.67 | +0.67 | +0.00 | +0.00 |
| `finqa_6998` | +0.00 | -0.33 | -0.50 | +0.00 |
| `finqa_7303` | +0.00 | -0.33 | -0.50 | +0.00 |

## How to read this

- **Δ (same − cross)** = our reported judge's score minus the cross-family judge's score per example, averaged.
- A consistent positive Δ across metrics indicates self-preference inflation; a small or signed-mixed Δ indicates the original numbers are robust to judge choice.
- Adherence is binary; the |Δ| column shows the per-example flip rate (0 = perfect agreement, 1 = always disagree).

