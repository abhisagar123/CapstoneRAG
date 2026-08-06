# Dispersion & RMSE analysis — R1 / B1 / B2 on 100 Phase C examples

Computed from stored telemetry (zero new API calls). Joined on `example_id`
(RAGBench `id`), so the comparison is per-example, not seed-aggregated.

## Glossary of the new statistics

- **σ (standard deviation).** How spread out a series of numbers is around its
  own mean. On TRACe metrics (0–1 scale), σ ≈ 0.4 means individual question
  scores routinely deviate from the config's mean by ~0.4 points.
- **RMSE (Root Mean Squared Error).** Pairs my per-example score with
  RAGBench's gold per-example score on the same question ID, then takes
  √(mean of squared differences). RMSE = 0 means perfect per-question agreement.
- **Spearman ρ (rank correlation).** Ignores absolute values and asks "do we
  rank the easy and hard questions in the same order?" Ranges −1 to +1.

**Why this matters.** Means hide spread. RMSE here is *our per-example judge
score vs RAGBench's published per-example gold score* — a true 1-to-1 paired
series, not a proxy. A low RMSE on adherence (boolean 0/1) means our judge
agrees with RAGBench on the same questions; a high RMSE on completeness
(continuous) is partly mechanical (we score against retrieved subset, RAGBench
scores against full doc) and partly disagreement.

## Table — per-config descriptive stats + RMSE vs RAGBench gold

| Config | Metric | Our mean | Our σ | Gold mean | Gold σ | RMSE | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|
| R1 | relevance | 0.222 | 0.247 | 0.095 | 0.228 | 0.342 | 0.367 |
| R1 | utilization | 0.096 | 0.147 | 0.042 | 0.116 | 0.204 | 0.221 |
| R1 | completeness | 0.606 | 0.399 | 0.716 | 0.348 | 0.463 | 0.279 |
| R1 | adherence | 0.800 | 0.400 | 0.890 | 0.313 | 0.458 | n/a |
| B1 | relevance | 0.296 | 0.273 | 0.095 | 0.228 | 0.407 | 0.318 |
| B1 | utilization | 0.091 | 0.159 | 0.042 | 0.116 | 0.212 | 0.189 |
| B1 | completeness | 0.520 | 0.427 | 0.716 | 0.348 | 0.529 | 0.200 |
| B1 | adherence | 0.810 | 0.392 | 0.890 | 0.313 | 0.469 | n/a |
| B2 | relevance | 0.157 | 0.215 | 0.095 | 0.228 | 0.285 | 0.422 |
| B2 | utilization | 0.086 | 0.158 | 0.042 | 0.116 | 0.208 | 0.320 |
| B2 | completeness | 0.700 | 0.372 | 0.716 | 0.348 | 0.491 | 0.074 |
| B2 | adherence | 0.750 | 0.433 | 0.890 | 0.313 | 0.490 | n/a |

Notes:
- σ is population std across the 100 examples; not a confidence interval.
- RMSE is per-example, so a config can have RMSE > |our_mean − gold_mean| when
  the per-example errors don't cancel.
- Spearman ρ on adherence is omitted because gold adherence is boolean for most
  examples and produces a degenerate rank vector.

## Per-example cross-config dispersion (realised noise floor)

For each example I computed the std across the three configs' scores. This is
the *measured* per-question disagreement between R1, B1, B2 — the closest thing
we have to an empirical noise floor.

| Metric | mean σ across configs | median | max |
|---|---:|---:|---:|
| relevance | 0.096 | 0.076 | 0.448 |
| utilization | 0.053 | 0.016 | 0.394 |
| completeness | 0.202 | 0.182 | 0.471 |
| adherence | 0.118 | 0.000 | 0.471 |

## How to read this

- **Our σ vs Gold σ.** Tells me which metric is intrinsically spread out.
  Completeness has high σ on both sides → CUAD answers genuinely vary by question type.
- **RMSE.** Low RMSE = our judge tracks the gold judge per question. High RMSE on
  retrieval-side metrics (relevance, utilization) is *expected* because our
  denominator is the retrieved subset; RAGBench's is the full document.
- **Spearman ρ.** Even when RMSE is structurally high, a positive ρ means we
  rank questions in the same order as the gold judge — the *easy-hard* axis is
  preserved even if absolute values differ.
- **Cross-config σ.** This is the per-question noise floor across our three
  Pareto winners. Where this is small, all three configs agree; where it's
  large, the deployer's `top_n` choice matters.

