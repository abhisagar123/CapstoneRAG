# Finance Router Analysis — Heuristic and LLM classifiers over the Finance Pareto front

Replay set: 100 common Phase C examples (seed=42, FinQA + TatQA pooled).

Oracle margins: median=0.0667, signal queries (margin ≥ 0.05) = 53/100.


## Summary table

| Policy | rel | util | compl | adh | FA1 | FA2 | FB | Agree | Signal-agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FA1 alone | 0.361 | 0.189 | 0.644 | 0.910 | 100 | 0 | 0 | — | — |
| FA2 alone | 0.452 | 0.239 | 0.655 | 0.930 | 0 | 100 | 0 | — | — |
| FB alone | 0.550 | 0.324 | 0.655 | 0.980 | 0 | 0 | 100 | — | — |
| Heuristic router | 0.399 | 0.229 | 0.649 | 0.910 | 54 | 35 | 11 | 24.0% | 17.0% |
| LLM router (Groq 70B) | 0.476 | 0.266 | 0.669 | 0.950 | 9 | 65 | 26 | 31.0% | 35.8% |
| Oracle (argmax composite) | 0.557 | 0.353 | 0.722 | 1.000 | 20 | 16 | 64 | — | — |

**LLM router cost on this replay:** $0.0145 (cumulative $4.2643).

## Heuristic rules (verbatim)

```python
# Order: NUMERIC first, then LOOKUP, else BROAD.
NUMERIC_PATTERNS = '\\b(percent(?:age)?\\s+(?:change|increase|decrease|growth|difference)|how (?:many|much) (?:more|less|years|quarters|periods)|ratio|growth rate|average|mean|median|sum|total of|difference between|net change|year[- ]over[- ]year|yoy|compound annual growth|cagr|what (?:is|was) the .* (?:change|increase|decrease|growth|difference)|how much (?:did|does|has) .* (?:increase|decrease|grow|change)|calculat[ed]?|comput[ed]?)\\b'
LOOKUP_PATTERNS  = '\\b(what (?:is|was|were) the [\\w \\-]{0,40}\\s+(?:in|for|during|of|as of)\\s+\\d{4}|what (?:is|was) the (?:carrying value|book value|fair value|face value|net amount|gross amount|total|balance|cost|expense|revenue|income)\\s+of|as of (?:december|march|june|september|january|\\d{1,2}/\\d{1,2}/)|on (?:december|march|june|september|january|\\d{1,2}/\\d{1,2}/)\\s+\\d{1,2}|what (?:is|was) the (?:effective|expir|signing|renewal) date)\\b'
else: BROAD
```

## LLM router prompt (verbatim)

```
You route financial-document questions to one of three RAG modes.

NUMERIC   — answer requires a calculation (percentage change, ratio, sum, growth, etc.). The pipeline uses a chain-of-thought prompt and retrieves 10 chunks. Best when the question asks "how much did X change", "what is the ratio of X to Y", "what was the percent increase".
LOOKUP    — answer is a single named number or value pulled from the context ("what was revenue in 2019?", "what is the carrying value of asset X as of December 31?"). The pipeline retrieves a tight 5 chunks to suppress hard-negative distractors.
BROAD     — question asks for a multi-row summary, a trend over many periods, or a comparative description. The pipeline retrieves 10 chunks with a grounded-completeness prompt.

Question: {q}

Reply with exactly one word: NUMERIC, LOOKUP, or BROAD.
```

## LLM raw-label distribution

| Raw label | Count |
|---|---:|
| `NUMERIC` | 64 |
| `LOOKUP` | 26 |
| `BROAD` | 9 |
| `NUMERIC.` | 1 |
