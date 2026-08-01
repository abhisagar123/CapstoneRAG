# Router Analysis — Heuristic and LLM classifiers over R1 / B1 / B2

Replay set: 100 Phase C common examples (seed=42).

Oracle margins: median=0.0302, signal queries (margin ≥ 0.05) = 37/100.


## Summary table

| Policy | rel | util | compl | adh | R1 | B1 | B2 | Agree | Signal-agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R1 alone (default) | 0.222 | 0.096 | 0.606 | 0.800 | 100 | 0 | 0 | — | — |
| B1 alone (precision) | 0.296 | 0.091 | 0.520 | 0.810 | 0 | 100 | 0 | — | — |
| B2 alone (completeness) | 0.157 | 0.086 | 0.700 | 0.750 | 0 | 0 | 100 | — | — |
| Heuristic router | 0.215 | 0.092 | 0.615 | 0.810 | 81 | 9 | 10 | 44.0% | 21.6% |
| LLM router (Groq 70B) | 0.232 | 0.080 | 0.587 | 0.770 | 33 | 50 | 17 | 29.0% | 16.2% |
| Oracle (argmax composite) | 0.232 | 0.140 | 0.772 | 0.880 | 44 | 33 | 23 | — | — |

**LLM router cost on this 100-example replay:** $0.0098 (cumulative $2.7556).

## Heuristic rules (verbatim)

```python
# Order matters: first matching bucket wins.
B2_PATTERNS = '\\b(list|all|every|each|summari[sz]e|describe|enumerate|overview|outline|what kinds|what types|which provisions|what are the (?:obligations|terms|conditions|rights|restrictions)|all (?:obligations|terms|conditions|rights|restrictions))\\b'
B1_PATTERNS = '\\b(what is the (?!parts?)|what does .* mean|who is the|when does|when is|on what date|define[ds]?|expiration date|effective date|governing law|jurisdiction|term length|notice period|payment due|payment date|renewal date|termination date|signing date)\\b'
else: R1
```

## LLM router prompt (verbatim)

```
You route legal-contract questions to one of three retrieval modes.

PRECISION  — answer is a single specific clause or named term. The pipeline retrieves 5 chunks. Best when over-retrieval would add noise.
BALANCED   — typical mixed question; the pipeline retrieves 10 chunks.
COMPLETE   — question asks for a list, summary, or coverage across multiple clauses. The pipeline retrieves 15 chunks.

Question: {q}

Reply with exactly one word: PRECISION, BALANCED, or COMPLETE.
```

## LLM raw-label distribution

| Raw label | Count |
|---|---:|
| `PRECISION` | 50 |
| `BALANCED` | 33 |
| `COMPLETE.` | 14 |
| `COMPLETE` | 3 |
