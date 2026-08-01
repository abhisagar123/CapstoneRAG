"""NumericCotPromptBuilder — grounding + chain-of-thought for numeric reasoning.

Motivation (Finance domain): FinQA and TatQA examples answer questions that
require arithmetic over numbers extracted from tables and text (e.g. "what was
the percentage change in revenue from 2018 to 2019?"). The grounded_complete
prompt — tuned on CUAD legal extraction — asks the model to be thorough but
gives no scaffold for *calculation*. Published Finance-RAG work (FinQA paper;
Program-of-Thought prompting; APOLLO) consistently shows that an explicit CoT
scaffold improves numerical-reasoning accuracy on these datasets.

Design:
  - Keeps the strict grounding clause from grounded_complete (preserves adherence).
  - Adds an explicit "think step by step, show the calculation, give the final
    answer last" scaffold (lifts completeness on numeric questions).
  - Refusal clause preserved verbatim so the only behavioural delta vs
    grounded_complete is the CoT scaffold.

⚠️ Token-budget caveat: a CoT trace pushes answer length up. Pair this prompt
with `max_new_tokens: 512` (vs the 256 default) so the reasoning trace + final
answer aren't truncated — set that in the Finance config that wires this prompt in.

Registered as prompt type "numeric_cot".
"""

from ..registry import register
from .base import format_chunks

DEFAULT_REFUSAL = "I cannot answer this question based on the provided context."

INSTRUCTION = (
    "You are a careful financial analyst. Answer the question using ONLY the "
    "context below. If the question requires a calculation, think step by step: "
    "first identify the relevant numbers from the context, then show the "
    "calculation, then state the final answer on a separate line beginning with "
    '"Answer:". Do not introduce any number that is not present in the context. '
    "If the answer is not contained in the context, reply exactly: "
    '"{refusal}"'
)


@register("prompt", "numeric_cot")
class NumericCotPromptBuilder:
    def __init__(self, refusal: str = DEFAULT_REFUSAL):
        self.refusal = refusal

    def build(self, query: str, chunks) -> str:
        instruction = INSTRUCTION.format(refusal=self.refusal)
        context = format_chunks(chunks)
        return (
            f"{instruction}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            f"Answer:"
        )
