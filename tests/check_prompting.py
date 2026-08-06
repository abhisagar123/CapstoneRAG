"""OFFLINE checks for prompting (src/prompting/). Pure string assembly, no model.

Run directly:  python tests/check_prompting.py
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src  # noqa: F401
from src.registry import build, available
from src.prompting import (
    PromptBuilder, GroundedPromptBuilder, MinimalPromptBuilder,
    GroundedCompletePromptBuilder, ExtractivePromptBuilder, format_chunks,
)
from src.indexing import RetrievedChunk
from src.chunking import Chunk


def _chunks(texts):
    return [RetrievedChunk(chunk=Chunk(text=t, doc_id="0", chunk_id=f"0-{i}"),
                           score=1.0 - i * 0.1, rank=i) for i, t in enumerate(texts)]


def test_registered():
    # Explicit inventory (a canary): adding/removing a prompt builder should be a conscious
    # edit here. Grew from the original 4 to 6 (coverage/few-shot), then 7 (numeric_cot).
    assert set(available("prompt")) == {
        "grounded", "minimal", "grounded_complete", "extractive",
        "grounded_coverage", "grounded_fewshot", "numeric_cot", "minimal_grounded"
    }


def test_format_chunks_numbered_in_order():
    out = format_chunks(_chunks(["alpha", "beta", "gamma"]))
    assert out == "[1] alpha\n[2] beta\n[3] gamma"           # 1-based, order preserved
    assert format_chunks([]) == ""                           # empty → empty block


def test_grounded_has_instruction_question_and_context():
    p = GroundedPromptBuilder().build("What is X?", _chunks(["ctx one", "ctx two"]))
    assert "ONLY the context" in p                           # grounding instruction
    assert "What is X?" in p                                 # the question
    assert "[1] ctx one" in p and "[2] ctx two" in p         # numbered context
    assert p.rstrip().endswith("Answer:")                    # cue for the model


def test_minimal_omits_instruction_but_keeps_context_and_question():
    p = MinimalPromptBuilder().build("What is X?", _chunks(["ctx one"]))
    assert "ONLY the context" not in p                       # no grounding instruction
    assert "What is X?" in p and "[1] ctx one" in p


def test_grounded_refusal_is_configurable():
    # default refusal present...
    assert "cannot answer" in GroundedPromptBuilder().build("q", _chunks(["c"]))
    # ...and overridable (RGB will need a specific refusal string)
    custom = GroundedPromptBuilder(refusal="NO ANSWER").build("q", _chunks(["c"]))
    assert "NO ANSWER" in custom


def test_grounded_complete_keeps_grounding_adds_thoroughness():
    # The Exp-4 variant: strict grounding (held) PLUS a completeness push (new).
    g = GroundedPromptBuilder().build("What is X?", _chunks(["ctx one"]))
    gc = GroundedCompletePromptBuilder().build("What is X?", _chunks(["ctx one"]))
    assert "ONLY the context" in gc                          # grounding preserved
    assert "cannot answer" in gc                             # refusal preserved
    assert "thorough" in gc.lower()                          # the new completeness instruction
    assert "thorough" not in g.lower()                       # ...which the baseline lacks
    # Differ ONLY by the added thoroughness — same question/context scaffold.
    assert "What is X?" in gc and "[1] ctx one" in gc


def test_grounded_complete_refusal_configurable():
    custom = GroundedCompletePromptBuilder(refusal="NO ANSWER").build("q", _chunks(["c"]))
    assert "NO ANSWER" in custom


def test_extractive_keeps_grounding_adds_quote_steer():
    # The Exp-6D variant: strict grounding (held) PLUS a stick-to-source-wording steer.
    g = GroundedPromptBuilder().build("What is X?", _chunks(["ctx one"]))
    e = ExtractivePromptBuilder().build("What is X?", _chunks(["ctx one"]))
    assert "ONLY the context" in e                           # grounding preserved
    assert "cannot answer" in e                              # refusal preserved
    assert "quote" in e.lower()                              # the new extractive instruction
    assert "quote" not in g.lower()                          # ...which the baseline lacks
    assert "What is X?" in e and "[1] ctx one" in e


def test_numeric_cot_keeps_grounding_adds_calculation_scaffold():
    # The Finance variant: strict grounding (held) PLUS a numeric chain-of-thought scaffold.
    g = GroundedPromptBuilder().build("What is X?", _chunks(["ctx one"]))
    nc = build("prompt", "numeric_cot").build("What is X?", _chunks(["ctx one"]))
    assert "ONLY the context" in nc                          # grounding preserved
    assert "cannot answer" in nc                             # refusal preserved
    assert "step by step" in nc.lower()                      # the new CoT scaffold...
    assert "calculation" in nc.lower()                       # ...and its calculation steer
    assert "step by step" not in g.lower()                   # ...which the baseline lacks
    assert "What is X?" in nc and "[1] ctx one" in nc


def test_numeric_cot_refusal_configurable():
    custom = build("prompt", "numeric_cot").__class__(refusal="NO ANSWER").build("q", _chunks(["c"]))
    assert "NO ANSWER" in custom


def test_all_satisfy_interface_and_return_str():
    # Iterate the registry (not a hard-coded list) so EVERY registered builder is exercised
    # — a new variant is covered automatically instead of silently skipping the interface check.
    for t in available("prompt"):
        b = build("prompt", t)
        assert isinstance(b, PromptBuilder), t
        out = b.build("q?", _chunks(["c"]))
        assert isinstance(out, str) and len(out) > 0, t


def test_empty_chunks_still_builds():
    # No retrieved context shouldn't crash — the prompt is just context-less.
    p = GroundedPromptBuilder().build("q?", [])
    assert "Question: q?" in p


def _run():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  ✅ {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} prompting checks passed.")


if __name__ == "__main__":
    _run()
