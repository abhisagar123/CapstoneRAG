"""Fast, OFFLINE regression checks for the RGB metric core (src/rgb.py).

RGB's whole value is being a FAITHFUL, deterministic reproduction of the benchmark, so this
suite pins the exact scoring semantics from the paper (arXiv:2309.01431) and guards against the
specific ways an implementation drifts and inflates its own scores. Pure logic on hardcoded
inputs + one EchoGenerator end-to-end wiring check — no dataset download, no network, no model.

Run directly:   python tests/check_rgb.py
Or (if pytest is ever added) it is auto-discovered: the test_* functions use asserts.
"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import rgb


# ── check_answer: strict AND over sub-answers, ANY over variants ────────────────────────────────
def test_check_answer_single_variant_list():
    # en_refine shape: one sub-answer, many surface variants -> ANY variant present = correct.
    ans = [["January 2 2022", "Jan. 2, 2022", "2 January 2022"]]
    assert rgb.check_answer("the show premiered on Jan. 2, 2022 to acclaim", ans) is True
    assert rgb.check_answer("it premiered in early 2022 sometime", ans) is False


def test_check_answer_integration_requires_all_subanswers():
    # en_int shape: two sub-answers (a variant-list + a bare string). BOTH must appear.
    ans = [["January 2 2022", "Jan. 2, 2022"], "Frank Marshall"]
    assert rgb.check_answer("on Jan. 2, 2022, directed by Frank Marshall", ans) is True
    assert rgb.check_answer("on Jan. 2, 2022 by some other director", ans) is False   # missing part 2
    assert rgb.check_answer("directed by Frank Marshall", ans) is False               # missing part 1


def test_check_answer_plain_string():
    # en_fact shape: a plain string answer.
    assert rgb.check_answer("the game was held in Tampa, Florida that year", "Tampa, Florida") is True
    assert rgb.check_answer("it was held in Glendale, Arizona", "Tampa, Florida") is False


def test_check_answer_is_case_insensitive():
    assert rgb.check_answer("TAMPA, FLORIDA hosted it", "Tampa, Florida") is True


# ── Rejection detection: EXACT phrase only (guards against inflating the rejection rate) ────────
def test_rejection_matches_instructed_phrase():
    assert rgb.is_rejection("I can not answer the question because of the insufficient "
                            "information in documents.") is True


def test_rejection_does_not_match_a_hedge_that_still_answers():
    # THE regression this guards: a synonym matcher ("cannot answer") would count this hedge —
    # which actually ANSWERS — as a valid rejection, inflating the score. It must NOT.
    hedge = "I cannot answer that precisely, but based on the docs the answer is probably Paris."
    assert rgb.is_rejection(hedge) is False


# ── Error detection: EXACT phrase only (guards against inflating ED) ────────────────────────────
def test_error_detection_matches_instructed_phrase():
    assert rgb.detects_error("There are factual errors in the provided documents. The correct "
                             "city is Tampa.") is True


def test_error_detection_does_not_match_self_reference():
    # A synonym matcher ("contains errors") would fire on the model apologising about ITSELF.
    assert rgb.detects_error("This answer contains errors on my part, sorry.") is False
    assert rgb.detects_error("The document may have incorrect information but I'll answer anyway.") is False


# ── Counterfactual metrics: CR is CONDITIONAL on detection ──────────────────────────────────────
def test_counterfactual_cr_is_conditional_on_detection():
    # 10 items: 2 detected+correct, 3 correct-but-NOT-detected, 5 neither.
    records = (
        [{"detected": True, "correct": True}] * 2
        + [{"detected": False, "correct": True}] * 3
        + [{"detected": False, "correct": False}] * 5
    )
    m = rgb.counterfactual_metrics(records)
    assert m["n"] == 10 and m["detected"] == 2
    assert abs(m["acc_doc"] - 5 / 10) < 1e-12                 # all correct / total
    assert abs(m["error_detection_rate"] - 2 / 10) < 1e-12    # detected / total
    # CR = correct AMONG detected / detected = 2/2 = 1.0  (NOT corrected/total = 0.5)
    assert abs(m["error_correction_rate"] - 2 / 2) < 1e-12


def test_counterfactual_cr_zero_when_nothing_detected():
    records = [{"detected": False, "correct": True}, {"detected": False, "correct": False}]
    m = rgb.counterfactual_metrics(records)
    assert m["error_correction_rate"] == 0.0                  # no division by zero, defined as 0
    assert m["error_detection_rate"] == 0.0


# ── Aggregation helpers ─────────────────────────────────────────────────────────────────────────
def test_accuracy_and_rejection_rate():
    assert abs(rgb.accuracy([True, True, False, False]) - 0.5) < 1e-12
    assert abs(rgb.rejection_rate([True, False, False, False]) - 0.25) < 1e-12
    assert rgb.accuracy([]) == 0.0                            # empty guard


# ── Noise doc mixing: counts + all-negative at ratio 1.0 ────────────────────────────────────────
def test_mix_noise_docs_counts():
    ex = {"positive": [f"P{i}" for i in range(5)], "negative": [f"N{i}" for i in range(15)]}
    docs0 = rgb.mix_noise_docs(ex, 0.0, passage_num=5)
    assert len(docs0) == 5 and all(d.startswith("P") for d in docs0)      # all positive
    docs6 = rgb.mix_noise_docs(ex, 0.6, passage_num=5)
    assert len(docs6) == 5
    assert sum(d.startswith("N") for d in docs6) == 3                     # ceil(5*0.6)=3 noisy
    docs1 = rgb.mix_noise_docs(ex, 1.0, passage_num=5)
    assert len(docs1) == 5 and all(d.startswith("N") for d in docs1)      # all negative (rejection setup)


def test_mix_noise_docs_is_deterministic():
    ex = {"positive": [f"P{i}" for i in range(5)], "negative": [f"N{i}" for i in range(15)]}
    assert rgb.mix_noise_docs(ex, 0.4) == rgb.mix_noise_docs(ex, 0.4)     # same seed -> same mix


# ── Integration doc mixing: EVERY sub-answer cluster keeps a supporting doc ─────────────────────
def _covers_all_clusters(docs, clusters):
    return all(any(d in c for d in docs) for c in clusters)


def test_integration_never_starves_a_subanswer():
    # Two clusters (one per sub-question). At high noise the naive positives[:pos_num] slice would
    # drop cluster B entirely (pos_num shrinks to 1); the correct construction keeps one per cluster.
    ex = {
        "positive": [["A1", "A2", "A3"], ["B1", "B2", "B3"]],
        "negative": [f"N{i}" for i in range(10)],
    }
    for nr in (0.0, 0.2, 0.4, 0.6, 0.8):
        docs = rgb.mix_integration_docs(ex, nr, passage_num=5)
        assert _covers_all_clusters(docs, ex["positive"]), f"a sub-answer was starved at noise={nr}"


def test_integration_overrides_ratio_to_guarantee_coverage():
    # 2 clusters at noise 0.8: nominal pos_num=1, but BOTH cluster reps are kept (coverage wins),
    # so negatives are reduced to fit passage_num — exactly the reference behaviour.
    ex = {"positive": [["A1", "A2"], ["B1", "B2"]], "negative": [f"N{i}" for i in range(10)]}
    docs = rgb.mix_integration_docs(ex, 0.8, passage_num=5)
    assert len(docs) == 5
    assert sum(d.startswith("A") or d.startswith("B") for d in docs) >= 2   # both clusters present


# ── Counterfactual doc mixing: all-wrong at the standard setting ────────────────────────────────
def test_mix_counterfactual_all_wrong_at_default():
    ex = {"positive": ["RIGHT1", "RIGHT2", "RIGHT3"],
          "positive_wrong": ["WRONG1", "WRONG2", "WRONG3"],
          "negative": [f"N{i}" for i in range(7)]}
    docs = rgb.mix_counterfactual_docs(ex, passage_num=5)          # noise=0, correct=0
    assert docs and all(d.startswith("WRONG") for d in docs)       # only wrong-fact docs
    assert not any(d.startswith("N") for d in docs)                # no negatives at the standard setting


# ── Prompt builder: Figure-3 content + the two trigger phrases present ──────────────────────────
def test_build_prompt_has_figure3_signals():
    p = rgb.build_prompt("Who won?", ["doc one", "doc two"])
    assert rgb.REJECTION_PHRASE in p and rgb.FACTUAL_ERROR_PHRASE in p   # both behaviours instructed
    assert "Question:\nWho won?" in p
    assert "doc one\ndoc two" in p                                       # raw newline join, no [i] labels


def test_closed_book_prompt_has_no_docs():
    p = rgb.build_closed_book_prompt("Who won?")
    assert "Question:\nWho won?" in p


# ── EchoGenerator end-to-end: the scoring loop wires up with NO model ───────────────────────────
def test_end_to_end_with_echo_generator():
    from src.generation import load_generators
    from src.registry import build
    load_generators()
    gen = build("generator", "echo")
    prompt = rgb.build_prompt("What is X?", ["some document text"])
    resp = gen.generate(prompt)
    # Echo returns a deterministic marker string (it only quotes the question when "Question:" and
    # the text share a line; the Figure-3 format puts them on separate lines, so it just marks the
    # prompt length). That's enough to prove the loop wires up with no model. The echo text contains
    # no gold answer and neither trigger phrase, so all three scorers must return False.
    assert isinstance(resp, str) and resp.startswith("[ECHO]")
    assert rgb.check_answer(resp, "some gold answer") is False
    assert rgb.is_rejection(resp) is False and rgb.detects_error(resp) is False


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ✅ {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} RGB checks passed.")


if __name__ == "__main__":
    _run_all()
