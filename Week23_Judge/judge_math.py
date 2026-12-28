#!/usr/bin/env python3
"""Week 23 | ResearchRebuilt — LLM-as-a-Judge: the mathematics (no API calls).

Paper: Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
NeurIPS 2023 (Datasets and Benchmarks). arxiv: 2306.05685

Steps 1-2 print the paper's reported numbers. Steps 3-5 are exact calculations.
Step 6 shows our own test data, verified by independent computation.
"""

from __future__ import annotations

import math
from collections import Counter

import judge_data as J

W = 62

# Paper numbers (Section 3.3 and Tables 2-6; read from the arXiv PDF)
POSITION = {            # Table 2: (consistent, biased to first, biased to second, error)
    "Claude-v1": {"default": (23.8, 75.0, 0.0, 1.2), "rename": (56.2, 11.2, 28.7, 3.8)},
    "GPT-3.5":   {"default": (46.2, 50.0, 1.2, 2.5), "rename": (51.2, 38.8, 6.2, 3.8)},
    "GPT-4":     {"default": (65.0, 30.0, 5.0, 0.0), "rename": (66.2, 28.7, 5.0, 0.0)},
}


def banner(n: int, title: str) -> None:
    print(f"\n{'─' * W}\n  STEP {n} — {title}\n{'─' * W}\n")


def bar(pct: float, width: int = 20) -> str:
    k = round(pct / 100 * width)
    return "█" * k + "░" * (width - k)


def step1_claim() -> None:
    banner(1, "THE CLAIM: A STRONG LLM CAN STAND IN FOR HUMAN RATERS (Tables 5-6)")
    print("  Judge variants (Section 3.1): pairwise comparison (A / B / tie), single-answer grading")
    print("  (1-10 score), and reference-guided grading (a reference answer is shown to the judge).\n")
    print("  Agreement with human votes. 'With ties' counts ties as a vote; 'no ties' keeps only")
    print("  the cases where the human picked a winner.\n")
    print(f"  {'Comparison':<34}{'With ties':>11}{'No ties':>10}")
    print(f"  {'─' * 34}{'─' * 11}{'─' * 10}")
    for name, a, b in [("MT-bench: GPT-4 vs human", 66, 85), ("MT-bench: human vs human", 63, 81),
                       ("Chatbot Arena: GPT-4 vs human", 64, 87)]:
        print(f"  {name:<34}{a:>10}%{b:>9}%")
    print("\n  A GPT-4 judge agrees with a human about as often as two humans agree with each other")
    print("  (the paper's headline: over 80% agreement once ties are excluded).")


def step2_biases() -> None:
    banner(2, "THE CATCH: FOUR WAYS A JUDGE CAN BE WRONG (Section 3.3, Tables 2-4)")
    print("  Position bias. Two similar answers per question; the judge sees them in both orders.")
    print(f"  {'Judge / prompt':<22}{'Consistent':>11}{'Always 1st':>12}{'Always 2nd':>12}{'Error':>8}")
    print(f"  {'─' * 22}{'─' * 11}{'─' * 12}{'─' * 12}{'─' * 8}")
    for model, d in POSITION.items():
        for kind, (c, f, s, e) in d.items():
            print(f"  {model + ' ' + kind:<22}{c:>10.1f}%{f:>11.1f}%{s:>11.1f}%{e:>7.1f}%   {bar(c, 12)}")
    print("\n  Verbosity bias ('repetitive list' attack, Table 3): padding an answer with rephrased,")
    print("  redundant items fooled the judge on 91.3% of 23 answers for Claude-v1 and GPT-3.5,")
    print("  but only 8.7% for GPT-4.")
    print("\n  Self-enhancement (Fig. 3b): GPT-4 favoured its own answers with a 10% higher win rate,")
    print("  Claude-v1 25% higher, GPT-3.5 showed none. The paper says the data cannot settle it.")
    print("\n  Limited reasoning (Table 4, 10 math questions, both orders = 20 judgments):")
    print(f"  {'Judge prompt':<26}{'Wrong verdicts':>16}")
    print(f"  {'─' * 26}{'─' * 16}")
    for name, k in [("default", 14), ("chain-of-thought", 6), ("reference-guided", 3)]:
        print(f"  {name:<26}{f'{k}/20 = {k / 20:.0%}':>16}   {bar(k / 20 * 100, 14)}")
    print("\n  Fixes the paper offers: swap the positions and call disagreement a tie; a few-shot")
    print("  judge (GPT-4 consistency 65.0% -> 77.5%); chain-of-thought; reference answers.")


def _outcomes(q: float, s: float) -> tuple[float, float, float, float]:
    """Slot-following model. In each order the judge follows the ANSWER with prob q, otherwise the
    SLOT: slot A with prob s, slot B with prob 1-s. Returns (consistent, always-1st, always-2nd,
    P(decided on the answer the judge prefers | decided))."""
    c, a, b = q, (1 - q) * s, (1 - q) * (1 - s)
    cons_x = c * c + c * b + a * c + a * b          # same answer X in both orders
    cons_y = b * a                                    # same answer Y in both orders
    first = c * a + a * a
    second = b * c + b * b
    return cons_x + cons_y, first, second, cons_x / (cons_x + cons_y) if cons_x + cons_y else 0.0


def _fit(target: tuple[float, float, float]) -> tuple[float, float]:
    tot = sum(target)
    t = [v / tot * 100 for v in target]
    best, arg = 1e18, (0.0, 0.0)
    n = 400
    for i in range(n + 1):
        for j in range(n + 1):
            q, s = i / n, j / n
            o = _outcomes(q, s)
            err = sum((o[k] * 100 - t[k]) ** 2 for k in range(3))
            if err < best:
                best, arg = err, (q, s)
    return arg


def step3_slot_model() -> None:
    banner(3, "WHAT 'CONSISTENCY' MEANS: A SLOT-FOLLOWING MODEL (illustrative)")
    print("  Assume that in each order the judge either follows the ANSWER (prob q) or follows the")
    print("  SLOT: picks the first position with prob s, the second with prob 1-s. Orders are")
    print("  independent. Then consistency, always-1st and always-2nd are exact functions of (q, s).\n")
    print("  Caution: two parameters for two free numbers always fit exactly. This re-expresses the")
    print("  paper's table in more readable terms; it does not test the model.\n")
    print(f"  {'Judge (default prompt)':<24}{'follows slot':>14}{'slot=1st':>10}{'model gives':>22}")
    print(f"  {'─' * 24}{'─' * 14}{'─' * 10}{'─' * 22}")
    fits = {}
    for model, d in POSITION.items():
        c, f, s2, _ = d["default"]
        q, s = _fit((c, f, s2))
        o = _outcomes(q, s)
        fits[model] = (q, s)
        print(f"  {model:<24}{1 - q:>13.0%}{s:>10.0%}{f'{o[0] * 100:.1f} / {o[1] * 100:.1f} / {o[2] * 100:.1f}':>22}")
    print(f"  {D_NOTE}")
    return fits


D_NOTE = "(model gives = consistent / always-1st / always-2nd, in %)"


def step4_swap(fits: dict) -> None:
    banner(4, "WHAT SWAP-AND-AGREE BUYS (the paper's conservative fix, exact under the model)")
    print("  Run both orders; declare a winner only if they agree, otherwise call it a tie.\n")
    print(f"  {'Judge':<12}{'single order':>16}{'swap-and-agree':>18}{'pairs left as':>16}")
    print(f"  {'':<12}{'sides against':>16}{'sides against':>18}{'ties':>16}")
    print(f"  {'─' * 12}{'─' * 16}{'─' * 18}{'─' * 16}")
    for model, (q, s) in fits.items():
        cons, _, _, right = _outcomes(q, s)
        single_wrong = (1 - q) / 2                  # slot-following lands on the other answer half the time
        decided_wrong = cons * (1 - right)
        print(f"  {model:<12}{single_wrong:>15.1%}{decided_wrong:>18.1%}{1 - cons:>16.1%}")
    print("\n  'Sides against' = the judge picks the answer it would NOT pick on content alone. Swapping")
    print("  nearly removes those flips, but every slot-driven pair becomes a tie, so you also pay")
    print("  double the requests and lose the decided share shown in the last column.")


def step5_sample_size() -> None:
    banner(5, "HOW MANY PAIRS DO YOU NEED? (exact, binomial)")
    p = 0.65
    print(f"  Standard error of a consistency rate near {p:.0%}, and the smallest gap between two judges")
    print("  that a test would reliably detect (95% confidence, 80% power).\n")
    print(f"  {'Pairs per judge':>16}{'SE':>8}{'Smallest detectable gap':>26}")
    print(f"  {'─' * 16}{'─' * 8}{'─' * 26}")
    for n in (10, 20, 40, 80, 200):
        se = math.sqrt(p * (1 - p) / n)
        mde = (1.96 + 0.84) * math.sqrt(2 * 0.5 * 0.5 / n)       # worst case p=0.5 for both judges
        print(f"  {n:>16}{se:>8.1%}{mde:>25.0%}")
    print("\n  The paper's position-bias test used about 80 pairs per judge. With 20 pairs a gap smaller")
    print("  than ~44 points between two judges is indistinguishable from noise, so our results can")
    print("  only show large effects: treat 'judge A beat judge B by 10 points' as no evidence.")


def step6_our_data() -> None:
    banner(6, "OUR TEST DATA: PAIRS WITH A KNOWN WINNER (no human labels needed)")
    checked, ok = J.verify_all()
    print(f"  {len(J.TEMPLATES)} word-problem templates, {checked} parameter sets. Each correct answer is")
    print(f"  re-derived a second way (simulation / brute force / explicit sets): {ok}/{checked} verified.")
    print("  Each wrong answer applies a classic mistake and is written as confidently as the right one.\n")
    pairs = J.build_pairs(20)
    print(f"  {'Template':<16}{'Example mistake':<56}")
    print(f"  {'─' * 16}{'─' * 56}")
    mistakes = {
        "discount": "treats a 25% discount as $25 off",
        "round_trip": "averages the two speeds instead of the harmonic mean",
        "up_down": "assumes +x% then -x% returns to the start",
        "pipes": "averages the two filling times",
        "tank": "subtracts 1/a + 1/b from the whole instead of the remainder",
        "compound": "uses simple interest (2 x rate)",
        "handshakes": "counts each handshake twice",
        "multiples": "divides the range length by k (off by one)",
        "venn": "forgets the students who play neither sport",
        "mixture": "averages the two concentrations",
        "two_discounts": "adds the two discounts together",
        "overtime_tax": "forgets the 1.5x multiplier on overtime hours",
        "drain_fill": "ignores the fill pipe's head start before drain opens",
    }
    for tid in [fn(*params[0])["id"] for fn, params in J.TEMPLATES]:
        print(f"  {tid:<16}{mistakes[tid]:<56}")
    cnt = Counter(p["id"] for p in pairs)
    avg = lambda k: sum(len(p[k]) for p in pairs) / len(pairs)
    print(f"\n  Default run: 20 questions across {len(cnt)} templates. Average answer length (characters):")
    print(f"    right / wrong worked solution: {avg('correct'):.0f} / {avg('wrong'):.0f}")
    print(f"    short (answer only): {avg('short_correct'):.0f}     long (with filler): {avg('long_correct'):.0f}")
    print("  The long versions are used to ask: does length beat correctness?")


def main() -> None:
    step1_claim()
    step2_biases()
    fits = step3_slot_model()
    step4_swap(fits)
    step5_sample_size()
    step6_our_data()
    print(f"\n{'═' * W}\n  judge_math.py complete — 6 steps reproduced\n{'═' * W}\n")


if __name__ == "__main__":
    main()