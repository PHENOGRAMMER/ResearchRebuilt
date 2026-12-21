#!/usr/bin/env python3
"""Week 22 | ResearchRebuilt — Tree of Thoughts: the mathematics (no API calls).

Paper: Yao et al. (2023), "Tree of Thoughts: Deliberate Problem Solving with Large
Language Models", NeurIPS 2023. arxiv: 2305.10601

Everything below is computed exactly (fractions + brute force) except Step 1-2,
which print the paper's reported numbers.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import tot_core as C

W = 62


def banner(n: int, title: str) -> None:
    print(f"\n{'─' * W}\n  STEP {n} — {title}\n{'─' * W}\n")


def bar(frac: float, width: int = 20) -> str:
    k = round(frac * width)
    return "█" * k + "░" * (width - k)


def step1_paper_results() -> None:
    banner(1, "GAME OF 24: THE PAPER'S RESULTS (Section 4.1, Table 2)")
    print("  Task: make 24 from four numbers using + - * / and each number once.")
    print("  Data: 1,362 games from 4nums.com sorted by human solving time; test = games 901-1,000.")
    print("  Model: GPT-4 (chat), temperature 0.7. A solution = 3 thought steps (intermediate equations).")
    print("  Success = a valid equation that equals 24 and uses each input number exactly once.\n")
    rows = [("IO prompt", 7.3), ("CoT prompt", 4.0), ("CoT-SC (k=100)", 9.0),
            ("ToT (b=1)", 45.0), ("ToT (b=5)", 74.0),
            ("IO best of 100", 33.0), ("CoT best of 100", 49.0)]
    print(f"  {'Method':<18}{'Success':>9}")
    print(f"  {'─' * 18}{'─' * 9}")
    for name, s in rows:
        print(f"  {name:<18}{s:>8.1f}%  {bar(s / 100)}")
    io, cot, sc, t5 = 7.3, 4.0, 9.0, 74.0
    print(f"\n  CoT is WORSE than plain IO ({cot}% vs {io}%). Sampling 100 CoT paths and voting only reaches {sc}%.")
    print(f"  ToT (b=5) solves {t5 / cot:.1f}x as many games as CoT and {t5 / sc:.1f}x as many as CoT-SC.")
    print("  Breadth matters: b=1 (greedy, no backtracking) = 45%; b=5 = 74%.")
    print("  Error analysis (Fig. 3b): ~60% of CoT samples had already failed after the FIRST step.")


def step2_cost() -> None:
    banner(2, "WHAT DOES THE EXTRA SEARCH COST? (Appendix B.3, Table 7)")
    rows = [("IO (best of 100)", 1.8, 1.0, 0.13, 33), ("CoT (best of 100)", 6.7, 2.2, 0.47, 49),
            ("ToT", 5.5, 1.4, 0.74, 74)]
    print(f"  {'Method':<20}{'Gen tok':>9}{'Prompt tok':>12}{'$/case':>9}{'Success':>9}{'$ per solved':>14}")
    print(f"  {'─' * 20}{'─' * 9}{'─' * 12}{'─' * 9}{'─' * 9}{'─' * 14}")
    for name, g, p, d, s in rows:
        print(f"  {name:<20}{g:>8.1f}k{p:>11.1f}k{d:>9.2f}{s:>8d}%{d / (s / 100):>14.2f}")
    print("\n  Dollars per SOLVED case is computed here (cost / success rate), not reported by the paper.")
    print("  ToT's 5.5k completion tokens are close to 100 CoT trials (6.7k), yet it solves 74% vs 49%:")
    print("  at similar token spend, structured search beats blind resampling. IO best-of-100 is the")
    print("  cheapest per solved case but tops out at 33%.")


def step3_search_space() -> None:
    banner(3, "THE SEARCH SPACE (exact counts)")
    sizes = C.search_space()
    total = 1
    for s in sizes:
        total *= s
    print("  One step = pick two numbers, then one of 6 results: a+b, a*b, a-b, b-a, a/b, b/a.")
    print(f"  Candidate steps per depth for 4 numbers: {' x '.join(map(str, sizes))}  "
          f"(4 numbers -> 3 -> 2 -> 1)")
    print(f"  Ordered paths to a single number: {total:,}.")
    print("  Distinct states (unordered number multisets) shrink once duplicates merge:\n")
    print(f"  {'Hand':<16}{'after step 1':>14}{'after step 2':>14}{'after step 3':>14}")
    print(f"  {'─' * 16}{'─' * 14}{'─' * 14}{'─' * 14}")
    for hand in [(3, 3, 8, 8), (1, 5, 5, 5), (4, 4, 6, 8)]:
        level = {tuple(sorted(Fraction(n) for n in hand))}
        counts = []
        for _ in range(3):
            nxt = set()
            for state in level:
                for i, j in itertools.combinations(range(len(state)), 2):
                    rest = [state[k] for k in range(len(state)) if k not in (i, j)]
                    a, b = state[i], state[j]
                    res = {a + b, a * b, a - b, b - a}
                    if b != 0:
                        res.add(a / b)
                    if a != 0:
                        res.add(b / a)
                    nxt |= {tuple(sorted(rest + [r])) for r in res}
            level = nxt
            counts.append(len(level))
        print(f"  {' '.join(map(str, hand)):<16}{counts[0]:>14,}{counts[1]:>14,}{counts[2]:>14,}")
    print("\n  ToT never walks all of it. BFS keeps only the b best states per step, so the candidates")
    print("  it must score are at most:")
    for b in (1, 5):
        mx = sizes[0] + b * sizes[1] + b * sizes[2]
        print(f"    b={b}:  {sizes[0]} + {b}x{sizes[1]} + {b}x{sizes[2]} = {mx} candidate steps  "
              f"(vs {total:,} for exhaustive search)")


def step4_dead_ends() -> None:
    banner(4, "WHY LEFT-TO-RIGHT DECODING FAILS: DEAD-END FIRST STEPS (exact)")
    rows = C.ranked()
    solv = [tuple(r["nums"]) for r in rows if r["n_solutions"]]
    uniq = C.pool("unique")
    hard = C.pool("fraction")

    def viable_share(hand) -> tuple[int, int]:
        st = set()
        nums = [Fraction(n) for n in hand]
        for i, j in itertools.combinations(range(4), 2):
            rest = [nums[k] for k in range(4) if k not in (i, j)]
            a, b = nums[i], nums[j]
            res = {a + b, a * b, a - b, b - a}
            if b != 0:
                res.add(a / b)
            if a != 0:
                res.add(b / a)
            st |= {tuple(sorted(rest + [r])) for r in res}
        return sum(1 for s in st if C.reachable(s)), len(st)

    def summarise(hands):
        v = [viable_share(h) for h in hands]
        return sum(a / b for a, b in v) / len(v), sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)

    print("  For each solvable hand, list every DISTINCT state a first step can lead to, and check")
    print("  by brute force whether 24 is still reachable from it. A first step that leaves an")
    print("  unreachable state is a dead end: nothing after it can recover.\n")
    print(f"  {'Hands':<40}{'count':>7}{'distinct 1st-step states':>26}{'still viable':>14}")
    print(f"  {'─' * 40}{'─' * 7}{'─' * 26}{'─' * 14}")
    for name, hands in (("all solvable hands", solv), ("hands with ONE solution (our default)", uniq),
                        ("hands needing a fraction (extreme)", hard)):
        share, v, n = summarise(hands)
        print(f"  {name:<40}{len(hands):>7}{n:>26.1f}{share:>13.0%}")
    share_all, _, _ = summarise(solv)
    share_uniq, vu, nu = summarise(uniq)
    print(f"\n  A solver that picked uniformly among the distinct first-step states would land in a dead end")
    print(f"  {1 - share_all:.0%} of the time on an average hand and {1 - share_uniq:.0%} of the time on the")
    print(f"  one-solution hands (on average only {vu:.1f} of {nu:.1f} distinct first-step states stay viable).")
    print("  This is arithmetic, not a model: a real model picks better than random, but every")
    print("  committed step it takes without a lookahead has this much room to go wrong.")


def step5_puzzles() -> None:
    banner(5, "OUR TEST SET (paper's 4nums.com games 901-1,000 are not available offline)")
    rows = C.ranked()
    solv = [r for r in rows if r["n_solutions"]]
    hard = [r for r in rows if r["needs_fraction"]]
    uniq = [r for r in rows if r["n_solutions"] == 1]
    print(f"  Hands of four numbers from 1..13 (repeats allowed): {len(rows):,}")
    print(f"  Solvable: {len(solv):,}   <- the paper reports 1,362 games, so the universes match")
    print(f"  Hands with exactly ONE solution: {len(uniq)}   <- default pool, a seeded sample of these")
    print(f"  Hands where EVERY solution needs a fractional step: {len(hard)}   <- TOT_SET=fraction\n")
    print("  A hand with one solution leaves no slack: a single wrong step is fatal. The 16 below are")
    print("  the extreme end: the only way through is a non-integer, e.g. 3 3 8 8 -> 8 / (3 - 8/3).\n")
    print(f"  {'Hand':<14}{'# solutions':>12}   Solution")
    print(f"  {'─' * 14}{'─' * 12}   {'─' * 26}")
    for r in hard:
        print(f"  {' '.join(map(str, r['nums'])):<14}{r['n_solutions']:>12}   {r['example']} = 24")
    default = C.pick_problems(10, 7, "unique")
    print("\n  Default run (a seeded sample, seed 7, of 10 hands from the one-solution pool):")
    for h in default:
        print(f"    {' '.join(map(str, h))}")
    print("\n  Hardness here is structural (few solutions / fractions), not 'human solving time' like the paper's")
    print("  ordering, so numbers will not match the paper's. The comparison that carries over is")
    print("  the ORDER of the methods, not the absolute success rates.")


def step6_findings() -> None:
    banner(6, "THE REST OF THE PAPER (not rebuilt here)")
    print("  Creative Writing (Sec. 4.2): GPT-4 coherency score ToT 7.56 vs CoT 6.93 vs IO 6.19;")
    print("    humans preferred ToT over CoT in 41 of 100 pairs (CoT over ToT in 21, 38 similar).")
    print("  Mini Crosswords (Sec. 4.3, Table 3), letter / word / game success:")
    print("    IO 38.7 / 14 / 0   CoT 40.6 / 15.6 / 1   ToT 78 / 60 / 20 (4 of 20 games solved).")
    print("  ToT's ingredients: (1) propose thoughts, (2) have the LM score states as")
    print("  sure / maybe / impossible, (3) search with BFS or DFS and prune.")


def main() -> None:
    step1_paper_results()
    step2_cost()
    step3_search_space()
    step4_dead_ends()
    step5_puzzles()
    step6_findings()
    print(f"\n{'═' * W}\n  tot_math.py complete — 6 steps reproduced\n{'═' * W}\n")


if __name__ == "__main__":
    main()