#!/usr/bin/env python3
"""Week 21 | ResearchRebuilt — Self-Refine: pure NumPy math (no API calls).

Paper: Madaan et al. (2023), "Self-Refine: Iterative Refinement with
Self-Feedback", NeurIPS 2023. arxiv: 2303.17651

Steps
  1. The algorithm: FEEDBACK -> REFINE loop with a stop condition (Alg. 1)
  2. Main results (Table 1): 7 tasks x 3 models, deltas computed here
  3. Feedback-quality ablation (Table 2)
  4. Diminishing returns across iterations (Figure 4, Figure 14)
  5. Toy defect-fixing model: why specific feedback wins (simulation)
  6. Why math barely improves: P(improve) = P(detect) x P(fix)
"""

from __future__ import annotations

import numpy as np
from colorama import Fore, Style, init

init(autoreset=True)

H = Fore.CYAN + Style.BRIGHT
L = Fore.YELLOW + Style.BRIGHT
G = Fore.GREEN + Style.BRIGHT
R = Fore.RED + Style.BRIGHT
D = Style.DIM
X = Style.RESET_ALL

RNG = np.random.default_rng(42)


def header(title: str) -> None:
    print(f"\n{H}{'─' * 62}")
    print(f"{H}  {title}")
    print(f"{H}{'─' * 62}{X}\n")


def bar(value: float, vmax: float, width: int = 20, ch: str = "█") -> str:
    n = int(round(width * max(value, 0) / vmax))
    return ch * n + "░" * (width - n)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — The algorithm
# ─────────────────────────────────────────────────────────────────────────────
header("STEP 1 — THE SELF-REFINE LOOP (Algorithm 1, Section 2)")

print("  One model plays three roles, with few-shot prompts and NO training:\n")
print(f"  {L}y0 = M(p_gen || x){X}                          initial generation")
print(f"  {L}fb_t = M(p_fb || x || y_t){X}                   FEEDBACK  (Eq. 2)")
print(f"  {L}y_(t+1) = M(p_refine || x || y0,fb0,...,y_t,fb_t){X}   REFINE   (Eq. 4)")
print(f"\n  {D}Stop when stop(fb_t, t) holds: a fixed step budget, or a scalar{X}")
print(f"  {D}score / 'looks good' signal extracted from the feedback itself.{X}")
print(f"  {D}Paper caps iterations at 4. Refine sees the FULL history, so it{X}")
print(f"  {D}learns from earlier mistakes instead of repeating them.{X}")


def self_refine(y0: float, detect_p: float, fix_p: float, max_iters: int,
                defects0: int, rng: np.random.Generator):
    """Toy loop. State = number of remaining defects. Returns trajectory."""
    defects = defects0
    traj = [defects]
    for _ in range(max_iters):
        found = rng.binomial(defects, detect_p)          # FEEDBACK finds some
        if found == 0:                                   # stop(): nothing to fix
            traj.append(defects)
            break
        fixed = rng.binomial(found, fix_p)               # REFINE fixes some
        defects -= fixed
        traj.append(defects)
    return traj


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Table 1
# ─────────────────────────────────────────────────────────────────────────────
header("STEP 2 — MAIN RESULTS (Table 1): BASE vs SELF-REFINE")

TABLE1 = {
    "Sentiment Reversal":    {"GPT-3.5": (8.8, 30.4),  "ChatGPT": (11.4, 43.2), "GPT-4": (3.8, 36.2)},
    "Dialogue Response":     {"GPT-3.5": (36.4, 63.6), "ChatGPT": (40.1, 59.9), "GPT-4": (25.4, 74.6)},
    "Code Optimization":     {"GPT-3.5": (14.8, 23.0), "ChatGPT": (23.9, 27.5), "GPT-4": (27.3, 36.0)},
    "Code Readability":      {"GPT-3.5": (37.4, 51.3), "ChatGPT": (27.7, 63.1), "GPT-4": (27.4, 56.2)},
    "Math Reasoning":        {"GPT-3.5": (64.1, 64.1), "ChatGPT": (74.8, 75.0), "GPT-4": (92.9, 93.1)},
    "Acronym Generation":    {"GPT-3.5": (41.6, 56.4), "ChatGPT": (27.2, 37.2), "GPT-4": (30.4, 56.0)},
    "Constrained Gen.":      {"GPT-3.5": (28.0, 37.0), "ChatGPT": (44.0, 67.0), "GPT-4": (15.0, 45.0)},
}
MODELS = ["GPT-3.5", "ChatGPT", "GPT-4"]

print(f"  {'Task':<22}{'GPT-3.5 Δ':>11}{'ChatGPT Δ':>11}{'GPT-4 Δ':>10}   GPT-4 gain")
print(f"  {'─' * 22}{'─' * 11:>11}{'─' * 11:>11}{'─' * 10:>10}   {'─' * 20}")
deltas = np.zeros((len(TABLE1), 3))
for i, (task, row) in enumerate(TABLE1.items()):
    for j, m in enumerate(MODELS):
        deltas[i, j] = row[m][1] - row[m][0]
    colour = G if deltas[i, 2] > 5 else R
    print(f"  {task:<22}{deltas[i, 0]:>+11.1f}{deltas[i, 1]:>+11.1f}{deltas[i, 2]:>+10.1f}   "
          f"{colour}{bar(deltas[i, 2], 50)}{X}")

per_model = deltas.mean(axis=0)
overall = deltas.mean()
print(f"\n  {L}Mean Δ per model:{X}  GPT-3.5 {per_model[0]:+.2f}   ChatGPT {per_model[1]:+.2f}   "
      f"GPT-4 {per_model[2]:+.2f}")
print(f"  {L}Mean Δ over all 21 cells:{X} {G}{overall:+.2f} points{X}")
print(f"  {D}Abstract says '~20% absolute on average'; the 21 Table-1 deltas average "
      f"{overall:.1f}.{X}")
best = np.unravel_index(deltas.argmax(), deltas.shape)
print(f"  {D}Largest single gain: {list(TABLE1)[best[0]]} on {MODELS[best[1]]} "
      f"({deltas[best]:+.1f}).{X}")
print(f"  {D}Stronger base model -> larger gain: Self-Refine needs a model good enough to critique.{X}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Table 2: feedback quality ablation
# ─────────────────────────────────────────────────────────────────────────────
header("STEP 3 — FEEDBACK QUALITY ABLATION (Table 2)")

TABLE2 = [
    ("Code Optimization (ChatGPT)",   27.5, 26.0, 24.8),
    ("Sentiment Reversal (ChatGPT)",  43.2, 31.2, 0.0),
    ("Acronym Generation (GPT-3.5)",  56.4, 54.0, 48.0),
]
print(f"  {'Task':<32}{'Specific':>10}{'Generic':>10}{'None':>8}")
print(f"  {'─' * 32}{'─' * 10:>10}{'─' * 10:>10}{'─' * 8:>8}")
for name, s, g, n in TABLE2:
    print(f"  {name:<32}{G}{s:>10.1f}{X}{g:>10.1f}{R}{n:>8.1f}{X}")
sent = TABLE2[1]
print(f"\n  {L}Sentiment Reversal:{X} specific {sent[1]} vs generic {sent[2]} "
      f"({sent[1] - sent[2]:+.1f}) vs none {sent[3]} ({sent[1] - sent[3]:+.1f})")
print(f"  {D}'No feedback' scores 0 on sentiment: without being told WHAT is wrong, the{X}")
print(f"  {D}model never actually reverses the sentiment. Feedback is the engine.{X}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Diminishing returns
# ─────────────────────────────────────────────────────────────────────────────
header("STEP 4 — DIMINISHING RETURNS PER ITERATION (Figure 4, Figure 14)")

FIG4 = {
    "Code Optimization": [22.0, 27.0, 27.9, 28.8],
    "Sentiment Reversal": [33.9, 34.9, 36.1, 36.8],
    "Constrained Gen.": [29.0, 40.3, 46.7, 49.7],
}
print(f"  {'Task':<22}{'y0':>7}{'y1':>7}{'y2':>7}{'y3':>7}   gain y0→y1   y1→y3")
print(f"  {'─' * 22}{'─' * 7:>7}{'─' * 7:>7}{'─' * 7:>7}{'─' * 7:>7}   {'─' * 10}   {'─' * 6}")
for task, ys in FIG4.items():
    first = ys[1] - ys[0]
    rest = ys[3] - ys[1]
    print(f"  {task:<22}{ys[0]:>7.1f}{ys[1]:>7.1f}{ys[2]:>7.1f}{ys[3]:>7.1f}   "
          f"{G}{first:>+9.1f}{X}   {rest:>+6.1f}")

gsm = [71.34, 73.39, 75.06, 75.74, 76.19]
steps = np.diff(gsm)
print(f"\n  {L}GSM-8K accuracy by iteration (Figure 14):{X}")
for t, (a, s) in enumerate(zip(gsm, [None, *steps])):
    tag = "" if s is None else f"  ({s:+.2f})"
    print(f"    iter {t}  {a:6.2f}  {G}{bar(a - 70, 7)}{X}{tag}")
ratio = steps[1:] / steps[:-1]
print(f"\n  Step-to-step ratio of gains: {np.round(ratio, 2)}  → mean {ratio.mean():.2f}")
print(f"  {D}Each step recovers roughly {ratio.mean():.0%} of the previous step's gain: geometric decay,{X}")
print(f"  {D}which is why the paper stops at 4 iterations.{X}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Toy defect model
# ─────────────────────────────────────────────────────────────────────────────
header("STEP 5 — WHY SPECIFIC FEEDBACK WINS (toy simulation, not paper data)")

print(f"  {D}Model: an output has 8 defects. Each iteration, FEEDBACK spots each remaining{X}")
print(f"  {D}defect with probability p_detect; REFINE fixes each spotted one with 0.85.{X}")
print(f"  {D}Expected remaining = 8 × (1 − p_detect × 0.85)^t.  2,000 Monte-Carlo runs.{X}\n")

FEEDBACK_TYPES = {"Specific, actionable": 0.80, "Generic ('improve it')": 0.35, "No feedback": 0.0}
FIX_P, DEFECTS0, ITERS, TRIALS = 0.85, 8, 4, 2000

print(f"  {'Feedback type':<26}{'t=0':>6}{'t=1':>7}{'t=2':>7}{'t=3':>7}{'t=4':>7}   analytic t=4")
print(f"  {'─' * 26}{'─' * 6:>6}{'─' * 7:>7}{'─' * 7:>7}{'─' * 7:>7}{'─' * 7:>7}   {'─' * 12}")
for name, p in FEEDBACK_TYPES.items():
    sims = np.zeros((TRIALS, ITERS + 1))
    for k in range(TRIALS):
        tr = self_refine(0.0, p, FIX_P, ITERS, DEFECTS0, RNG)
        tr += [tr[-1]] * (ITERS + 1 - len(tr))
        sims[k] = tr
    m = sims.mean(axis=0)
    analytic = DEFECTS0 * (1 - p * FIX_P) ** ITERS
    print(f"  {name:<26}{m[0]:>6.2f}{m[1]:>7.2f}{m[2]:>7.2f}{m[3]:>7.2f}{m[4]:>7.2f}   {analytic:>9.2f}")

print(f"\n  {D}Same shape as Table 2: specific >> generic >> none, and returns shrink each round.{X}")
print(f"  {D}Simulated t=4 sits above the analytic value because the loop obeys stop(fb_t, t):{X}")
print(f"  {D}once feedback spots nothing it halts, even if defects remain (the 'looks good' failure).{X}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Why math barely moves
# ─────────────────────────────────────────────────────────────────────────────
header("STEP 6 — WHY MATH REASONING BARELY IMPROVES (Section 3.3)")

print("  P(answer flips wrong→right) = P(feedback detects the error) × P(refine fixes it)\n")
base_acc = 0.748   # ChatGPT math base accuracy from Table 1
wrong = 1 - base_acc
print(f"  ChatGPT base accuracy {base_acc:.1%}  →  {wrong:.1%} of answers are wrong and fixable\n")
print(f"  {'P(detect)':>10}{'P(fix)':>9}{'Expected gain':>16}")
print(f"  {'─' * 10:>10}{'─' * 9:>9}{'─' * 16:>16}")
for pd, pf in [(0.01, 0.80), (0.10, 0.80), (0.50, 0.80), (1.00, 0.80)]:
    gain = wrong * pd * pf * 100
    note = "  ← 'looks good' regime: close to the paper's ≈ +0.2" if pd == 0.01 else (
        "  ← oracle detection (upper bound)" if pd == 1.0 else "")
    print(f"  {pd:>10.0%}{pf:>9.0%}{gain:>+14.2f} pts{note}")
print(f"\n  {D}Illustrative arithmetic, not paper data. Real oracle feedback gave GPT-3.5 only{X}")
print(f"  {D}+4.8 pts on math (App. H.1, Table 9): P(fix) on hard math is far below 80%, so{X}")
print(f"  {D}the 100% row is a ceiling. Both factors cap the gain, detection most of all.{X}")
print(f"  {D}The loop is only as good as the model's ability to FIND its own errors.{X}")

print(f"\n{H}{'═' * 62}")
print(f"{H}  selfrefine_math.py complete — 6 steps reproduced")
print(f"{H}{'═' * 62}{X}\n")