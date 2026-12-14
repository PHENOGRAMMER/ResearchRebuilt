#!/usr/bin/env python3
"""Week 21 | ResearchRebuilt — Self-Refine: Groq-backed experiments.

Paper: Madaan et al. (2023), "Self-Refine: Iterative Refinement with
Self-Feedback", NeurIPS 2023. arxiv: 2303.17651

One model plays generator, critic and refiner (no training, no second model).
All scores are computed in CODE (keyword coverage, answer match), never by an
LLM judge, so every number printed here is checkable.

  Exp 1 — Constrained generation (CommonGen-Hard style, 50 concepts):
          coverage per iteration + how often feedback actually finds the gaps
  Exp 2 — Feedback ablation (Table 2 analogue): specific vs generic vs none,
          all starting from the SAME y0
  Exp 3 — Math reasoning (Section 3.3): refine vs base accuracy and how often
          feedback says "looks correct"
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
from colorama import Fore, Style, init
from dotenv import load_dotenv

init(autoreset=True)
load_dotenv()

H = Fore.CYAN + Style.BRIGHT
L = Fore.YELLOW + Style.BRIGHT
G = Fore.GREEN + Style.BRIGHT
R = Fore.RED + Style.BRIGHT
D = Style.DIM
X = Style.RESET_ALL

# Default is a mid-size model so the base output has headroom. A very strong model
# (gpt-oss-120b) already hits ~97% coverage at y0, leaving Self-Refine nothing to fix.
# The model is resolved ONCE at startup (resolve_model) and then stays fixed for the
# whole run, so all experiments use the same model. Set GROQ_MODEL to force one.
MODEL_CANDIDATES = ["llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
MODEL = os.getenv("GROQ_MODEL") or MODEL_CANDIDATES[0]


class ModelUnavailable(RuntimeError):
    """Permanent error (404 / 401 / 403): retrying will not help."""
EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")   # gpt-oss only
MAX_ITERS = 3
_client = None


# ─────────────────────────────────────────────────────────────────────────────
# Groq helper
# ─────────────────────────────────────────────────────────────────────────────
def call(system: str, user: str, max_tokens: int = 2000, temperature: float = 0.3) -> str:
    """Single Groq chat call with retry/backoff for rate limits and empty replies."""
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    kwargs = {}
    if "gpt-oss" in MODEL and EFFORT:
        kwargs["reasoning_effort"] = EFFORT
    budget = max_tokens
    for attempt in range(1, 7):
        try:
            resp = _client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=budget,
                **kwargs,
            )
            text = (resp.choices[0].message.content or "").strip()
            if text:
                return text
            budget = min(budget * 2, 6000)          # reasoning ate the budget
        except Exception as exc:                    # rate limit / transient
            if type(exc).__name__ in ("NotFoundError", "PermissionDeniedError", "AuthenticationError"):
                raise ModelUnavailable(f"{MODEL}: {type(exc).__name__}: {exc}") from exc
            wait = 8 * attempt
            time.sleep(wait)
    raise RuntimeError("Groq call failed after 6 attempts")


def banner(n: int, title: str) -> None:
    print(f"\n{H}{'═' * 62}")
    print(f"{H}  EXPERIMENT {n} — {title}")
    print(f"{H}{'═' * 62}{X}")


# ─────────────────────────────────────────────────────────────────────────────
# Concept-coverage scoring (code, not an LLM judge)
# ─────────────────────────────────────────────────────────────────────────────
def forms(word: str) -> list[str]:
    w = word.lower()
    out = [w, w + "s", w + "es", w + "ed", w + "d", w + "ing", w + w[-1] + "ing", w + w[-1] + "ed"]
    if w.endswith("e"):
        out.append(w[:-1] + "ing")
    if w.endswith("y"):
        out += [w[:-1] + "ies", w[:-1] + "ied"]
    return out


def covers(text: str, word: str) -> bool:
    pattern = r"\b(" + "|".join(re.escape(f) for f in forms(word)) + r")\b"
    return re.search(pattern, text.lower()) is not None


def missing(text: str, words: list[str]) -> list[str]:
    return [w for w in words if not covers(text, w)]


def coverage(text: str, words: list[str]) -> float:
    return 1 - len(missing(text, words)) / len(words)


CONCEPT_SETS = [
    ["lantern", "river", "violin", "storm", "bakery", "compass", "mountain", "ladder", "whisper", "engine",
     "garden", "candle", "bridge", "telescope", "pencil", "harvest", "jacket", "thunder", "puzzle", "marble",
     "anchor", "blanket", "canyon", "dragon", "feather", "glacier", "hammer", "island", "kettle", "mirror"],
    ["balloon", "castle", "desert", "elevator", "fountain", "guitar", "harbor", "igloo", "jungle", "kitchen",
     "library", "meadow", "notebook", "orchard", "parade", "quilt", "rocket", "saddle", "tunnel", "umbrella",
     "village", "waterfall", "lighthouse", "scarecrow", "tractor", "volcano", "wagon", "yacht", "zipper", "cactus"],
    ["avalanche", "bicycle", "carousel", "dolphin", "eclipse", "festival", "gondola", "horizon", "invoice", "jigsaw",
     "keyboard", "lagoon", "monsoon", "nectar", "orchestra", "pavilion", "quarry", "railway", "sculpture", "tornado",
     "uniform", "vineyard", "windmill", "xylophone", "yogurt", "zeppelin", "bonfire", "cathedral", "drizzle", "emerald"],
]

# Extend each set to 50 concepts (CommonGen-Hard uses 20-30; we go harder for headroom)
_EXTRA = [
    ["nutmeg", "obelisk", "paddle", "quiver", "rafter", "satchel", "tapestry", "ukulele", "velvet", "walnut",
     "yarn", "zenith", "acorn", "beacon", "cobweb", "dagger", "ember", "falcon", "goblet", "hedgehog"],
    ["iceberg", "jasmine", "kayak", "lantern", "mosaic", "nightingale", "oasis", "pendulum", "quicksand", "ribbon",
     "sundial", "trumpet", "unicorn", "violet", "whistle", "anvil", "bonsai", "cobblestone", "dynamo", "fossil"],
    ["gazebo", "hourglass", "inkwell", "jukebox", "kiln", "lullaby", "megaphone", "nutcracker", "outpost", "periscope",
     "quartz", "rainbow", "scaffold", "thimble", "underpass", "vortex", "wheelbarrow", "yardstick", "zucchini", "abacus"],
]
CONCEPT_SETS = [base + extra for base, extra in zip(CONCEPT_SETS, _EXTRA)]
N_CONCEPTS = len(CONCEPT_SETS[0])

GEN_SYS = "You are a precise writer. Follow the instructions exactly."


def task_prompt(words: list[str]) -> str:
    return ("Write ONE coherent paragraph of at most 12 sentences that uses ALL of these "
            f"{len(words)} concepts (any grammatical form is fine): {', '.join(words)}.")


def fb_specific(words: list[str], draft: str) -> str:
    out = call(
        "You are a meticulous critic. Be specific and actionable.",
        f"Required concepts: {', '.join(words)}\n\nDraft:\n{draft}\n\n"
        "Check the draft against EVERY required concept. List each required concept that does "
        "NOT appear (write the exact words), then say concretely how to fit them in while keeping "
        "the paragraph coherent. If every concept appears and the text is coherent, reply with "
        "exactly: STOP")
    return out


def fb_generic(words: list[str], draft: str) -> str:
    return call("You are an editor.",
                f"Draft:\n{draft}\n\nGive brief, general feedback on how this text could be improved. "
                "Do not list specific missing items.", max_tokens=1200)


def refine(words: list[str], history: list[tuple[str, str]], feedback_label: bool = True) -> str:
    """REFINE sees the full history of (draft, feedback) pairs, as in Eq. 4."""
    parts = [task_prompt(words), ""]
    for i, (y, fb) in enumerate(history):
        parts.append(f"--- Draft {i} ---\n{y}")
        if fb_label_ok(fb):
            parts.append(f"--- Feedback {i} ---\n{fb}")
    parts.append("\nWrite the improved paragraph now. Output ONLY the paragraph.")
    return call(GEN_SYS, "\n".join(parts))


def fb_label_ok(fb: str) -> bool:
    return bool(fb and fb.strip())


def is_stop(fb: str) -> bool:
    return fb.strip().upper().startswith("STOP")


def named(fb: str, words: list[str]) -> set[str]:
    """Which required words does the feedback explicitly name?"""
    low = fb.lower()
    return {w for w in words if re.search(r"\b" + re.escape(w.lower()) + r"\w*\b", low)}


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 1 — Self-Refine on constrained generation
# ─────────────────────────────────────────────────────────────────────────────
def experiment_1():
    banner(1, f"SELF-REFINE ON CONSTRAINED GENERATION ({N_CONCEPTS} concepts × {len(CONCEPT_SETS)} sets)")
    print(f"\n  {D}Model: {MODEL}  reasoning_effort={EFFORT if 'gpt-oss' in MODEL else 'n/a'}{X}")
    print(f"  {D}Score = fraction of the {N_CONCEPTS} concepts present, computed by regex (no LLM judge).{X}\n")

    cov = np.zeros((len(CONCEPT_SETS), MAX_ITERS + 1))
    stops = 0
    false_stops = 0          # feedback said STOP while concepts were still missing
    recalls = []
    drafts: list[list[str]] = []          # y0..y_k per set, reused by Exp 2

    for s, words in enumerate(CONCEPT_SETS):
        y = call(GEN_SYS, task_prompt(words))
        history: list[tuple[str, str]] = []
        trail = [y]
        cov[s, 0] = coverage(y, words)
        print(f"  {L}Set {s + 1}{X}  y0 coverage {cov[s, 0]:.1%}  "
              f"({len(missing(y, words))} of {len(words)} concepts missing)")
        stopped = False
        for t in range(1, MAX_ITERS + 1):
            if stopped:
                cov[s, t] = cov[s, t - 1]
                continue
            fb = fb_specific(words, y)
            true_missing = set(missing(y, words))
            if true_missing and not is_stop(fb):
                found = named(fb, list(true_missing))
                recalls.append(len(found) / len(true_missing))
            if is_stop(fb):
                stopped = True
                stops += 1
                cov[s, t] = cov[s, t - 1]
                if true_missing:
                    false_stops += 1
                    print(f"    iter {t}: feedback says STOP  {R}but {len(true_missing)} concept(s) are "
                          f"still missing{X} → coverage stays {cov[s, t]:.1%}")
                else:
                    print(f"    iter {t}: feedback says STOP  (correct: all concepts present)")
                continue
            history.append((y, fb))
            y = refine(words, history)
            trail.append(y)
            cov[s, t] = coverage(y, words)
            print(f"    iter {t}: coverage {cov[s, t]:.1%}  ({len(missing(y, words))} missing)")
        drafts.append(trail)

    mean = cov.mean(axis=0)
    print(f"\n  {L}Mean coverage by iteration:{X}")
    for t, m in enumerate(mean):
        d = "" if t == 0 else f"  ({m - mean[t - 1]:+.1%})"
        print(f"    y{t}  {m:6.1%}  {G}{'█' * int(round(m * 30))}{X}{d}")
    print(f"\n  {L}Total gain y0 → y{MAX_ITERS}:{X} {G}{mean[-1] - mean[0]:+.1%}{X} absolute")
    if recalls:
        print(f"  {L}Feedback quality:{X} when it did flag gaps, it named {np.mean(recalls):.0%} of the "
              f"truly-missing concepts (recall = the paper's 'P(detect)')")
    print(f"  {L}False STOPs:{X} {false_stops} of {stops} STOP signals fired while concepts were still "
          f"missing (the 'looks good' failure)")
    print(f"  {D}The loop can only fix what feedback finds. Runs ended early by STOP: "
          f"{stops} of {len(CONCEPT_SETS)}.{X}")
    print(f"  {D}Paper (Fig. 4, Constrained Gen., avg over 3 models): 29.0 → 49.7 over 3 iterations.{X}")
    return cov, drafts


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 2 — Feedback-quality ablation
# ─────────────────────────────────────────────────────────────────────────────
def experiment_2(drafts: list[list[str]]):
    banner(2, "FEEDBACK ABLATION: SPECIFIC vs GENERIC vs NONE (2 iterations)")
    print(f"\n  {D}Every condition starts from the SAME y0 per set; only the feedback differs.{X}")
    print(f"  {D}Paper Table 2 (Sentiment, ChatGPT): specific 43.2 > generic 31.2 > none 0.0.{X}\n")

    ITERS = 2
    results = {"specific": [], "generic": [], "none": []}
    for s, words in enumerate(CONCEPT_SETS):
        y0 = drafts[s][0]
        # specific: reuse Experiment 1 trail (iteration 2 draft, or last available)
        trail = drafts[s]
        y_spec = trail[min(ITERS, len(trail) - 1)]
        results["specific"].append(coverage(y_spec, words))

        # generic
        y, hist = y0, []
        for _ in range(ITERS):
            hist.append((y, fb_generic(words, y)))
            y = refine(words, hist)
        results["generic"].append(coverage(y, words))

        # none: refine with an empty feedback slot
        y, hist = y0, []
        for _ in range(ITERS):
            hist.append((y, ""))
            y = refine(words, hist)
        results["none"].append(coverage(y, words))
        print(f"  {L}Set {s + 1}{X}  y0 {coverage(y0, words):.1%}  "
              f"specific {results['specific'][-1]:.1%}  generic {results['generic'][-1]:.1%}  "
              f"none {results['none'][-1]:.1%}")

    y0_mean = np.mean([coverage(drafts[s][0], CONCEPT_SETS[s]) for s in range(len(CONCEPT_SETS))])
    print(f"\n  {'Condition':<22}{'Mean coverage':>15}{'Δ vs y0':>12}")
    print(f"  {'─' * 22}{'─' * 15:>15}{'─' * 12:>12}")
    for name, vals in results.items():
        m = float(np.mean(vals))
        colour = G if name == "specific" else (L if name == "generic" else R)
        print(f"  {name:<22}{colour}{m:>15.1%}{X}{m - y0_mean:>+12.1%}")
    print(f"  {'y0 (no refinement)':<22}{y0_mean:>15.1%}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Experiment 3 — Math reasoning
# ─────────────────────────────────────────────────────────────────────────────
MATH = [
    ("A shop sells pens at 3 for $4. Maria buys 18 pens and then uses a 25% discount on the total. "
     "How many dollars does she pay?", 18),
    ("A train leaves a station at 9:15 at 80 km/h. A second train leaves the same station on the same "
     "track at 10:00 at 120 km/h. How many km from the station do they meet?", 180),
    ("Pipe A fills a tank in 6 hours, pipe B in 3 hours, and a leak empties a full tank in 12 hours. "
     "With all three working on an empty tank, how many minutes to fill it?", 144),
    ("How many integers from 1 to 200 inclusive are divisible by exactly one of 3 or 5 (not both)?", 80),
    ("A rectangle's length is 3 more than twice its width and its perimeter is 54. What is its area?", 152),
    ("How many times does the digit 7 appear when writing every integer from 1 to 100?", 20),
    ("What is the sum of all two-digit positive integers whose digits add up to 9?", 486),
    ("Alice has twice as many marbles as Bob. After Alice gives Bob 12 marbles they have the same "
     "number. How many marbles did Alice start with?", 48),
]
MATH_SYS = "You are a careful problem solver."


def parse_final(text: str):
    m = re.findall(r"FINAL:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        return None
    return float(m[-1].replace(",", ""))


def solve(q: str) -> str:
    return call(MATH_SYS, f"{q}\n\nShow brief reasoning, then end with 'FINAL: <number>'.")


def experiment_3():
    banner(3, "MATH REASONING — WHERE SELF-REFINE BARELY HELPS (8 problems)")
    print(f"\n  {D}Paper §3.3: math gains are tiny because feedback usually says 'looks good'.{X}")
    print(f"  {D}Table 1: GPT-4 92.9 → 93.1 (+0.2), ChatGPT 74.8 → 75.0 (+0.2).{X}\n")

    base_ok = ref_ok = flagged = flipped_up = flipped_down = 0
    for i, (q, truth) in enumerate(MATH, 1):
        y = solve(q)
        a0 = parse_final(y)
        ok0 = a0 is not None and abs(a0 - truth) < 1e-6
        base_ok += ok0
        history = []
        a = a0
        for _ in range(2):
            fb = call("You are a strict math checker.",
                      f"Problem: {q}\n\nSolution:\n{y}\n\nVerify every step independently. If the "
                      "solution and final answer are correct, reply exactly: LOOKS CORRECT. "
                      "Otherwise point out the specific error.")
            if fb.strip().upper().startswith("LOOKS CORRECT"):
                break
            flagged += 1
            history.append((y, fb))
            ctx = "\n".join(f"--- Attempt {k} ---\n{h}\n--- Feedback {k} ---\n{f}"
                            for k, (h, f) in enumerate(history))
            y = call(MATH_SYS, f"{q}\n\n{ctx}\n\nWrite a corrected solution. End with 'FINAL: <number>'.")
            a = parse_final(y)
        ok1 = a is not None and abs(a - truth) < 1e-6
        ref_ok += ok1
        flipped_up += (not ok0) and ok1
        flipped_down += ok0 and (not ok1)
        mark0 = G + "✓" if ok0 else R + "✗"
        mark1 = G + "✓" if ok1 else R + "✗"
        print(f"  Problem {i}: truth {truth:<5} base {mark0}{X} ({a0})   refined {mark1}{X} ({a})")

    n = len(MATH)
    print(f"\n  {L}Base accuracy   :{X} {base_ok}/{n} ({base_ok / n:.0%})")
    print(f"  {L}Refined accuracy:{X} {ref_ok}/{n} ({ref_ok / n:.0%})   Δ {G}{(ref_ok - base_ok) / n:+.0%}{X}")
    print(f"  {D}Wrong→right: {flipped_up}   Right→wrong: {flipped_down}   "
          f"Feedback flagged an error: {flagged} time(s){X}")
    print(f"  {D}→ When the base model is already right, feedback has nothing to find: no headroom.{X}")
    return base_ok, ref_ok, n


def resolve_model() -> None:
    """Pick the first model this API key can actually use, then keep it for the run."""
    global MODEL
    forced = os.getenv("GROQ_MODEL")
    candidates = [forced] if forced else MODEL_CANDIDATES
    for m in candidates:
        MODEL = m
        try:
            call("You are a test.", "Reply with the single word OK.", max_tokens=200, temperature=0)
            return
        except ModelUnavailable:
            pass
    raise SystemExit("No usable Groq model found. Set GROQ_MODEL to a model your key can access "
                     "(e.g. openai/gpt-oss-120b) and check GROQ_API_KEY.")


def main() -> None:
    resolve_model()
    cov, drafts = experiment_1()
    experiment_2(drafts)
    experiment_3()
    print(f"\n{H}{'═' * 62}")
    print(f"{H}  selfrefine_experiments.py complete — 3 experiments done")
    print(f"{H}{'═' * 62}{X}\n")


if __name__ == "__main__":
    main()