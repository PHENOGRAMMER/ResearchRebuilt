#!/usr/bin/env python3
"""Week 18 | ResearchRebuilt — Chinchilla controlled experiments.

Educational numerical experiments based on Hoffmann et al. (2022):
1) Fixed-compute allocation: parameter-heavy vs data-heavy vs fitted optimum.
2) IsoFLOP profiles: evaluate the fitted loss over model sizes at fixed compute.
3) Gopher vs Chinchilla: compare parameter/token allocations and paper-reported results.

This script does NOT train or fine-tune a language model and does NOT reproduce
DeepMind's original 400+ training runs. Groq is used only for short explanations
of the calculated results when GROQ_API_KEY is configured.

Requirements:
    python -m pip install numpy groq python-dotenv matplotlib

Run:
    python chinchilla_experiments.py
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "NumPy is required. Install it with: python -m pip install numpy"
    ) from exc

import matplotlib.pyplot as plt

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from groq import Groq
except ImportError:
    Groq = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Paper-derived constants used in chinchilla_math.py
# ---------------------------------------------------------------------------

LOSS_E = 1.69
LOSS_A = 406.4
LOSS_B = 410.7
ALPHA = 0.3392
BETA = 0.2849

# The Gopher compute budget used as the reference for the paper's Approach 3.
GOPHER_COMPUTE_FLOPS = 5.76e23

# Paper-reported comparison (rounded public model/token counts).
GOPHER = {
    "name": "Gopher",
    "parameters": 280e9,
    "tokens": 300e9,
    "mmlu_5shot": 60.0,
}
CHINCHILLA = {
    "name": "Chinchilla",
    "parameters": 70e9,
    "tokens": 1.4e12,
    "mmlu_5shot": 67.5,
}

MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    print("\n" + "─" * 78)
    print(f"  {title}")
    print("─" * 78)


def fmt_si(value: float) -> str:
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= scale:
            return f"{value / scale:,.3g}{suffix}"
    return f"{value:,.4g}"


def fmt_flops(value: float) -> str:
    return f"{value:.3e}"


def require_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite; got {value!r}")


def training_flops(parameters: float, tokens: float) -> float:
    """Approximate dense-transformer training compute C ≈ 6ND."""
    require_positive("parameters", parameters)
    require_positive("tokens", tokens)
    return 6.0 * parameters * tokens


def fitted_loss(parameters: float, tokens: float) -> float:
    """Paper's rounded parametric loss fit: E + A/N^α + B/D^β."""
    require_positive("parameters", parameters)
    require_positive("tokens", tokens)
    return (
        LOSS_E
        + LOSS_A / (parameters ** ALPHA)
        + LOSS_B / (tokens ** BETA)
    )


def parametric_optimum(compute_flops: float) -> tuple[float, float]:
    """Closed-form optimum of the fitted loss under C ≈ 6ND (Approach 3)."""
    require_positive("compute_flops", compute_flops)
    a_exp = BETA / (ALPHA + BETA)
    b_exp = ALPHA / (ALPHA + BETA)
    g = ((ALPHA * LOSS_A) / (BETA * LOSS_B)) ** (1.0 / (ALPHA + BETA))
    scaled_c = compute_flops / 6.0
    n_opt = g * scaled_c ** a_exp
    d_opt = (1.0 / g) * scaled_c ** b_exp
    return n_opt, d_opt


def optional_groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key or Groq is None:
        return None
    try:
        return Groq(api_key=key)
    except Exception as exc:
        print(f"  Groq client unavailable: {exc}")
        return None


def groq_explanation(client, title: str, prompt: str) -> None:
    if client is None:
        print("\n  Groq explanation: skipped (GROQ_API_KEY or groq package not configured).")
        return
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an ML scaling researcher. Explain the numerical "
                        "result in at most 2 concise sentences. Be technically accurate, "
                        "use the actual supplied values, and finish every sentence completely. "
                        "Plain text only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=250,
        )
        content = response.choices[0].message.content or ""
        print(f"\n  MODEL INTERPRETATION · {title}")
        for line in content.strip().splitlines():
            if line.strip():
                print(f"  {line.strip()}")
    except Exception as exc:
        print(f"\n  Groq explanation failed (numerical experiment still completed): {exc}")


# ---------------------------------------------------------------------------
# Experiment 1 — fixed compute allocation
# ---------------------------------------------------------------------------

def experiment_1_fixed_compute(client) -> None:
    section("EXPERIMENT 1 / Same compute budget · different model/data allocations")
    compute = GOPHER_COMPUTE_FLOPS

    print(f"  Fixed compute budget: {fmt_flops(compute)} FLOPs")
    print("  D is chosen as C/(6N), so every row uses the same approximate 6ND budget.")
    print("  Compare model-heavy, data-heavy, Table-3-like, and Approach-3 fitted-optimal plans.\n")

    n_approach3, d_approach3 = parametric_optimum(compute)

    plans = [
        ("Model-heavy", 100e9),
        ("Table-3-like", 67e9),
        ("Approach-3 optimum", n_approach3),
        ("Data-heavy", 20e9),
    ]

    header = (
        f"  {'Strategy':<24} {'Parameters':>12} {'Tokens':>12} "
        f"{'Tok/param':>11} {'Fit loss':>10} {'6ND FLOPs':>14}"
    )
    print(header)
    print("  " + "─" * (len(header) - 2))

    results = []
    for name, n in plans:
        d = compute / (6.0 * n)
        loss = fitted_loss(n, d)
        c_actual = training_flops(n, d)
        results.append((name, n, d, loss))
        print(
            f"  {name:<24} {fmt_si(n):>12} {fmt_si(d):>12} "
            f"{d/n:>10.1f}× {loss:>10.4f} {fmt_flops(c_actual):>14}"
        )

    best = min(results, key=lambda item: item[3])
    print(f"\n  Lowest fitted loss in this comparison: {best[0]} ({best[3]:.4f})")
    print(
        f"  Approach-3 closed-form optimum: {fmt_si(n_approach3)} parameters, "
        f"{fmt_si(d_approach3)} tokens, {d_approach3/n_approach3:.1f} tokens/parameter."
    )
    print(
        "  Interpretation: a fixed compute budget creates a trade-off. "
        "Increasing N leaves fewer tokens available; decreasing N permits more data."
    )

    groq_explanation(
        client,
        "fixed-compute allocation",
        (
            "At a fixed compute budget C=5.76e23 FLOPs with C≈6ND, our fitted "
            f"loss equation finds its Approach-3 optimum at N={n_approach3:.3e}, "
            f"D={d_approach3:.3e}, with D/N={d_approach3/n_approach3:.1f}. "
            "The Table-3-like 67B allocation is a separate Approach-1-style reference. "
            "Explain why different approaches can yield different normalizations "
            "and why we must not claim these fitted values are measured training runs."
        ),
    )


# ---------------------------------------------------------------------------
# Experiment 2 — IsoFLOP profiles
# ---------------------------------------------------------------------------

def experiment_2_isoflop(client) -> None:
    section("EXPERIMENT 2 / IsoFLOP profiles · find the loss valley")
    budgets = [1e22, 1e23, GOPHER_COMPUTE_FLOPS]
    print(
        "  For each fixed compute budget, vary parameter count N and set D=C/(6N).\n"
        "  The fitted loss is evaluated over a logarithmic N grid. This is a numerical\n"
        "  recreation of the IsoFLOP idea, not the paper's original measured runs.\n"
    )

    print(
        f"  {'Compute C':>15} {'Best N (grid)':>16} {'Implied D':>14} "
        f"{'Tokens/param':>14} {'Min loss':>11} {'Closed-form N':>16} {'Grid error':>12}"
    )
    print("  " + "─" * 105)

    profile_results = []
    for c in budgets:
        n_closed, d_closed = parametric_optimum(c)
        # Broad search range independent of the analytical optimum.
        n_grid = np.geomspace(1e8, 1e13, 2001)
        d_grid = c / (6.0 * n_grid)
        losses = np.array(
            [fitted_loss(float(n), float(d)) for n, d in zip(n_grid, d_grid)],
            dtype=float,
        )
        idx = int(np.argmin(losses))
        n_best = float(n_grid[idx])
        grid_error = abs(n_best - n_closed) / n_closed * 100
        d_best = float(d_grid[idx])
        l_best = float(losses[idx])
        profile_results.append((c, n_best, d_best, l_best))
        print(
            f"  {fmt_flops(c):>15} {fmt_si(n_best):>16} {fmt_si(d_best):>14} "
            f"{d_best/n_best:>13.1f}× {l_best:>11.4f} {fmt_si(n_closed):>16} "
            f"{grid_error:>11.2f}%"
        )

    # Show a few points around the Gopher-budget valley.
    c = GOPHER_COMPUTE_FLOPS
    n_closed, _ = parametric_optimum(c)
    multipliers = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    print("\n  Gopher-budget profile · selected points around the fitted optimum")
    print(f"  {'N / N_opt':>12} {'Parameters':>14} {'Tokens':>14} {'Fit loss':>11}")
    print("  " + "─" * 57)
    for multiplier in multipliers:
        n = n_closed * multiplier
        d = c / (6.0 * n)
        loss = fitted_loss(n, d)
        marker = "  ← fitted minimum" if math.isclose(multiplier, 1.0) else ""
        print(
            f"  {multiplier:>11.2f}× {fmt_si(n):>14} {fmt_si(d):>14} "
            f"{loss:>11.4f}{marker}"
        )

    groq_explanation(
        client,
        "IsoFLOP loss valley",
        (
            "Explain an IsoFLOP profile in simple technical language. At fixed FLOPs "
            "C≈6ND, increasing model size reduces available training tokens. The fitted "
            "Chinchilla loss therefore has a U-shaped minimum over N. Clarify what the "
            "minimum means and why this script's numerical grid is not the original "
            "DeepMind experiment."
        ),
    )


# ---------------------------------------------------------------------------
# Experiment 3 — undertraining: Gopher vs Chinchilla
# ---------------------------------------------------------------------------

def experiment_3_undertraining(client) -> None:
    section("EXPERIMENT 3 / Undertraining · Gopher vs Chinchilla")
    models = [GOPHER, CHINCHILLA]

    print("  Paper-reported model sizes, training tokens and MMLU 5-shot scores.")
    print("  6ND is shown as a rough estimate from rounded public counts, not exact run compute.\n")
    print(
        f"  {'Model':<14} {'Parameters':>12} {'Tokens':>12} {'Tok/param':>12} "
        f"{'6ND estimate':>16} {'MMLU 5-shot':>13}"
    )
    print("  " + "─" * 86)

    for model in models:
        n = model["parameters"]
        d = model["tokens"]
        c = training_flops(n, d)
        print(
            f"  {model['name']:<14} {fmt_si(n):>12} {fmt_si(d):>12} "
            f"{d/n:>11.2f}× {fmt_flops(c):>16} {model['mmlu_5shot']:>12.1f}%"
        )

    param_reduction = GOPHER["parameters"] / CHINCHILLA["parameters"]
    token_increase = CHINCHILLA["tokens"] / GOPHER["tokens"]
    mmlu_delta = CHINCHILLA["mmlu_5shot"] - GOPHER["mmlu_5shot"]

    print("\n  Direct comparison:")
    print(f"    Chinchilla uses {param_reduction:.1f}× fewer parameters than Gopher.")
    print(f"    Chinchilla sees {token_increase:.2f}× as many training tokens.")
    print(f"    MMLU 5-shot improves by {mmlu_delta:.1f} percentage points.")
    print("\n  Interpretation:")
    print("    Gopher is a larger model trained on comparatively fewer tokens.")
    print("    Chinchilla trades some parameter count for substantially more data.")
    print("    The paper reports Chinchilla outperforming Gopher on many evaluations.")
    print("\n  Caveat: rounded 6ND estimates differ; the paper describes the training runs")
    print("  as using the same compute budget. Do not use rounded counts to claim exact equality.")

    groq_explanation(
        client,
        "Gopher vs Chinchilla",
        (
            "Gopher: 280B parameters, 300B tokens, 60.0% MMLU 5-shot. "
            "Chinchilla: 70B parameters, 1.4T tokens, 67.5% MMLU 5-shot. "
            "The paper describes the runs as using the same training compute budget. "
            "Explain the undertraining lesson in 3 concise sentences. Do not claim "
            "that model size alone caused the result."
        ),
    )


def main() -> int:
    print("=" * 78)
    print("  RESEARCHREBUILT · WEEK 18 · CHINCHILLA")
    print("  Controlled numerical experiments — no LLM weights are trained")
    print("=" * 78)

    client = optional_groq_client()
    if client is None:
        print("\n  Groq reasoning: disabled; numerical experiments will run normally.")
        print("  To enable: add GROQ_API_KEY to your .env and install groq + python-dotenv.")
    else:
        print(f"\n  Groq reasoning enabled · model: {MODEL}")

    try:
        experiment_1_fixed_compute(client)
        experiment_2_isoflop(client)
        experiment_3_undertraining(client)
    except (ValueError, OverflowError, FloatingPointError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    section("CHINCHILLA EXPERIMENTS COMPLETE")
    print("  Completed: fixed-compute allocation, IsoFLOP profiles, undertraining comparison.")
    print("  Numerical demonstrations only; no model weights or optimizer states were updated. ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
