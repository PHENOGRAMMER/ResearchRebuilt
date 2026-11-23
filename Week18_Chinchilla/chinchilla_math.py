#!/usr/bin/env python3
"""Week 18 | ResearchRebuilt — Chinchilla mathematical recreation.

Recreates selected numerical relationships and tables from:
Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models".

This is an educational numerical reproduction. It does NOT train a language model
or reproduce DeepMind's 400+ original training runs.

Requirements: Python 3.9+, NumPy
Run: python chinchilla_math.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Iterable

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "NumPy is required. Install it in your active environment with: python -m pip install numpy"
    ) from exc


# -----------------------------------------------------------------------------
# Paper constants and reported values
# -----------------------------------------------------------------------------

# Table 2: N_opt proportional to C**a; D_opt proportional to C**b.
SCALING_APPROACHES = [
    ("Approach 1 · training-curve minima", 0.50, 0.50),
    ("Approach 2 · IsoFLOP profiles", 0.49, 0.51),
    ("Approach 3 · parametric loss fit", 0.46, 0.54),
    ("Kaplan et al. (2020)", 0.73, 0.27),
]

# Equation (2), rounded published fit from Appendix D.2.
# N is the number of parameters; D is the number of training tokens.
LOSS_E = 1.69
LOSS_A = 406.4
LOSS_B = 410.7
LOSS_ALPHA = 0.3392
LOSS_BETA = 0.2849

# More precise exponents reported for the fitted parametric model.
# These give a ~= 0.46 and b ~= 0.54 in Table 2.
FIT_ALPHA_PRECISE = 0.3392
FIT_BETA_PRECISE = 0.2849

# Table 3: Approach 1 compute-optimal projections.
# Values are the paper's reported FLOPs and tokens, not recomputed values.
TABLE_3 = [
    (400e6, 1.92e19, 8.0e9),
    (1e9, 1.21e20, 20.2e9),
    (10e9, 1.23e22, 205.1e9),
    (67e9, 5.76e23, 1.5e12),
    (175e9, 3.85e24, 3.7e12),
    (280e9, 9.90e24, 5.9e12),
    (520e9, 3.43e25, 11.0e12),
    (1e12, 1.27e26, 21.2e12),
    (10e12, 1.30e28, 216.2e12),
]

# Published headline model comparison. The paper describes these as using
# approximately the same training compute budget.
MODELS = [
    ("Gopher", 280e9, 300e9),
    ("Chinchilla", 70e9, 1.4e12),
]

# Table 6 MMLU comparison (5-shot).
MMLU = [("Gopher", 60.0), ("Chinchilla", 67.5)]


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def fmt_si(value: float, unit: str = "") -> str:
    """Readable engineering-format number."""
    scales = [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]
    for scale, suffix in scales:
        if abs(value) >= scale:
            return f"{value / scale:,.3g}{suffix}{unit}"
    return f"{value:,.4g}{unit}"


def fmt_flops(value: float) -> str:
    return f"{value:.3e}"


def section(title: str) -> None:
    line = "─" * 76
    print(f"\n{line}\n  {title}\n{line}")


def print_table(headers: Iterable[str], rows: Iterable[Iterable[object]], widths: Iterable[int]) -> None:
    widths = list(widths)
    headers = list(headers)
    rows = [list(row) for row in rows]
    def render(row: list[object]) -> str:
        return "  " + "  ".join(str(v).ljust(w) for v, w in zip(row, widths))
    print(render(headers))
    print("  " + "  ".join("─" * w for w in widths))
    for row in rows:
        print(render(row))


def require_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number; got {value!r}")


# -----------------------------------------------------------------------------
# Core equations
# -----------------------------------------------------------------------------


def training_flops(parameters: float, tokens: float) -> float:
    """Approximate dense-transformer training FLOPs: C ~= 6*N*D."""
    require_positive("parameters", parameters)
    require_positive("tokens", tokens)
    return 6.0 * parameters * tokens


def parametric_loss(parameters: float, tokens: float) -> float:
    """Published rounded Chinchilla loss fit: E + A/N^alpha + B/D^beta."""
    require_positive("parameters", parameters)
    require_positive("tokens", tokens)
    return (
        LOSS_E
        + LOSS_A / (parameters ** LOSS_ALPHA)
        + LOSS_B / (tokens ** LOSS_BETA)
    )


@dataclass(frozen=True)
class Allocation:
    parameters: float
    tokens: float
    compute_flops: float
    predicted_loss: float


def optimal_allocation_from_loss_fit(compute_flops: float) -> Allocation:
    """Closed-form optimum of the fitted loss under C ~= 6*N*D.

    Uses the more precise fitted exponents from the paper's parametric method.
    The loss equation uses the paper's published A/B/E values and more precise fitted exponents.
    """
    require_positive("compute_flops", compute_flops)

    alpha = FIT_ALPHA_PRECISE
    beta = FIT_BETA_PRECISE
    exponent_sum = alpha + beta

    # From differentiating L(N, C/(6N)) with respect to N:
    # N_opt = G * (C/6) ** (beta/(alpha+beta))
    # D_opt = G^-1 * (C/6) ** (alpha/(alpha+beta))
    g = ((alpha * LOSS_A) / (beta * LOSS_B)) ** (1.0 / exponent_sum)
    scaled_compute = compute_flops / 6.0
    n_opt = g * (scaled_compute ** (beta / exponent_sum))
    d_opt = (1.0 / g) * (scaled_compute ** (alpha / exponent_sum))

    return Allocation(
        parameters=n_opt,
        tokens=d_opt,
        compute_flops=training_flops(n_opt, d_opt),
        predicted_loss=parametric_loss(n_opt, d_opt),
    )


def allocation_for_exponent(
    base_parameters: float, base_tokens: float, compute_multiplier: float, a: float, b: float
) -> tuple[float, float]:
    """Scale a baseline allocation using N~C^a and D~C^b."""
    for name, value in (
        ("base_parameters", base_parameters),
        ("base_tokens", base_tokens),
        ("compute_multiplier", compute_multiplier),
    ):
        require_positive(name, value)
    if not math.isclose(a + b, 1.0, rel_tol=0, abs_tol=0.02):
        raise ValueError(f"Expected allocation exponents to sum approximately to 1; got {a+b:.4f}")
    return base_parameters * compute_multiplier**a, base_tokens * compute_multiplier**b


# -----------------------------------------------------------------------------
# Paper result walkthrough
# -----------------------------------------------------------------------------


def step_1_compute_scaling() -> None:
    section("STEP 1 / Compute-optimal scaling · Kaplan vs Chinchilla")
    print("Paper result: N_opt ∝ C^a and D_opt ∝ C^b (Chinchilla Table 2).")
    rows = []
    for name, a, b in SCALING_APPROACHES:
        rows.append((name, f"{a:.2f}", f"{b:.2f}", f"{10**a:.2f}×", f"{10**b:.2f}×"))
    print_table(
        ["Approach", "a: model", "b: data", "N at 10×C", "D at 10×C"],
        rows,
        [39, 10, 10, 13, 13],
    )
    print("\n  Interpretation:")
    print("  • Chinchilla's three methods place model and data growth near 50/50.")
    print("  • Kaplan's allocation puts substantially more of the extra compute into parameters.")
    print("  • These are scaling exponents, not literal percentages of GPU time.")


def step_2_tokens_per_parameter() -> None:
    section("STEP 2 / Table 3 · Compute-optimal model and data sizes")
    rows = []
    for n, c, d in TABLE_3:
        rows.append((fmt_si(n), fmt_flops(c), fmt_si(d), f"{d/n:.1f}×"))
    print_table(
        ["Parameters", "Paper FLOPs", "Training tokens", "Tokens / param"],
        rows,
        [14, 16, 18, 16],
    )
    ratios = np.array([d / n for n, _, d in TABLE_3], dtype=float)
    print(f"\n  Table 3 tokens/parameter range: {ratios.min():.1f}× to {ratios.max():.1f}×.")
    print("  Headline takeaway: around 20 training tokens per parameter across these projections.")
    print("  Note: this is an empirical rule of thumb from the paper's fitted regime, not a universal constant.")


def step_3_gopher_chinchilla() -> None:
    section("STEP 3 / Gopher vs Chinchilla · Same-compute comparison")
    rows = []
    for name, n, d in MODELS:
        c = training_flops(n, d)
        rows.append((name, fmt_si(n), fmt_si(d), f"{d/n:.2f}×", fmt_flops(c), f"{parametric_loss(n,d):.3f}"))
    print_table(
        ["Model", "Parameters", "Tokens", "Tokens/param", "6ND FLOPs*", "Fit loss**"],
        rows,
        [12, 14, 14, 14, 16, 12],
    )
    print("\n  * 6ND is a rough dense-transformer FLOP estimate from rounded public model/token counts.")
    print("    The paper describes the Gopher and Chinchilla training runs as using the same compute budget;")
    print("    the rounded public counts do not reproduce an exact equality under this approximation.")
    print("  ** Predicted by the paper's rounded parametric loss fit; not measured benchmark loss.")
    print("\n  MMLU 5-shot (paper Table 6):")
    for name, score in MMLU:
        print(f"    {name:<12} {score:.1f}%")
    print("  The paper reports Chinchilla at 67.5% and Gopher at 60.0%.")


def step_4_parametric_loss() -> None:
    section("STEP 4 / Parametric loss function · Equation 2")
    print("  L_hat(N,D) = E + A/N^alpha + B/D^beta")
    print(
        f"  E={LOSS_E}, A={LOSS_A}, B={LOSS_B}, "
        f"alpha={LOSS_ALPHA} (~0.34), beta={LOSS_BETA} (~0.28)"
    )
    print("\n  What each term represents:")
    print("    E              irreducible-loss term in the fitted model")
    print("    A / N^alpha    finite model-capacity penalty")
    print("    B / D^beta     finite training-data penalty")

    rows = []
    for name, n, d in MODELS:
        total = parametric_loss(n, d)
        model_penalty = LOSS_A / n**LOSS_ALPHA
        data_penalty = LOSS_B / d**LOSS_BETA
        rows.append((name, f"{LOSS_E:.3f}", f"{model_penalty:.4f}", f"{data_penalty:.4f}", f"{total:.4f}"))
    print("\n  Loss decomposition for the two headline models:")
    print_table(
        ["Model", "E", "Model penalty", "Data penalty", "L_hat"],
        rows,
        [12, 9, 17, 17, 12],
    )
    print("\n  This is the fitted loss model evaluated at the published model sizes and token counts.")
    print("  It is not a substitute for the paper's measured evaluation results.")


def step_5_parametric_frontier() -> None:
    section("STEP 5 / Parametric compute-optimal frontier · Equation 4")
    alpha = FIT_ALPHA_PRECISE
    beta = FIT_BETA_PRECISE
    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    gopher_budget = 5.76e23  # Table 3 Gopher compute unit, Approach 1.
    opt = optimal_allocation_from_loss_fit(gopher_budget)

    print("  N_opt(C) = G × (C/6)^a")
    print("  D_opt(C) = G^-1 × (C/6)^b")
    print(f"  Precise fitted exponents: a={a:.4f}, b={b:.4f}")
    print(f"  Rounded Table 2 exponents: a≈0.46, b≈0.54")
    print(f"  Gopher compute budget reference: {fmt_flops(gopher_budget)} FLOPs")
    print("\n  Parametric-fit optimum at that compute budget:")
    print(f"    Model parameters : {fmt_si(opt.parameters)}")
    print(f"    Training tokens : {fmt_si(opt.tokens)}")
    print(f"    Tokens/parameter: {opt.tokens / opt.parameters:.1f}×")
    print(f"    Predicted loss  : {opt.predicted_loss:.4f}")
    print(f"    Reconstructed C : {fmt_flops(opt.compute_flops)} FLOPs")
    print("\n  Important distinction:")
    print("  Approach 1 (Table 3) and Approach 3 (parametric fit) yield different")
    print("  normalizations/optimal sizes at the same extrapolated budget. Preserve this difference;")
    print("  do not silently force all three approaches to return identical model sizes.")


def step_6_isoflop_demo() -> None:
    section("STEP 6 / IsoFLOP profile · Numerical demonstration using the fitted loss")
    print("  For each fixed compute budget C, vary N and set D=C/(6N).")
    print("  Then evaluate the fitted parametric loss to expose the U-shaped optimum.")
    print("  Scope: this is a deterministic numerical reconstruction using Equation 2,")
    print("  not the original 400+ measured training runs used to produce Figure 3.\n")

    budgets = [1e20, 1e21, 1e22, 5.76e23]
    rows = []
    for c in budgets:
        opt = optimal_allocation_from_loss_fit(c)
        n_grid = np.geomspace(1e8, 1e13, 2001)
        d_grid = c / (6.0 * n_grid)
        losses = np.array([
            parametric_loss(float(n), float(t))
            for n, t in zip(n_grid, d_grid)
        ])
        idx = int(np.argmin(losses))
        n_best = float(n_grid[idx])
        d_best = float(d_grid[idx])
        relative_error = abs(n_best - opt.parameters) / opt.parameters * 100
        rows.append((
            fmt_flops(c),
            fmt_si(n_best),
            fmt_si(d_best),
            f"{losses[idx]:.4f}",
            f"{relative_error:.2f}%",
        ))
    print_table(
        ["Fixed compute C", "Best N in sweep", "Implied D", "Min fitted loss", "Grid error"],
        rows,
        [18, 19, 18, 18, 14],
    )
    print("\n  The minimum moves toward larger N and D as the compute budget increases.")


def main() -> int:
    print("=" * 76)
    print("  RESEARCHREBUILT · WEEK 18 · CHINCHILLA")
    print("  Mathematical recreation — paper-derived constants and reported tables")
    print("=" * 76)
    try:
        step_1_compute_scaling()
        step_2_tokens_per_parameter()
        step_3_gopher_chinchilla()
        step_4_parametric_loss()
        step_5_parametric_frontier()
        step_6_isoflop_demo()
    except (ValueError, OverflowError, FloatingPointError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    section("CHINCHILLA MATH RECREATION COMPLETE")
    print("  Next: build controlled experiments around allocation, IsoFLOP valleys,")
    print("  and undertraining. No model weights were trained by this script. ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
