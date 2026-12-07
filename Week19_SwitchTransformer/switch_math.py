#!/usr/bin/env python3
"""Week 19 | ResearchRebuilt — Switch Transformer mathematical recreation.

Recreates the core numerical results and equations from:
Fedus, Zoph, Shazeer (2022), "Switch Transformers: Scaling to Trillion Parameter
Models with Simple and Efficient Sparsity", JMLR 2022, arxiv: 2101.03961.

What this script reproduces:
  - Top-1 expert routing: softmax dispatch, token assignment
  - Auxiliary load-balancing loss (Section 2.2, Equation 4–5)
  - Capacity factor and buffer overflow mechanics
  - Expert utilization distribution and collapse detection
  - FLOPs comparison: dense MLP vs sparse Switch MoE layer
  - Scaling table: parameters vs activated parameters vs experts

No model weights are trained. All math is pure NumPy.

Requirements: Python 3.9+, NumPy
Run: python switch_math.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Iterable

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "NumPy is required. Install with: python -m pip install numpy"
    ) from exc


# ---------------------------------------------------------------------------
# Config & CLI arguments (mirroring switch_experiments)
# ---------------------------------------------------------------------------
import argparse

parser = argparse.ArgumentParser(description="Switch Transformer mathematical recreation (paper 2101.03961)")
parser.add_argument("--experts", type=int, default=4, help="Number of experts (E)")
parser.add_argument("--capacity-train", type=float, default=1.25, help="Capacity factor C for training")
parser.add_argument("--capacity-eval", type=float, default=2.0, help="Capacity factor C for evaluation/inference")
parser.add_argument("--alpha", type=float, default=0.01, help="Auxiliary loss weight (alpha)")
parser.add_argument("--temperature", type=float, default=1.0, help="Routing temperature (tau) for softmax scaling")
parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
args = parser.parse_args()

# Apply global seed
np.random.seed(args.seed)

# Override paper constants with CLI values
CAPACITY_FACTOR_TRAIN = args.capacity_train
CAPACITY_FACTOR_EVAL = args.capacity_eval
ALPHA_AUX = args.alpha
TEMPERATURE = args.temperature


# Default capacity factor (C) from Section 2.2.
# capacity = C * (tokens_per_batch / num_experts)
CAPACITY_FACTOR_TRAIN = 1.25
CAPACITY_FACTOR_EVAL = 2.0

# Auxiliary loss coefficient alpha (Section 2.2, Eq. 5).
# Paper default: 1e-2.
ALPHA_AUX = 1e-2

# Paper table 1: Switch-Base vs T5-Base comparisons.
# (model_name, num_params_B, activated_params_B, experts, neg_log_ppl)
TABLE_1 = [
    ("T5-Base",          0.223, 0.223,   1, 1.731),
    ("Switch-Base 2",    0.374, 0.223,   2, 1.700),
    ("Switch-Base 4",    0.530, 0.223,   4, 1.669),
    ("Switch-Base 8",    0.843, 0.223,   8, 1.654),
    ("Switch-Base 16",   1.468, 0.223,  16, 1.634),
    ("Switch-Base 32",   2.718, 0.223,  32, 1.618),
    ("Switch-Base 64",   5.219, 0.223,  64, 1.608),
    ("Switch-Base 128", 10.220, 0.223, 128, 1.598),
    ("Switch-Base 256", 20.222, 0.223, 256, 1.584),
]

# Paper headline: Switch-C (1.6T params, 2048 experts, 64 experts/core).
SWITCH_C_PARAMS = 1.571e12
SWITCH_C_EXPERTS = 2048


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def fmt_si(value: float, unit: str = "") -> str:
    """Engineering-format with SI suffix."""
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= scale:
            return f"{value / scale:,.3g}{suffix}{unit}"
    return f"{value:,.4g}{unit}"


def section(title: str) -> None:
    line = "-" * 76
    print(f"\n{line}\n  {title}\n{line}")


def print_table(
    headers: Iterable[str],
    rows: Iterable[Iterable[object]],
    widths: Iterable[int],
) -> None:
    widths = list(widths)
    headers = list(headers)
    rows = [list(r) for r in rows]

    def render(row: list[object]) -> str:
        return "  " + "  ".join(str(v).ljust(w) for v, w in zip(row, widths))

    print(render(headers))
    print("  " + "  ".join("-" * w for w in widths))
    for row in rows:
        print(render(row))


# ---------------------------------------------------------------------------
# Core routing mechanics
# ---------------------------------------------------------------------------


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over last axis."""
    x = x - x.max(axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / exp_x.sum(axis=-1, keepdims=True)


@dataclass
class RoutingResult:
    """Output of one Switch routing pass."""
    router_probs: np.ndarray          # shape [T, E] — softmax probabilities
    dispatch_mask: np.ndarray         # shape [T, E] — 1 if token routed to expert
    expert_index: np.ndarray          # shape [T]   — chosen expert per token
    tokens_dropped: int               # tokens over capacity that were dropped
    expert_load: np.ndarray           # shape [E]   — fraction of tokens per expert
    expert_importance: np.ndarray     # shape [E]   — mean router probability per expert
    aux_loss: float                   # scalar auxiliary load-balancing loss


def route_tokens(
    logits: np.ndarray,
    capacity_factor: float = CAPACITY_FACTOR_TRAIN,
    alpha: float = ALPHA_AUX,
) -> RoutingResult:
    """
    Top-1 Switch routing (Section 2.1).

    Args:
        logits:          shape [T, E] — raw router logits (before softmax)
        capacity_factor: C in Equation 1; expert buffer = C * T/E
        alpha:           auxiliary loss weight

    Returns:
        RoutingResult with all routing statistics.
    """
    T, E = logits.shape

    # Step 1 — compute router probabilities (Eq. 2).
    probs = softmax(logits)                     # [T, E]

    # Step 2 — top-1 dispatch: each token picks its highest-probability expert.
    expert_index = np.argmax(probs, axis=-1)    # [T]

    # Step 3 — capacity buffer (Eq. 1): each expert accepts at most C * T/E tokens.
    capacity = int(math.ceil(capacity_factor * T / E))

    # Step 4 — build dispatch mask respecting capacity (tokens fill in order).
    dispatch_mask = np.zeros((T, E), dtype=np.float32)
    expert_fill = np.zeros(E, dtype=np.int32)
    tokens_dropped = 0

    for token_idx in range(T):
        e = expert_index[token_idx]
        if expert_fill[e] < capacity:
            dispatch_mask[token_idx, e] = 1.0
            expert_fill[e] += 1
        else:
            tokens_dropped += 1          # token is dropped (passed through unchanged)

    # Step 5 — load fraction f_i: fraction of tokens dispatched to expert i (Eq. 4).
    expert_load = dispatch_mask.sum(axis=0) / T    # [E]

    # Step 6 — importance P_i: mean router probability for expert i (Eq. 4).
    expert_importance = probs.mean(axis=0)         # [E]

    # Step 7 — auxiliary load-balancing loss (Eq. 5): alpha * E * sum(f_i * P_i).
    aux_loss = float(alpha * E * np.dot(expert_load, expert_importance))

    return RoutingResult(
        router_probs=probs,
        dispatch_mask=dispatch_mask,
        expert_index=expert_index,
        tokens_dropped=tokens_dropped,
        expert_load=expert_load,
        expert_importance=expert_importance,
        aux_loss=aux_loss,
    )


# ---------------------------------------------------------------------------
# Step 1 — routing mechanics walkthrough
# ---------------------------------------------------------------------------


def step_1_routing_mechanics() -> None:
    section("STEP 1 / Top-1 routing mechanics (Section 2.1)")
    rng = np.random.default_rng(42)

    T, E = 16, 4
    logits = rng.normal(0, 1, size=(T, E)).astype(np.float32)
    result = route_tokens(logits, capacity_factor=CAPACITY_FACTOR_TRAIN)

    print(f"  Tokens (T): {T}")
    print(f"  Experts (E): {E}")
    print(f"  Capacity C: {CAPACITY_FACTOR_TRAIN}, buffer = {int(math.ceil(CAPACITY_FACTOR_TRAIN * T / E))} tokens/expert")
    print()

    print("  Router probabilities (first 8 tokens):")
    print(f"  {'Token':>6}  {'E0':>8}  {'E1':>8}  {'E2':>8}  {'E3':>8}  {'Chosen':>8}")
    print("  " + "-" * 58)
    for i in range(min(8, T)):
        p = result.router_probs[i]
        chosen = result.expert_index[i]
        prob_strs = "  ".join(f"{p[e]:.4f}" for e in range(E))
        print(f"  {i:>6}  {prob_strs}  {chosen:>8}")

    print()
    print("  Expert load (fraction of tokens dispatched):")
    for e, load in enumerate(result.expert_load):
        bar = "█" * int(load * 30)
        print(f"    Expert {e}: {load:.3f}  {bar}")

    print()
    print(f"  Tokens dropped (over capacity): {result.tokens_dropped}")
    print(f"  Auxiliary loss: {result.aux_loss:.6f}")
    print()
    print("  Key insight: each token routes to exactly ONE expert (top-1).")
    print("  This keeps inference cost equal to a single dense FFN forward pass")
    print("  regardless of how many total experts exist.")


# ---------------------------------------------------------------------------
# Step 2 — auxiliary load-balancing loss
# ---------------------------------------------------------------------------


def step_2_aux_loss() -> None:
    section("STEP 2 / Auxiliary load-balancing loss (Eq. 4–5)")
    rng = np.random.default_rng(7)
    T, E = 64, 8

    print("  L_aux = alpha * E * sum_i( f_i * P_i )")
    print(f"  alpha = {ALPHA_AUX} (paper default, Section 2.2)")
    print()
    print("  Demonstrating effect of routing entropy on load balance:")
    print()

    rows = []
    for label, temperature in [
        ("Very skewed  (temp=0.1)", 0.1),
        ("Mildly skewed(temp=0.5)", 0.5),
        ("Balanced     (temp=1.0)", 1.0),
        ("Very uniform (temp=5.0)", 5.0),
    ]:
        logits = rng.normal(0, temperature, size=(T, E)).astype(np.float32)
        result = route_tokens(logits, capacity_factor=1.5, alpha=ALPHA_AUX)
        load_std = float(result.expert_load.std())
        rows.append((
            label,
            f"{result.aux_loss:.6f}",
            f"{load_std:.4f}",
            f"{result.tokens_dropped}",
        ))

    print_table(
        ["Routing regime", "Aux loss", "Load std-dev", "Tokens dropped"],
        rows,
        [32, 12, 14, 16],
    )

    print()
    print("  Interpretation:")
    print("  - When one expert captures most tokens (skewed), load std-dev rises")
    print("    and aux loss rises, penalising the collapse.")
    print("  - The loss is differentiable with respect to router probabilities P_i,")
    print("    so it nudges the router toward uniform dispatch during training.")
    print("  - f_i is non-differentiable (argmax), but P_i provides the gradient signal.")


# ---------------------------------------------------------------------------
# Step 3 — capacity factor and token overflow
# ---------------------------------------------------------------------------


def step_3_capacity_factor() -> None:
    section("STEP 3 / Capacity factor and token overflow (Section 2.2, Eq. 1)")
    rng = np.random.default_rng(13)
    T, E = 128, 8

    print(f"  Expert capacity = C * (T / E) where T={T}, E={E}")
    print()

    rows = []
    for C in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        cap = int(math.ceil(C * T / E))
        logits = rng.normal(0, 0.5, size=(T, E)).astype(np.float32)
        result = route_tokens(logits, capacity_factor=C)
        utilisation = (T - result.tokens_dropped) / T * 100
        rows.append((
            f"C={C:.2f}",
            str(cap),
            f"{result.tokens_dropped}",
            f"{utilisation:.1f}%",
            f"{result.aux_loss:.5f}",
        ))

    print_table(
        ["Capacity factor", "Buffer / expert", "Tokens dropped", "Utilisation", "Aux loss"],
        rows,
        [18, 17, 16, 14, 12],
    )

    print()
    print("  Paper recommendation (Section 2.2):")
    print(f"    Training: C={CAPACITY_FACTOR_TRAIN}, small buffer, some drops acceptable, faster.")
    print(f"    Eval/inference: C={CAPACITY_FACTOR_EVAL}, larger buffer, no drops, full quality.")
    print()
    print("  Dropped tokens are passed through the residual connection unchanged:")
    print("  no gradient, no expert processing. This is the efficiency and quality tradeoff.")


# ---------------------------------------------------------------------------
# Step 4 — FLOPs: dense MLP vs Switch layer
# ---------------------------------------------------------------------------


def step_4_flops_comparison() -> None:
    section("STEP 4 / FLOPs: dense MLP vs Switch MoE layer (Section 3)")

    print("  For a standard dense FFN: FLOPs = 2 * T * d_model * d_ff")
    print("  For a Switch layer: FLOPs = 2 * T * d_model * d_ff")
    print("  (same, because each token only visits ONE expert regardless of E)")
    print()
    print("  The massive parameter count comes free: only 1/E of the weights activate.")
    print()

    d_model = 768
    d_ff_base = 3072       # 4x d_model, standard T5-Base ratio

    rows = []
    for E in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        total_expert_params = E * 2 * d_model * d_ff_base   # all weights in MoE layer
        activated_params    = 1 * 2 * d_model * d_ff_base   # only 1 expert activates
        # FLOPs per token is the same as dense (1 expert processed):
        flops_per_token_switch = 2 * d_model * d_ff_base
        flops_per_token_dense  = 2 * d_model * d_ff_base
        rows.append((
            str(E),
            fmt_si(total_expert_params),
            fmt_si(activated_params),
            f"{total_expert_params / activated_params:.0f}x",
            f"{flops_per_token_switch / flops_per_token_dense:.1f}x",
        ))

    print_table(
        ["Experts (E)", "Total params", "Active params", "Param ratio", "FLOPs ratio"],
        rows,
        [14, 14, 15, 13, 13],
    )

    print()
    print("  This is the core Switch Transformer insight:")
    print("  - Parameters scale linearly with E (huge capacity gains).")
    print("  - Activated parameters and FLOPs stay CONSTANT (no inference cost).")
    print("  - 256 experts: 256x the parameters at 1x the compute per token.")


# ---------------------------------------------------------------------------
# Step 5 — Table 1 reproduction: perplexity vs expert count
# ---------------------------------------------------------------------------


def step_5_table1_perplexity() -> None:
    section("STEP 5 / Table 1 reproduction - perplexity vs experts (C4 pre-training)")

    print("  Paper Table 1: Switch-Base models trained on C4 (English subset).")
    print("  All Switch variants use 223M activated parameters (same as T5-Base).")
    print("  Total parameters grow with expert count; negative log-perplexity improves.")
    print()

    rows = []
    baseline_ppl = TABLE_1[0][4]
    for name, total, active, experts, neg_ppl in TABLE_1:
        gain = neg_ppl - baseline_ppl
        rows.append((
            name,
            f"{total:.3f}B",
            f"{active:.3f}B",
            str(experts),
            f"{neg_ppl:.3f}",
            f"{gain:+.3f}",
        ))

    print_table(
        ["Model", "Total params", "Active params", "Experts", "-log PPL", "vs T5-Base"],
        rows,
        [22, 14, 15, 9, 10, 12],
    )

    # Fit a simple log-linear trend across Switch models only.
    switch_rows = [(e, ppl) for _, _, _, e, ppl in TABLE_1 if e > 1]
    experts_arr = np.array([e for e, _ in switch_rows], dtype=float)
    ppl_arr     = np.array([p for _, p in switch_rows], dtype=float)
    slope, intercept = np.polyfit(np.log2(experts_arr), ppl_arr, 1)

    print()
    print("  Log-linear trend across Switch variants (fit to paper values):")
    print(f"  -log PPL = {intercept:.4f} + {slope:.4f} * log2(E)")
    print(f"  Every doubling of experts yields ~{abs(slope):.4f} neg-log-PPL improvement.")
    print()
    print(f"  Switch-C headline: {fmt_si(SWITCH_C_PARAMS)} parameters, {SWITCH_C_EXPERTS} experts.")
    pred_c = intercept + slope * math.log2(SWITCH_C_EXPERTS)
    print(f"  Trend extrapolation to {SWITCH_C_EXPERTS} experts: {pred_c:.3f} (illustrative only).")


# ---------------------------------------------------------------------------
# Step 6 — expert collapse detection
# ---------------------------------------------------------------------------


def step_6_expert_collapse() -> None:
    section("STEP 6 / Expert collapse detection (Section 2.3)")

    print("  Expert collapse: one expert captures nearly all tokens,")
    print("  others starve. The auxiliary loss is designed to prevent this.")
    print()

    rng = np.random.default_rng(99)
    T, E = 128, 8

    scenarios = [
        ("Healthy routing",        rng.normal(0, 1.0, (T, E)).astype(np.float32)),
        ("Mild collapse",          rng.normal(0, 0.3, (T, E)).astype(np.float32)),
    ]
    # Hard collapse: one expert has strongly dominant logit
    collapsed_logits = rng.normal(0, 0.1, (T, E)).astype(np.float32)
    collapsed_logits[:, 0] += 4.0   # expert 0 dominates
    scenarios.append(("Severe collapse (expert 0 dominant)", collapsed_logits))

    for label, logits in scenarios:
        result = route_tokens(logits, capacity_factor=1.25)
        max_load = result.expert_load.max()
        min_load = result.expert_load.min()
        gini = float(
            np.sum(np.abs(np.subtract.outer(result.expert_load, result.expert_load)))
            / (2 * E * result.expert_load.sum() + 1e-9)
        )
        print(f"  {label}")
        print(f"    Load distribution : {' '.join(f'{l:.2f}' for l in result.expert_load)}")
        print(f"    Max/Min load      : {max_load:.3f} / {min_load:.3f}")
        print(f"    Gini coefficient  : {gini:.4f}  (0=perfect balance, 1=total collapse)")
        print(f"    Aux loss          : {result.aux_loss:.6f}")
        print(f"    Tokens dropped    : {result.tokens_dropped}")
        print()

    print("  The auxiliary loss rises sharply under collapse, providing the gradient")
    print("  signal to restore balance. Without it, models often collapse within")
    print("  the first few thousand steps (paper Section 2.3, Figure 4).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    print("=" * 76)
    print("  RESEARCHREBUILT · WEEK 19 · SWITCH TRANSFORMER")
    print("  Mathematical recreation — Fedus, Zoph, Shazeer (JMLR 2022)")
    print("=" * 76)

    try:
        step_1_routing_mechanics()
        step_2_aux_loss()
        step_3_capacity_factor()
        step_4_flops_comparison()
        step_5_table1_perplexity()
        step_6_expert_collapse()
    except (ValueError, OverflowError, FloatingPointError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    section("SWITCH MATH RECREATION COMPLETE")
    print("  Covered: top-1 routing, aux loss, capacity factor, FLOPs parity,")
    print("  Table 1 perplexity trend, and expert collapse detection. ✓")
    print("  Next: controlled experiments via switch_experiments.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())