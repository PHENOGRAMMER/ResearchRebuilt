#!/usr/bin/env python3
"""Week 19 | ResearchRebuilt — Switch Transformer controlled experiments.

Three Groq-backed experiments that demonstrate the core Switch Transformer claims:

  Experiment 1 — ROUTING ORACLE
    Simulate a mini Switch layer: route a batch of text inputs through 4 virtual experts
    (each specialised to a different domain). Show which tokens go where, what gets dropped,
    and how load balance shifts under different temperature settings.

  Experiment 2 — CAPACITY FACTOR TRADEOFF
    For a fixed batch, vary the capacity factor C from 0.5 to 2.0.
    Use Groq to interpret each capacity setting and explain the quality/speed tradeoff
    in the context of real inference.

  Experiment 3 — EXPERT SPECIALISATION PROBE
    Assign 8 virtual experts different "specialisations" (grammar, math, code, facts,
    reasoning, creative, multilingual, summarisation). Route 24 diverse prompts through
    the Switch mechanism. Then use Groq to actually *process* each token with the expert
    it was routed to, and measure whether specialised experts produce better outputs.

Requirements:
    python -m pip install numpy groq python-dotenv colorama

Run:
    python switch_experiments.py
"""

from __future__ import annotations

import math
import os
import re
import sys
import time
from dataclasses import dataclass

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("NumPy required: python -m pip install numpy") from exc

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from groq import Groq
except ImportError:
    Groq = None  # type: ignore[assignment]

try:
    from colorama import init as colorama_init, Fore, Style
    colorama_init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False
    class Fore:  # type: ignore[no-redef]
        GREEN = YELLOW = CYAN = RED = MAGENTA = BLUE = ""
    class Style:  # type: ignore[no-redef]
        BRIGHT = RESET_ALL = ""


# ---------------------------------------------------------------------------
# Config & CLI arguments
# ---------------------------------------------------------------------------
import argparse

parser = argparse.ArgumentParser(description="Switch Transformer experiments (paper 2101.03961)")
parser.add_argument("--experts", type=int, default=4, help="Number of experts (E)")
parser.add_argument("--capacity", type=float, default=1.25, help="Capacity factor C (default 1.25 for training)")
parser.add_argument("--alpha", type=float, default=0.01, help="Auxiliary loss weight (alpha)")
parser.add_argument("--temperature", type=float, default=1.0, help="Routing temperature (tau) for softmax scaling")
parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
args = parser.parse_args()

# Apply seed globally for NumPy RNGs used throughout
np.random.seed(args.seed)

# Override model‑level defaults with CLI values
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
ALPHA_AUX = args.alpha
CAPACITY_FACTOR_DEFAULT = args.capacity


MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
ALPHA_AUX = 1e-2
CAPACITY_FACTOR_DEFAULT = 1.25


# ---------------------------------------------------------------------------
# Shared routing engine (mirrors switch_math.py exactly)
# ---------------------------------------------------------------------------


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / exp_x.sum(axis=-1, keepdims=True)


@dataclass
class RouteResult:
    expert_index: np.ndarray      # [T] chosen expert per token
    router_probs: np.ndarray      # [T, E] full probability matrix
    dispatch_mask: np.ndarray     # [T, E] 1 if token was dispatched
    expert_load: np.ndarray       # [E] fraction routed to each expert
    tokens_dropped: int
    aux_loss: float


def route(logits: np.ndarray, capacity_factor: float = CAPACITY_FACTOR_DEFAULT, temperature: float = args.temperature) -> RouteResult:
    """Routing with optional temperature scaling.
    Args:
        logits: raw router logits [T, E]
        capacity_factor: C factor controlling buffer size
        temperature: softmax temperature tau (default from CLI args)
    """
    T, E = logits.shape
    # Apply temperature scaling before softmax
    scaled_logits = logits / max(temperature, 1e-8)
    probs = softmax(scaled_logits)
    expert_index = np.argmax(probs, axis=-1)
    capacity = int(math.ceil(capacity_factor * T / E))
    dispatch_mask = np.zeros((T, E), dtype=np.float32)
    expert_fill = np.zeros(E, dtype=np.int32)
    tokens_dropped = 0
    for t in range(T):
        e = int(expert_index[t])
        if expert_fill[e] < capacity:
            dispatch_mask[t, e] = 1.0
            expert_fill[e] += 1
        else:
            tokens_dropped += 1
    expert_load = dispatch_mask.sum(axis=0) / T
    expert_importance = probs.mean(axis=0)
    aux_loss = float(ALPHA_AUX * E * np.dot(expert_load, expert_importance))
    return RouteResult(
        expert_index=expert_index,
        router_probs=probs,
        dispatch_mask=dispatch_mask,
        expert_load=expert_load,
        tokens_dropped=tokens_dropped,
        aux_loss=aux_loss,
    )
    T, E = logits.shape
    probs = softmax(logits)
    expert_index = np.argmax(probs, axis=-1)
    capacity = int(math.ceil(capacity_factor * T / E))
    dispatch_mask = np.zeros((T, E), dtype=np.float32)
    expert_fill = np.zeros(E, dtype=np.int32)
    tokens_dropped = 0
    for t in range(T):
        e = int(expert_index[t])
        if expert_fill[e] < capacity:
            dispatch_mask[t, e] = 1.0
            expert_fill[e] += 1
        else:
            tokens_dropped += 1
    expert_load = dispatch_mask.sum(axis=0) / T
    expert_importance = probs.mean(axis=0)
    aux_loss = float(ALPHA_AUX * E * np.dot(expert_load, expert_importance))
    return RouteResult(
        expert_index=expert_index,
        router_probs=probs,
        dispatch_mask=dispatch_mask,
        expert_load=expert_load,
        tokens_dropped=tokens_dropped,
        aux_loss=aux_loss,
    )


# ---------------------------------------------------------------------------
# Groq helpers
# ---------------------------------------------------------------------------


def clean_output(text: str) -> str:
    # Strip markdown code blocks
    text = re.sub(r"```[a-zA-Z]*\n?", "", text)
    text = text.replace("```", "")
    # Strip LaTeX delimiters and operators
    text = re.sub(r"\\[\(\)\[\]]", "", text)
    text = text.replace(r"\times", "*")
    text = text.replace("$", "")
    # Strip markdown bold, italics, code formatting
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    # Normalize quotes, spaces, and em-dashes
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = text.replace("\u202f", " ").replace("\u200b", "").replace("—", " - ")
    # Clean leading/trailing spaces on each line
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def make_client():
    key = os.getenv("GROQ_API_KEY")
    if not key or Groq is None:
        return None
    try:
        return Groq(api_key=key)
    except Exception as exc:
        print(f"  Groq client unavailable: {exc}")
        return None


def call_groq(client, system: str, user: str, max_tokens: int = 400, temperature: float = 0.3) -> str:
    if client is None:
        return "[Groq disabled - set GROQ_API_KEY to enable LLM commentary]"
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        return clean_output(content)
    except Exception as exc:
        return f"[Groq call failed: {exc}]"


def section(title: str) -> None:
    line = "-" * 76
    print(f"\n{line}\n  {title}\n{line}")


def subsection(title: str) -> None:
    print(f"\n  {title}")


def model_says(label: str, text: str) -> None:
    cleaned = clean_output(text)
    print(f"\n  MODEL: {label}")
    for line in cleaned.splitlines():
        if line.strip():
            print(f"    {line.strip()}")


# ---------------------------------------------------------------------------
# Experiment 1 — Routing Oracle
# ---------------------------------------------------------------------------


EXPERT_NAMES_4 = ["Grammar/Syntax", "Math/Logic", "Factual/World", "Code/Technical"]

SAMPLE_INPUTS_16 = [
    "What is the derivative of x squared?",
    "Explain the difference between affect and effect.",
    "Who was the first person to walk on the moon?",
    "Write a Python function to reverse a string.",
    "How do you calculate compound interest?",
    "Is it correct to say 'between you and I'?",
    "What is the capital of Australia?",
    "Debug this SQL: SELECT * WHERE id=5 FROM users",
    "Solve: if 2x + 3 = 11, what is x?",
    "What does the word 'ephemeral' mean?",
    "Explain how a binary search tree works.",
    "Who wrote Pride and Prejudice?",
    "Rewrite this for clarity: 'The thing is is that'",
    "What is the time complexity of merge sort?",
    "Name the planets in our solar system.",
    "Translate this pseudocode into Python for a bubble sort.",
]


def experiment_1_routing_oracle(client) -> None:
    section("EXPERIMENT 1 / Routing Oracle — which expert handles which input?")

    print("  Simulating a Switch layer with 4 domain experts:")
    for i, name in enumerate(EXPERT_NAMES_4):
        print(f"    Expert {i}: {name}")
    print()
    print("  16 diverse inputs are routed via top-1 dispatch.")
    print("  Router logits are simulated to reflect domain affinity signal.")
    print()

    # Simulate logits with domain-biased signal (would come from learned router in real model).
    rng = np.random.default_rng(42)
    E = 4
    T = len(SAMPLE_INPUTS_16)

    # Domain affinity: each input has a "true" domain that creates a stronger logit signal.
    # This simulates a trained router that has learned domain structure.
    domain_labels = [1, 0, 2, 3, 1, 0, 2, 3, 1, 0, 3, 2, 0, 3, 2, 3]  # ground-truth domain
    logits = rng.normal(0, 0.5, (T, E)).astype(np.float32)
    for t, d in enumerate(domain_labels):
        logits[t, d] += 1.5    # boost the "correct" expert

    result = route(logits, capacity_factor=1.25)

    # Display routing assignments
    subsection("Routing assignments:")
    expert_to_inputs: dict[int, list[str]] = {e: [] for e in range(E)}
    dropped_inputs: list[str] = []

    for t, inp in enumerate(SAMPLE_INPUTS_16):
        if result.dispatch_mask[t].sum() > 0:
            e = int(result.expert_index[t])
            expert_to_inputs[e].append(inp)
        else:
            dropped_inputs.append(inp)

    for e, name in enumerate(EXPERT_NAMES_4):
        load_bar = "█" * int(result.expert_load[e] * 30)
        print(f"\n    Expert {e} ({name}) load={result.expert_load[e]:.2f}  {load_bar}")
        for inp in expert_to_inputs[e]:
            print(f"      {inp}")

    if dropped_inputs:
        print("\n    Dropped (over capacity):")
        for inp in dropped_inputs:
            print(f"      Dropped: {inp}")
    else:
        print("\n    No tokens dropped.")

    print(f"\n  Aux loss: {result.aux_loss:.6f} | Tokens dropped: {result.tokens_dropped}")

    # Now actually process one input per expert with Groq
    subsection("Expert processing - routing and LLM response (1 input per expert):")
    for e, name in enumerate(EXPERT_NAMES_4):
        if not expert_to_inputs[e]:
            continue
        chosen_input = expert_to_inputs[e][0]
        system_prompt = (
            f"You are Expert {e}: a specialist in {name}. "
            f"Answer concisely in 2-3 sentences. "
            f"Plain text only. Do not use markdown, asterisks, bolding, LaTeX, or code blocks."
        )
        response = call_groq(client, system_prompt, chosen_input, max_tokens=180)
        model_says(f"Expert {e} ({name}) processing: {chosen_input}", response)
        time.sleep(0.3)

    # Commentary on routing
    commentary_prompt = (
        f"A Switch Transformer routed 16 diverse inputs to 4 experts: "
        f"{', '.join(EXPERT_NAMES_4)}. "
        f"Expert loads were: {', '.join(f'Expert {e}: {result.expert_load[e]:.2f}' for e in range(E))}. "
        f"Aux loss: {result.aux_loss:.6f}. {result.tokens_dropped} tokens were dropped. "
        f"In 2-3 sentences, explain what this routing pattern tells us about how "
        f"Switch Transformers distribute work across experts. Plain text only, no markdown."
    )
    commentary = call_groq(
        client,
        "You are an ML researcher explaining Switch Transformer routing. Be concise. Plain text only.",
        commentary_prompt,
        max_tokens=200,
    )
    model_says("Routing pattern analysis", commentary)


# ---------------------------------------------------------------------------
# Experiment 2 — Capacity Factor Tradeoff
# ---------------------------------------------------------------------------


def experiment_2_capacity_tradeoff(client) -> None:
    section("EXPERIMENT 2 / Capacity Factor Tradeoff - quality vs throughput")

    print("  Varying capacity factor C from 0.5 to 2.0 on a fixed batch of 64 tokens.")
    print("  Capacity = C * (T / E). Higher C = more buffer = fewer drops = slower.")
    print()

    rng = np.random.default_rng(17)
    T, E = 64, 8
    logits = rng.normal(0, 0.6, (T, E)).astype(np.float32)   # slightly imbalanced

    capacity_values = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    print(f"  {'C':>5}  {'Buffer':>8}  {'Dropped':>9}  {'Drop%':>7}  {'Utilisation':>13}  {'Aux Loss':>10}")
    print("  " + "-" * 62)

    results_summary = []
    for C in capacity_values:
        cap = int(math.ceil(C * T / E))
        r = route(logits, capacity_factor=C)
        drop_pct = r.tokens_dropped / T * 100
        utilisation = (T - r.tokens_dropped) / T * 100
        print(
            f"  {C:>5.2f}  {cap:>8}  {r.tokens_dropped:>9}  "
            f"{drop_pct:>6.1f}%  {utilisation:>12.1f}%  {r.aux_loss:>10.6f}"
        )
        results_summary.append((C, cap, r.tokens_dropped, drop_pct, utilisation))

    subsection("Groq interpretation: choosing the right capacity factor")
    for C, cap, dropped, drop_pct, util in results_summary[::2]:  # commentary on 3 key values
        scenario_prompt = (
            f"In a Switch Transformer layer with T=64 tokens and E=8 experts, "
            f"capacity factor C={C} means each expert has a buffer of {cap} tokens. "
            f"{dropped} tokens were dropped ({drop_pct:.1f}% of the batch), "
            f"utilisation was {util:.1f}%. "
            f"In 2 sentences, explain the practical tradeoff this represents for "
            f"production deployment. Plain text only, no markdown."
        )
        response = call_groq(
            client,
            "You are an ML infrastructure engineer. Answer concisely. Plain text only, no markdown.",
            scenario_prompt,
            max_tokens=200,
        )
        model_says(f"C={C} capacity factor", response)
        time.sleep(0.3)

    subsection("Paper recommendation")
    print("  Training: C=1.25, accept some token drops for speed; aux loss compensates.")
    print("  Inference: C=2.0, zero drops; quality is paramount.")
    print("  The asymmetry matters: dropped training tokens still provide gradient signal")
    print("  through the residual. Dropped inference tokens degrade output quality.")


# ---------------------------------------------------------------------------
# Experiment 3 — Expert Specialisation Probe
# ---------------------------------------------------------------------------


EXPERT_NAMES_8 = [
    "Grammar & Syntax",
    "Mathematics & Logic",
    "World Knowledge & Facts",
    "Code & Technical",
    "Reasoning & Analysis",
    "Creative & Narrative",
    "Multilingual & Translation",
    "Summarisation & Compression",
]

PROBE_PROMPTS = [
    # (prompt, expected_expert_idx, label)
    ("Correct this sentence: 'He don't know nothing about it.'", 0, "grammar"),
    ("What is 17% of 340?", 1, "math"),
    ("In what year did the Berlin Wall fall?", 2, "facts"),
    ("Write a function to check if a number is prime in Python.", 3, "code"),
    ("A bat and a ball cost $1.10. The bat costs $1 more than the ball. How much is the ball?", 4, "reasoning"),
    ("Write the opening line of a novel set on Mars.", 5, "creative"),
    ("Translate 'Good morning, how are you?' into French.", 6, "multilingual"),
    ("Summarise the concept of entropy in one sentence.", 7, "summarisation"),
    # Ambiguous / cross-domain inputs
    ("Explain the difference between supervised and unsupervised learning.", 4, "reasoning"),
    ("Write a haiku about machine learning.", 5, "creative"),
    ("What is the syntax error in: for i in range(10) print(i)?", 3, "code"),
    ("The quick brown fox jumps — is this sentence grammatically correct?", 0, "grammar"),
]


def experiment_3_specialisation_probe(client) -> None:
    section("EXPERIMENT 3 / Expert Specialisation Probe — does routing respect domain?")

    print("  8 virtual experts with distinct specialisations:")
    for i, name in enumerate(EXPERT_NAMES_8):
        print(f"    Expert {i}: {name}")
    print()
    print("  12 prompts are routed via Switch top-1 dispatch.")
    print("  We then check: does the routed expert match the expected domain?")
    print("  Each matched prompt is processed by its assigned expert via Groq.")
    print()

    rng = np.random.default_rng(55)
    E = 8
    T = len(PROBE_PROMPTS)

    # Simulate logits: boost the expected expert with moderate signal
    logits = rng.normal(0, 0.5, (T, E)).astype(np.float32)
    for t, (_, expected_e, _) in enumerate(PROBE_PROMPTS):
        logits[t, expected_e] += 1.2

    result = route(logits, capacity_factor=1.5)

    correct = 0
    routing_table = []
    for t, (prompt, expected_e, label) in enumerate(PROBE_PROMPTS):
        assigned_e = int(result.expert_index[t])
        dispatched = result.dispatch_mask[t].sum() > 0
        match = assigned_e == expected_e and dispatched
        if match:
            correct += 1
        routing_table.append((prompt, expected_e, assigned_e, dispatched, match))

    subsection("Routing assignments vs expected experts:")
    print(f"  {'Prompt (truncated)':<45} {'Expected':>10} {'Assigned':>10} {'Match':>7}")
    print("  " + "-" * 76)
    for prompt, exp_e, asgn_e, dispatched, match in routing_table:
        short = prompt[:42] + "..." if len(prompt) > 42 else prompt
        match_str = f"{Fore.GREEN}✓{Style.RESET_ALL}" if match else f"{Fore.RED}✗{Style.RESET_ALL}"
        drop_note = f"{Fore.RED}[DROPPED]{Style.RESET_ALL}" if not dispatched else ""
        print(f"  {short:<45} {EXPERT_NAMES_8[exp_e][:10]:>10} {EXPERT_NAMES_8[asgn_e][:10]:>10} {match_str:>7} {drop_note}")

    accuracy = correct / T * 100
    print(f"\n  Routing accuracy (simulated signal): {correct}/{T} = {accuracy:.1f}%")
    print(f"  Aux loss: {result.aux_loss:.6f} | Load std-dev: {result.expert_load.std():.4f}")
    print()
    print("  Note: in a real Switch Transformer, the router is a trained linear layer.")
    print("  Here, we inject a 1.2-logit bias toward the expected expert to simulate")
    print("  learned specialisation. Perfect routing is not expected or required.")

    # Process 4 routed prompts with their actual assigned experts
    subsection("Groq expert processing - routed prompts handled by assigned experts:")
    processed = 0
    for prompt, expected_e, assigned_e, dispatched, match in routing_table:
        if not dispatched or processed >= 4:
            continue
        expert_name = EXPERT_NAMES_8[assigned_e]
        system = (
            f"You are Expert {assigned_e}: a specialist in {expert_name}. "
            f"Answer concisely in 2-3 sentences. "
            f"Plain text only. Do not use markdown, asterisks, bolding, LaTeX, or code blocks."
        )
        response = call_groq(client, system, prompt, max_tokens=200)
        routing_note = "✓ correct expert" if match else f"routed to {expert_name} (expected {EXPERT_NAMES_8[expected_e]})"
        model_says(f"Expert {assigned_e} ({expert_name}) [{routing_note}]", response)
        processed += 1
        time.sleep(0.3)

    # Final analysis
    subsection("Expert load distribution:")
    for e, name in enumerate(EXPERT_NAMES_8):
        bar = "█" * int(result.expert_load[e] * 40)
        print(f"    Expert {e} ({name:<30}): {result.expert_load[e]:.3f}  {bar}")

    final_analysis_prompt = (
        f"A Switch Transformer with 8 specialised experts routed 12 diverse prompts. "
        f"Routing accuracy was {accuracy:.1f}% (matching expected expert domains). "
        f"Expert loads ranged from {result.expert_load.min():.3f} to {result.expert_load.max():.3f}. "
        f"Aux loss was {result.aux_loss:.6f}. "
        f"In 3 sentences, explain: (1) why routing accuracy in a real model would be much higher, "
        f"(2) what expert specialisation emergently develops during training, and "
        f"(3) why the aux loss matters even when routing looks balanced on a small batch. "
        f"Plain text only. No markdown."
    )
    final_response = call_groq(
        client,
        "You are an ML researcher explaining Switch Transformer internals. Be concise. Plain text only.",
        final_analysis_prompt,
        max_tokens=350,
    )
    model_says("Final analysis: routing, specialisation, and load balance", final_response)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    print("=" * 76)
    print("  RESEARCHREBUILT · WEEK 19 · SWITCH TRANSFORMER")
    print("  Controlled experiments — Groq-backed MoE simulations")
    print("=" * 76)

    client = make_client()
    if client is None:
        print(
            f"\n  {Fore.YELLOW}Groq reasoning: disabled.{Style.RESET_ALL}"
            "\n  Routing math and stats will run; LLM commentary will be skipped."
            "\n  To enable: add GROQ_API_KEY to your .env file."
        )
    else:
        print(f"\n  {Fore.GREEN}Groq enabled · model: {MODEL}{Style.RESET_ALL}")

    try:
        experiment_1_routing_oracle(client)
        experiment_2_capacity_tradeoff(client)
        experiment_3_specialisation_probe(client)
    except (ValueError, OverflowError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    section("SWITCH TRANSFORMER EXPERIMENTS COMPLETE")
    print("  Completed: routing oracle, capacity tradeoff, specialisation probe.")
    print("  All routing math uses the same equations as switch_math.py. ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
