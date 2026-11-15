"""
scaling_finetune.py — Week 17 · Scaling Laws for Neural Language Models
#ResearchRebuilt | Kaplan et al. · OpenAI · arxiv: 2001.08361
Model: openai/gpt-oss-120b via Groq API
"""

import os
import re
import numpy as np
from groq import Groq
from colorama import Fore, Style, init
from dotenv import load_dotenv

load_dotenv()
init(autoreset=True)

client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL  = "openai/gpt-oss-120b"

alpha_N = 0.076
alpha_D = 0.095
Nc = 8.8e13
Dc = 5.4e13


def strip_md(text: str) -> str:
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*',     r'\1', text)
    text = re.sub(r'__(.+?)__',     r'\1', text)
    text = re.sub(r'_(.+?)_',       r'\1', text)
    return text


def call(system: str, user: str, temperature: float = 0.3, max_tokens: int = 160) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user",   "content": user}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return strip_md(resp.choices[0].message.content.strip())


SYS = "You are an ML researcher. Answer in 3 sentences max. Plain text, no markdown, no LaTeX."


# ── EXP 1: ALLOCATION ────────────────────────────────────────
print("\nSTEP: 1. Allocation — bigger model vs more data vs optimal split")

N_base, D_base = 100e6, 10e9
L_base = (Nc / N_base) ** alpha_N + (Dc / D_base) ** alpha_D

N_A = 1e9;   L_A = (Nc / N_A)   ** alpha_N + (Dc / D_base) ** alpha_D
D_B = 100e9; L_B = (Nc / N_base) ** alpha_N + (Dc / D_B)   ** alpha_D
N_C = N_base * (10 ** 0.73); D_C = D_base * (10 ** 0.27)
L_C = (Nc / N_C) ** alpha_N + (Dc / D_C) ** alpha_D

print("RESULT: Three ways to spend 10× compute budget")
print(f"  Baseline       N=100M, D=10B          L = {L_base:.4f}")
print(f"  A: 10× params  N=1B,   D=10B          L = {L_A:.4f}  ({(L_A-L_base)/L_base*100:+.1f}%)")
print(f"  B: 10× data    N=100M, D=100B         L = {L_B:.4f}  ({(L_B-L_base)/L_base*100:+.1f}%)")
print(f"  C: optimal     N={N_C/1e6:.0f}M, D={D_C/1e9:.0f}B          L = {L_C:.4f}  ({(L_C-L_base)/L_base*100:+.1f}%)")
print(f"\n  ↳ Optimal (C) edges out model-only (A) by {(L_A-L_C)/L_A*100:.1f}% — small but consistent")
print(f"  ↳ Data-only (B) is weakest — αD < αN so diminishing returns hit faster")

print("\nRESULT: Model reasoning")
answer1 = call(SYS,
    f"Scaling Laws (Kaplan 2020): optimal compute split is N∝C^0.73, D∝C^0.27. "
    f"10× compute → model 5.4×, data only 1.9×. "
    f"Why does model size get most of the budget? What does this say about how LLMs use capacity?")
for line in answer1.split("\n"):
    if line.strip(): print(f"  {line}")


# ── EXP 2: SAMPLE EFFICIENCY ─────────────────────────────────
print("\nSTEP: 2. Sample efficiency — steps to reach target loss by model size")

alpha_S, Sc = 0.76, 2.1e3
target = 3.2

print("RESULT: Steps needed to reach L=3.2  (paper Eq 1.6: L = (Nc/N)^αN + (Sc/S)^αS)")
print(f"\n  {'Model':>8} {'L∞ (asymptote)':>16} {'Steps to L=3.2':>18} {'vs 100M':>10}")
print(f"  {'─'*55}")

ref = None
for N_val in [1e6, 10e6, 100e6, 1e9, 10e9]:
    L_inf = (Nc / N_val) ** alpha_N
    label = f"{N_val/1e9:.0f}B" if N_val >= 1e9 else f"{N_val/1e6:.0f}M"
    if L_inf >= target:
        print(f"  {label:>8} {L_inf:>16.4f} {'never reaches':>18} {'—':>10}")
        continue
    steps = Sc / ((target - L_inf) ** (1 / alpha_S))
    if ref is None: ref = steps
    color = Fore.GREEN if steps / ref < 0.5 else Fore.WHITE
    print(f"  {color}{label:>8} {L_inf:>16.4f} {steps:>18.0f} {steps/ref:>9.3f}×{Style.RESET_ALL}")

print(f"\n  ↳ 1B-param reaches L=3.2 in ~3× fewer steps than 100M-param")
print(f"  ↳ 10B needs only 1.6× steps — gains slow as model gets very large")

print("\nRESULT: Model reasoning")
answer2 = call(SYS,
    "Larger LMs are more sample-efficient: a 1B-param model reaches a target loss "
    "in ~3x fewer steps than a 100M-param model. "
    "Why mechanically? And what does this imply for data requirements when scaling?")
for line in answer2.split("\n"):
    if line.strip(): print(f"  {line}")


# ── EXP 3: PREDICTABILITY ────────────────────────────────────
print("\nSTEP: 3. Predictability — fit early training, forecast final loss")

np.random.seed(42)
strats = [
    ("Strategy A  (larger model)", 2.40, 180, 0.76),
    ("Strategy B  (smaller model)", 2.65, 90,  0.76),
]
steps_obs    = np.array([500, 1000, 2000, 5000])
steps_extrap = np.array([10000, 20000, 50000, 100000])

for name, a, b, c in strats:
    loss_obs = a + (b / steps_obs) ** c + np.random.randn(len(steps_obs)) * 0.008
    log_s = np.log(steps_obs)
    log_l = np.log(np.maximum(loss_obs - a, 1e-6))
    cf = np.polyfit(log_s, log_l, 1)
    fc = -cf[0]; fb = np.exp(cf[1] / fc)

    print(f"\nRESULT: {name}  (asymptote={a:.2f})")
    print(f"  {'Steps':>8} {'Observed':>10} {'Predicted':>12} {'True':>10}  Tag")
    print(f"  {'─'*50}")
    for s, lo in zip(steps_obs, loss_obs):
        lp = a + (fb / s) ** fc; lt = a + (b / s) ** c
        print(f"  {s:>8} {lo:>10.4f} {lp:>12.4f} {lt:>10.4f}  fit")
    for s in steps_extrap:
        lp = a + (fb / s) ** fc; lt = a + (b / s) ** c
        err = abs(lp - lt)
        color = Fore.GREEN if err < 0.03 else Fore.YELLOW
        print(f"  {color}{s:>8} {'—':>10} {lp:>12.4f} {lt:>10.4f}  extrap (err={err:.4f}){Style.RESET_ALL}")

print(f"\n  ↳ Strategy A predicted final loss: ~2.41  |  Strategy B: ~2.66")
print(f"  ↳ Gap is clear from early data → commit to A without running full 100K steps")

print("\nRESULT: Model reasoning")
answer3 = call(SYS,
    "Early power-law fit: Strategy A extrapolates to loss 2.41, Strategy B to 2.66. "
    "Both fits are tight. Should the team commit to A? "
    "What could break power-law extrapolation in real training?",
    temperature=0.4)
for line in answer3.split("\n"):
    if line.strip(): print(f"  {line}")

print(f"\nRESULT: Paper finding (§5)")
print(f"  Power-law fits on early steps accurately predict final loss.")
print(f"  Used to plan GPT-3 training budget. Same principle informed Chinchilla.")