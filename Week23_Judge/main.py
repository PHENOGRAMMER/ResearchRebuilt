#!/usr/bin/env python3
"""Week 23 | ResearchRebuilt — LLM-as-a-Judge entry point.

Runs the exact-calculation recreation first (no API), then the judge-bias
experiments (Gemini by default, Groq with JUDGE_PROVIDER=groq).

Paper: Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
NeurIPS 2023 (Datasets and Benchmarks). arxiv: 2306.05685

Run:
    python main.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run(script: str) -> int:
    path = Path(__file__).resolve().parent / script
    if not path.exists():
        print(f"Missing script: {script}")
        return 1
    print(f"\n>>> Running {script}\n", flush=True)
    completed = subprocess.run([sys.executable, str(path)], cwd=path.parent)
    if completed.returncode != 0:
        print(f"{script} exited with code {completed.returncode}.")
    return completed.returncode


def main() -> int:
    for script in ("judge_math.py", "judge_experiments.py"):
        code = run(script)
        if code != 0:
            return code
    print("\nWEEK 23 LLM-AS-A-JUDGE RECREATION COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())