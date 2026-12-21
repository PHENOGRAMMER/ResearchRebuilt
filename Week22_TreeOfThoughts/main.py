#!/usr/bin/env python3
"""Week 22 | ResearchRebuilt — Tree of Thoughts entry point.

Runs the exact-arithmetic recreation first (no API), then the model experiments
(Gemini by default, Groq with TOT_PROVIDER=groq).

Paper: Yao et al. (2023), "Tree of Thoughts: Deliberate Problem Solving with Large
Language Models", NeurIPS 2023. arxiv: 2305.10601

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
    for script in ("tot_math.py", "tot_experiments.py"):
        code = run(script)
        if code != 0:
            return code
    print("\nWEEK 22 TREE OF THOUGHTS RECREATION COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())