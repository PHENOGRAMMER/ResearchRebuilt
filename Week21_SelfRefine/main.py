#!/usr/bin/env python3
"""Week 21 | ResearchRebuilt — Self-Refine entry point.

Runs the NumPy mathematical recreation first, then the Groq-backed
FEEDBACK -> REFINE experiments.

Paper: Madaan et al. (2023), "Self-Refine: Iterative Refinement with
Self-Feedback", NeurIPS 2023. arxiv: 2303.17651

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
    for script in ("selfrefine_math.py", "selfrefine_experiments.py"):
        code = run(script)
        if code != 0:
            return code
    print("\nWEEK 21 SELF-REFINE RECREATION COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())