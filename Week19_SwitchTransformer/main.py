#!/usr/bin/env python3
"""Week 19 | ResearchRebuilt — Switch Transformer entry point.

Runs the NumPy mathematical recreation first, then the Groq-backed
routing experiments.

Paper: Fedus, Zoph, Shazeer (2022), "Switch Transformers: Scaling to Trillion
Parameter Models with Simple and Efficient Sparsity", JMLR 2022.
arxiv: 2101.03961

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
    for script in ("switch_math.py", "switch_experiments.py"):
        code = run(script)
        if code != 0:
            return code
    print("\nWEEK 19 SWITCH TRANSFORMER RECREATION COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())