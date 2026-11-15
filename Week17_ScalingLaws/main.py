"""
main.py — Week 17 · Scaling Laws for Neural Language Models
#ResearchRebuilt | Kaplan et al. · OpenAI · arxiv: 2001.08361
"""

import subprocess
import sys
import os


def run(script: str) -> int:
    result = subprocess.run([sys.executable, script], cwd=os.path.dirname(__file__))
    return result.returncode


def main():
    scripts = ["scaling_math.py", "scaling_finetune.py"]
    for script in scripts:
        path = os.path.join(os.path.dirname(__file__), script)
        if not os.path.exists(path):
            print(f"Missing: {script} — skipping.")
            continue
        rc = run(script)
        if rc != 0:
            print(f"{script} exited with code {rc}.")


if __name__ == "__main__":
    main()