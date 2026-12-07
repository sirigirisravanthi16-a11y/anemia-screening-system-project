"""Verify all protected V1/V2/V3/V4 research artifacts are untouched.

Uses git's own tracking (`git status --porcelain` + diff vs HEAD), which
correctly handles line-ending configuration. Exits non-zero on any drift.
Research closure lineage: commit 337d0a7.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROTECTED = [
    "results/V2_LOCKED_CONFIG.json",
    "results/final_v2_model.joblib",
    "results/final_v2_test_results.json",
    "results/final_v2_confusion_matrix.png",
    "results/final_test_errors.csv",
    "results/V1_V2_COMPARISON.csv",
    "results/final_v2_reproducibility.json",
    "results/V3_LOCKED_CONFIG.json",
    "results/final_v3_model.joblib",
    "results/final_v3_test_results.json",
    "results/final_v3_confusion_matrix.png",
    "results/final_v3_test_errors.csv",
    "results/V1_V2_V3_COMPARISON.csv",
    "results/final_v3_reproducibility.json",
    "results/FINAL_MODEL_CONFIG.json",
    "results/final_model.joblib",
    "results/FINAL_REPRODUCIBILITY.json",
    "V2_FINAL_REPORT.md",
    "V3_FINAL_REPORT.md",
    "FINAL_RESEARCH_REPORT.md",
    "V3_AUDIT.md", "V3_MODEL_SELECTION.md", "V3_FEATURE_DICTIONARY.md",
    "V4_MODEL_DECISION.md",
]


def main() -> None:
    problems = []
    for rel in PROTECTED:
        p = ROOT / rel
        if not p.exists():
            problems.append(f"{rel}: MISSING")
            print(f"  MISSING  {rel}")
            continue
        st = subprocess.run(["git", "status", "--porcelain", "--", rel],
                            cwd=ROOT, capture_output=True, text=True)
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel],
            cwd=ROOT, capture_output=True, text=True)
        if st.stdout.strip():
            problems.append(f"{rel}: {st.stdout.strip()}")
            print(f"  MODIFIED {rel}")
        elif tracked.returncode != 0:
            print(f"  ?        {rel}: untracked (on disk, not in git)")
        else:
            print(f"  OK       {rel}")
    if problems:
        print("\nRESEARCH ARTIFACT DRIFT DETECTED:")
        for pr in problems:
            print(" ", pr)
        sys.exit(1)
    print("\nAll protected research artifacts clean vs HEAD "
          "(research closure lineage intact).")


if __name__ == "__main__":
    main()
