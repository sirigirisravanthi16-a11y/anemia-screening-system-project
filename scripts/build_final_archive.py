"""Build FINAL_PROJECT_ARCHIVE.zip reproducibly (no raw data, no caches).

Includes: src/, scripts/, docs (*.md at root), literature/, paper/,
requirements/environment, README, split ID lists, and key result artifacts.
Excludes: data/raw, feature tables, external zips, caches, tmp files.
Run:  py scripts/build_final_archive.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_FILES = [
    # governance / status
    "README.md", "FINAL_MANIFEST.json", "PROJECT_STATUS_FINAL.md",
    "FINAL_RESEARCH_REPORT.md", "FINAL_RESULTS.csv", "FINAL_VERSION_COMPARISON.csv",
    "FINAL_VERSION_COMPARISON.md", "FINAL_LEAKAGE_AUDIT.md", "FINAL_SECURITY_AUDIT.md",
    "FINAL_SECURITY_AUDIT.json" if (ROOT / "results" / "FINAL_SECURITY_AUDIT.json").exists()
    else "results/FINAL_SECURITY_AUDIT.json",
    "FINAL_DATA_INTEGRITY.md", "FINAL_TEST_REPORT.md", "FINAL_ERROR_ANALYSIS.md",
    "FINAL_FEATURE_IMPORTANCE.md", "DATASET_BIAS_AND_LIMITATIONS.md",
    "NOVELTY_AND_CONTRIBUTION.md", "LITERATURE_VERIFICATION.md",
    "EXTERNAL_CODE_AUDIT.md", "DATA_LICENSE_NOTES.md", "DATA_DOWNLOAD_INSTRUCTIONS.md",
    "EXTERNAL_VALIDATION.md", "REPRODUCTION_GUIDE.md",
    "environment_final.txt", "requirements_final.txt", "requirements.txt",
    # version reports / audits
    "FINAL_REPORT.md", "AUDIT_REPORT.md", "DATASET_AUDIT.md", "LABEL_DEFINITION.md",
    "FEATURE_DICTIONARY.md", "V2_FINAL_REPORT.md", "V3_AUDIT.md",
    "V3_FEATURE_DICTIONARY.md", "V3_MODEL_SELECTION.md", "V3_QUALITY_ANALYSIS.md",
    "V3_ERROR_ANALYSIS.md", "V3_DATA_INTEGRITY.md", "V3_FINAL_REPORT.md",
    "V4_PRE_AUDIT.md", "V4_SITE_ROBUSTNESS.md", "V4_QUALITY_PREDICTABILITY.md",
    "V4_REJECT_OPTION.md", "V4_QUALITY_STRATA.md", "V4_MODEL_DECISION.md",
    "CLEANUP_MANIFEST.md",
]
INCLUDE_DIRS = ["src", "scripts", "literature", "paper"]
RESULT_FILES = [
    "FINAL_MODEL_CONFIG.json", "FINAL_REPRODUCIBILITY.json", "FINAL_RESULTS.csv",
    "FINAL_VERSION_COMPARISON.csv", "V4_MODEL_DECISION.json",
    "V4_SITE_ROBUSTNESS.csv", "V4_QUALITY_PREDICTABILITY.csv",
    "V4_REJECT_OPTION_RESULTS.csv", "V4_ROBUSTNESS_ABLATION.csv",
    "V3_ABLATION_RESULTS.csv", "V3_LOCKED_CONFIG.json", "V2_LOCKED_CONFIG.json",
    "V3_THRESHOLD_SENSITIVITY.csv", "final_model.joblib",
    "final_feature_importance.csv", "final_feature_importance.png",
    "final_v2_test_results.json", "final_v3_test_results.json",
    "final_v2_model.joblib", "final_v3_model.joblib",
    "final_test_errors.csv", "final_v3_test_errors.csv",
    "final_test_integrity.json", "final_v2_reproducibility.json",
    "final_v3_reproducibility.json",
]
RESULT_DIRS = ["v3", "v4", "paper", "data_integrity", "baseline_v1"]
SPLIT_FILES = ["data/processed/splits/dev_split.csv",
               "data/processed/splits/test_split.csv"]
EXCLUDE_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def main() -> None:
    out = ROOT / "FINAL_PROJECT_ARCHIVE.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in INCLUDE_FILES:
            p = ROOT / rel
            if p.exists():
                z.write(p, rel)
                n += 1
        for d in INCLUDE_DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and not (set(p.parts) & EXCLUDE_PARTS):
                    z.write(p, p.relative_to(ROOT))
                    n += 1
        for rel in RESULT_FILES:
            p = ROOT / "results" / rel
            if p.exists():
                z.write(p, f"results/{rel}")
                n += 1
        for d in RESULT_DIRS:
            for p in sorted((ROOT / "results" / d).rglob("*")):
                if p.is_file() and not (set(p.parts) & EXCLUDE_PARTS):
                    z.write(p, p.relative_to(ROOT))
                    n += 1
        for rel in SPLIT_FILES:
            p = ROOT / rel
            if p.exists():
                z.write(p, rel)
                n += 1
    print(f"FINAL_PROJECT_ARCHIVE.zip: {n} entries, "
          f"{out.stat().st_size/1e6:.2f} MB (no raw data, no caches)")


if __name__ == "__main__":
    main()
