"""Shared configuration and paths for the EYES-DEFY ML pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dataset anemia"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
N_SPLITS = 5  # outer stratified-group CV folds

TEST_SIZE = 0.25  # patient-level holdout fraction
# Anemia thresholds (WHO, non-pregnant): Hb < 12 g/dL women, < 13 g/dL men
THRESHOLD_F = 12.0
THRESHOLD_M = 13.0

# Supported ROI variants (including the misspellings found in the raw data)
ROI_SUFFIXES = {
    "forniceal": ["_forniceal.png"],
    "palpebral": ["_palpebral.png", "_palplebral.png", "_papebral.png"],
    "combined": ["_forniceal_palpebral.png", "_forniceal_palplebral.png"],
}
