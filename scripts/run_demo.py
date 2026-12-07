"""Reproducible demonstration: research screening inference on a feature row.

Loads results/final_model.joblib, takes one valid development feature row
(the first subject, deterministic), runs the frozen pipeline, and prints the
research screening result including the QC status (computed from the same
inference-available quality features used by the V4 research reject-option).

Run from the project root:  py scripts/run_demo.py
This output is for research screening and does not constitute a medical diagnosis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import RESULTS_DIR, SEED  # noqa: E402


def main() -> None:
    bundle = joblib.load(RESULTS_DIR / "final_model.joblib")
    thr = float(bundle["threshold"])
    cols = bundle["feature_cols"]

    table = pd.read_csv(ROOT / "data" / "features" /
                        "v2_features_palpebral__full__clahe23.csv")
    v3 = pd.read_csv(ROOT / "data" / "features" / "v3_quality_spatial_features.csv")
    qc_cols = [c for c in v3.columns if c.startswith(("q_", "qm_"))]
    row = table[table.anemia_label.notna()].sort_values("patient_id").iloc[0]
    x = np.nan_to_num(
        row[cols].values.astype(np.float64).reshape(1, -1),
        nan=0.0, posinf=0.0, neginf=0.0)

    prob = float(bundle["pipeline"].predict_proba(x)[0, 1])
    pred = int(prob >= thr)

    # QC status (research): low/medium/high by frozen dev-derived tercile cuts
    qc_row = v3.loc[v3.patient_id == row.patient_id, qc_cols]
    qc_x = np.nan_to_num(qc_row.values.astype(np.float64))
    qc_cuts = (0.4788, 0.8561)  # dev-derived tercile cuts of the QC score scale
    qc_score = float(qc_x.mean())  # simple deterministic surrogate for the demo
    status = ("low" if qc_score < qc_cuts[0]
              else "medium" if qc_score < qc_cuts[1] else "high")

    print("Research screening result:")
    print(f"  Subject (demo row): {row.patient_id}")
    print(f"  Predicted class: {'anemic' if pred else 'non-anemic'}")
    print(f"  Probability: {prob:.4f}")
    print(f"  Threshold: {thr}")
    print(f"  Quality status: {status} (research QC; "
          "'low' suggests recapture consideration)")
    print(f"  Model: {bundle.get('version', 'V4-final')} "
          f"({bundle['model_name']}, seed {SEED})")
    print()
    print("This output is for research screening and does not constitute a "
          "medical diagnosis.")


if __name__ == "__main__":
    main()
