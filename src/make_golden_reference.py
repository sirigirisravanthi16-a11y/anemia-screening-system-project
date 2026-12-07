"""Step 22 — golden-reference validation for the web inference pipeline.

Picks deterministic dev-cohort subjects, loads their dataset palpebral ROI PNG
(alpha = manual mask), and runs THREE paths:

  A. training pipeline recomputed live: v2_extract_features.load_roi ->
     mask_variants('full') -> apply_preprocess('clahe23') -> bbox crop -> LBP
     -> extract_cropped           (bit-identical to what the model was fit on)
  B. the stored training feature table (CSV round-trip, ~1e-14 precision)
  C. the web inference pipeline: load_roi (upload-equivalent) -> prepare_roi
     -> training-order feature extraction -> frozen model -> threshold

PASS requires A == C exactly (float64) and identical model scores. The CSV
column B is reported for reference only (CSV text storage rounds to ~1e-14).
Writes results/web_inference/inference_validation.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference.features import extract_features, feature_vector  # noqa: E402
from inference.roi import prepare_roi, resolve_mask  # noqa: E402
from v2_extract_features import (  # noqa: E402  (training implementation)
    apply_preprocess, extract_cropped, lbp_hist_for, load_roi, mask_variants)

OUT_DIR = ROOT / "results" / "web_inference"
DEV_SPLIT = ROOT / "data" / "processed" / "splits" / "dev_split.csv"
FEATURES_CSV = ROOT / "data" / "features" / "v2_features_palpebral__full__clahe23.csv"
MODEL_PATH = ROOT / "results" / "final_model.joblib"

N_REFERENCE = 12
THRESHOLD = 0.15
FEATURE_META_COLS = {"patient_id", "country", "sex", "age", "hb_g_dl",
                     "anemia_label", "roi_kind", "mask_variant", "preprocess"}


def vec_checksum(x: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()


def training_features_live(rgb: np.ndarray, mask0: np.ndarray,
                           feature_cols: list) -> np.ndarray:
    """Path A — the exact training computation, run live."""
    mask = mask_variants(mask0)["full"]
    img = apply_preprocess(rgb, "clahe23")
    ys, xs = np.where(mask)
    y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, img.shape[0])
    x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, img.shape[1])
    img_c, mask_c = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    hist = lbp_hist_for(img_c, mask_c)
    feats = extract_cropped(img_c, mask_c, hist)
    return feature_vector(feats, feature_cols)


def main() -> None:
    meta = pd.read_csv(ROOT / "data" / "processed" / "metadata.csv")
    dev_ids = set(pd.read_csv(DEV_SPLIT)["patient_id"])
    meta = meta[meta.patient_id.isin(dev_ids)]

    train = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in train.columns if c not in FEATURE_META_COLS]
    assert len(feature_cols) == 324, f"expected 324 feature cols, got {len(feature_cols)}"

    bundle = joblib.load(MODEL_PATH)
    model, thr = bundle["pipeline"], float(bundle["threshold"])
    assert thr == THRESHOLD and list(bundle["feature_cols"]) == feature_cols

    picks = sorted(dev_ids)[:: max(1, len(dev_ids) // N_REFERENCE)][:N_REFERENCE]

    rows, n_ok = [], 0
    for pid in picks:
        rel = meta.loc[meta.patient_id == pid, "roi_path_palpebral"].iloc[0]
        if not isinstance(rel, str) or rel == "":
            rows.append({"patient_id": pid, "status": "no_palpebral_roi"})
            continue
        loaded = load_roi(ROOT / "data" / "raw" / rel)
        if loaded is None:
            rows.append({"patient_id": pid, "status": "load_failed"})
            continue
        rgb0, mask0 = loaded

        # ---- A. training pipeline recomputed live (golden standard) ----
        ref_vec = training_features_live(rgb0, mask0, feature_cols)

        # ---- B. stored CSV (reference only: CSV text precision ~1e-14) ----
        csv_row = train.loc[train.patient_id == pid, feature_cols].iloc[0]
        csv_vec = np.nan_to_num(csv_row.to_numpy(dtype=np.float64),
                                nan=0.0, posinf=0.0, neginf=0.0)
        csv_max_diff = float(np.max(np.abs(csv_vec - ref_vec)))

        # ---- C. web inference pipeline (upload-equivalent) ----
        rgb, mask = prepare_roi(rgb0, resolve_mask(rgb0, mask0))
        feats, _, _ = extract_features(rgb, mask)
        web_vec = feature_vector(feats, feature_cols)

        exact = bool(np.array_equal(web_vec, ref_vec))
        max_diff = (float(np.max(np.abs(web_vec - ref_vec)))
                    if web_vec.shape == ref_vec.shape else None)

        p_ref = float(model.predict_proba(ref_vec.reshape(1, -1))[0, 1])
        p_csv = float(model.predict_proba(csv_vec.reshape(1, -1))[0, 1])
        p_web = float(model.predict_proba(web_vec.reshape(1, -1))[0, 1])
        pred = ("anemia_screening_positive" if p_web >= thr
                else "anemia_screening_negative")

        rows.append({
            "patient_id": pid, "status": "ok",
            "golden_checksum": vec_checksum(ref_vec),
            "web_checksum": vec_checksum(web_vec),
            "features_exact_match": exact, "max_abs_diff": max_diff,
            "csv_vs_live_max_diff": csv_max_diff,
            "research_score": round(p_ref, 6), "web_score": round(p_web, 6),
            "csv_score": round(p_csv, 6),
            "score_identical": p_ref == p_web, "prediction": pred,
        })
        if exact and p_ref == p_web:
            n_ok += 1

    n_ref = len([r for r in rows if r["status"] == "ok"])
    passed = n_ok == n_ref and n_ok > 0
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_reference_subjects": len(picks),
        "n_exact_match": n_ok,
        "golden_reference_pass": passed,
        "note": ("Golden standard = live recomputation of the training "
                 "pipeline (Path A); the stored CSV rounds to ~1e-14 and is "
                 "reported for reference. Web path C must equal A exactly."),
        "references": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "inference_validation.json").write_text(json.dumps(out, indent=2))
    print(f"golden reference: {n_ok}/{n_ref} exact -> {'PASS' if passed else 'FAIL'}")
    if not passed:
        for r in rows:
            if r.get("status") == "ok" and not r["features_exact_match"]:
                print(f"  MISMATCH {r['patient_id']}: max_abs_diff={r['max_abs_diff']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
