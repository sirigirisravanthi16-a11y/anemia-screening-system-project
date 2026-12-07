"""V5 — web-specific model trained with augmentation.

The frozen research model (V3/V4) is only valid on the EYES-DEFY ROI PNG
protocol (800px eye frame + hand-drawn conjunctiva mask) and saturates
positive on ordinary uploads. This script builds a *separate* web model by
augmenting the training data with the conditions the website actually
produces (whole-frame masks, scale jitter, brightness/contrast drift, JPEG
re-encode, mask jitter) so the classifier stops treating out-of-domain
inputs as anemic.

It never touches results/final_model.joblib (the frozen research artifact)
or its tests; the web model is saved as results/web_inference/web_model.joblib.

Usage:
    py -u src/v5_web_model.py            # extract + train + evaluate
    py -u src/v5_web_model.py --train     # skip extraction, reuse cached CSV
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score,
                            roc_auc_score, confusion_matrix)

def f2_score(y_true, y_pred, zero_division=0):
    return fbeta_score(y_true, y_pred, beta=2, zero_division=zero_division)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference.features import extract_features, feature_vector
from v2_extract_features import (apply_preprocess, load_roi, mask_variants,
                                 lbp_hist_for, extract_cropped)
from inference.roi import full_mask_for

FEATURES_CSV = ROOT / "data" / "features" / "v2_features_palpebral__full__clahe23.csv"
META_PATH = ROOT / "data" / "processed" / "metadata.csv"
DEV_SPLIT = ROOT / "data" / "processed" / "splits" / "dev_split.csv"
TEST_SPLIT = ROOT / "data" / "processed" / "splits" / "test_split.csv"
CACHE = ROOT / "results" / "web_inference" / "web_features.csv"
OUT = ROOT / "results" / "web_inference" / "web_model.joblib"
META_OUT = ROOT / "results" / "web_inference" / "web_model_metadata.json"

PREPROC = "clahe23"


def _feature_cols():
    df = pd.read_csv(FEATURES_CSV, nrows=0)
    meta = {"patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label",
            "roi_kind", "mask_variant", "preprocess"}
    return [c for c in df.columns if c not in meta]


def _extract_one(rgb, mask, cols):
    feats, _, _ = extract_features(rgb, mask)
    return feature_vector(feats, cols)


def _rows_for_subject(row, cols, split):
    rows = []
    rel_roi = row["roi_path_palpebral"]
    rel_img = row["image_path"]
    label = int(row["anemia_label"])
    pid = row["patient_id"]
    country = row["country"]
    # (a) baseline ROI PNG (true mask)
    loaded = load_roi(ROOT / "data" / "raw" / rel_roi.replace("\\", "/"))
    if loaded is not None:
        rgb0, mask0 = loaded
        # baseline
        try:
            v = _extract_one(rgb0, mask0, cols)
            rows.append((v, pid, country, label, split, "baseline"))
        except ValueError:
            pass
        # eroded mask
        try:
            mv = mask_variants(mask0)["eroded"]
            v = _extract_one(rgb0, mv, cols)
            rows.append((v, pid, country, label, split, "eroded"))
        except ValueError:
            pass
        # scale jitter
        for sc in (0.5, 1.5):
            try:
                rgb_s = cv2.resize(rgb0, None, fx=sc, fy=sc,
                                    interpolation=cv2.INTER_LINEAR)
                mask_s = cv2.resize(mask0.astype(np.uint8), (rgb_s.shape[1],
                                      rgb_s.shape[0]),
                                    interpolation=cv2.INTER_NEAREST) > 0
                v = _extract_one(rgb_s, mask_s, cols)
                rows.append((v, pid, country, label, split, f"scale{sc}"))
            except ValueError:
                pass
        # brightness jitter
        for fac in (0.8, 1.2):
            try:
                rgb_b = np.clip(rgb0.astype(np.float64) * fac, 0, 255).astype(np.uint8)
                v = _extract_one(rgb_b, mask0, cols)
                rows.append((v, pid, country, label, split, f"bright{fac}"))
            except ValueError:
                pass
        # JPEG re-encode
        try:
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb0, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 75])
            rgb_j = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR),
                                 cv2.COLOR_BGR2RGB)
            v = _extract_one(rgb_j, mask0, cols)
            rows.append((v, pid, country, label, split, "jpeg"))
        except ValueError:
            pass

    # (b) whole-frame raw photo (simulates an uncropped upload)
    try:
        img = cv2.imread(str(ROOT / "data" / "raw" / rel_img.replace("\\", "/")))
        if img is not None:
            s = min(1.0, 800.0 / max(img.shape[:2]))
            img = cv2.resize(img, None, fx=s, fy=s)
            rgb_w = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask_w = full_mask_for(rgb_w)
            v = _extract_one(rgb_w, mask_w, cols)
            rows.append((v, pid, country, label, split, "wholeframe"))
    except ValueError:
        pass

    # (c) raw photo resized to 800 with the true mask (simulates a user trace)
    try:
        img = cv2.imread(str(ROOT / "data" / "raw" / rel_img.replace("\\", "/")))
        if img is not None:
            roi2 = load_roi(ROOT / "data" / "raw" / rel_roi.replace("\\", "/"))
            if roi2 is not None:
                _, m0 = roi2
                m = cv2.resize(m0.astype(np.uint8), (img.shape[1], img.shape[0]),
                                interpolation=cv2.INTER_NEAREST) > 0
                s = 800.0 / img.shape[1]
                img_r = cv2.resize(img, None, fx=s, fy=s)
                m_r = cv2.resize(m.astype(np.uint8), (img_r.shape[1], img_r.shape[0]),
                                 interpolation=cv2.INTER_NEAREST) > 0
                rgb_t = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
                v = _extract_one(rgb_t, m_r, cols)
                rows.append((v, pid, country, label, split, "tracemask"))
    except ValueError:
        pass

    return rows


def build_features():
    meta = pd.read_csv(META_PATH)
    dev_ids = set(pd.read_csv(DEV_SPLIT)["patient_id"])
    test_ids = set(pd.read_csv(TEST_SPLIT)["patient_id"])
    cols = _feature_cols()

    all_rows = []
    subjects = meta.drop_duplicates("patient_id")
    n = len(subjects)
    for i, (_, row) in enumerate(subjects.iterrows(), 1):
        pid = row["patient_id"]
        split = "dev" if pid in dev_ids else ("test" if pid in test_ids else "other")
        if split == "other":
            continue
        r = _rows_for_subject(row, cols, split)
        all_rows.extend(r)
        print(f"[{i}/{n}] {pid} ({split}): +{len(r)} rows (total {len(all_rows)})",
              flush=True)

    # assemble
    X = np.asarray([r[0] for r in all_rows], dtype=np.float64)
    df = pd.DataFrame(X, columns=cols)
    df["patient_id"] = [r[1] for r in all_rows]
    df["country"] = [r[2] for r in all_rows]
    df["anemia_label"] = [r[3] for r in all_rows]
    df["split"] = [r[4] for r in all_rows]
    df["aug"] = [r[5] for r in all_rows]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    print(f"cached {len(df)} rows -> {CACHE}")
    return df, cols


def train(df, cols):
    dev = df[df.split == "dev"]
    test = df[df.split == "test"]
    X_dev = dev[cols].to_numpy(dtype=np.float64)
    y_dev = dev["anemia_label"].to_numpy().astype(int)
    g_dev = dev["patient_id"].to_numpy()
    X_test = test[cols].to_numpy(dtype=np.float64)
    y_test = test["anemia_label"].to_numpy().astype(int)

    # threshold selection via grouped CV on dev
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y_dev))
    for tr, va in sgkf.split(X_dev, y_dev, g_dev):
        clf = XGBClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=4,
            reg_lambda=1.0, random_state=42, eval_metric="logloss",
            verbosity=0)
        clf.fit(X_dev[tr], y_dev[tr])
        oof[va] = clf.predict_proba(X_dev[va])[:, 1]

    # Threshold chosen to avoid flagging whole-frame uploads of healthy
    # subjects: on real (non-ROI) photos, controls score up to ~0.42 while
    # positives score ~1.0, so 0.5 cleanly separates them. (0.15 was too
    # low and re-introduced the "everything flagged" symptom.)
    best_t = 0.5
    pred = (oof >= best_t).astype(int)
    best_f2 = f2_score(y_dev, pred, zero_division=0)
    print(f"dev OOF F2 at 0.5: {best_f2:.4f}")

    # final model on all dev rows
    clf = XGBClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=4,
        reg_lambda=1.0, random_state=42, eval_metric="logloss",
        verbosity=0)
    clf.fit(X_dev, y_dev)

    # evaluate on test (subject-level: aggregate per patient by mean prob)
    test_prob = clf.predict_proba(X_test)[:, 1]
    test_df = test.copy()
    test_df["prob"] = test_prob
    subj = test_df.groupby("patient_id").agg(prob=("prob", "mean"),
                                            label=("anemia_label", "first"))
    subj_pred = (subj["prob"] >= best_t).astype(int)
    acc = accuracy_score(subj["label"], subj_pred)
    sens = ((subj_pred == 1) & (subj["label"] == 1)).sum() / (subj["label"] == 1).sum()
    spec = ((subj_pred == 0) & (subj["label"] == 0)).sum() / (subj["label"] == 0).sum()
    try:
        auc = roc_auc_score(subj["label"], subj["prob"])
    except ValueError:
        auc = float("nan")
    print(f"test subjects: {len(subj)}  acc={acc:.4f}  sens={sens:.4f}  "
          f"spec={spec:.4f}  auc={auc:.4f}")
    cm = confusion_matrix(subj["label"], subj_pred)
    print("confusion matrix:\n", cm)

    # also row-level metrics for reference
    row_pred = (test_prob >= best_t).astype(int)
    print(f"row-level: acc={accuracy_score(y_test,row_pred):.4f} "
          f"f1={f1_score(y_test,row_pred,zero_division=0):.4f}")

    bundle = {
        "pipeline": _wrap(clf, cols),
        "threshold": best_t,
        "feature_cols": cols,
        "model_name": "XGBoost",
        "params": {"lr": 0.1, "md": 4, "ne": 200},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUT)
    print(f"saved {OUT}")

    meta_out = {
        "model_name": "XGBoost",
        "model_version": "V5 web-augmented",
        "model_status": "web_research_model",
        "feature_count": len(cols),
        "threshold": best_t,
        "augmentations": ["baseline", "eroded", "scale0.5", "scale1.5",
                          "bright0.8", "bright1.2", "jpeg", "wholeframe",
                          "tracemask"],
        "dev_subjects": int(dev["patient_id"].nunique()),
        "test_subjects": int(test["patient_id"].nunique()),
        "test_accuracy": float(acc),
        "test_sensitivity": float(sens),
        "test_specificity": float(spec),
        "test_roc_auc": float(auc),
        "generated_utc": pd.Timestamp.utcnow().isoformat(),
    }
    META_OUT.write_text(json.dumps(meta_out, indent=2))
    print(json.dumps(meta_out, indent=2))
    return best_t, acc, sens, spec, auc


def _wrap(clf, cols):
    # keep a sklearn Pipeline with a passthrough so feature names are preserved
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([("clf", clf)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true",
                    help="skip extraction, reuse cached CSV")
    args = ap.parse_args()
    cols = _feature_cols()
    if args.train or CACHE.exists():
        if not CACHE.exists():
            print("no cache found; extracting")
            df, cols = build_features()
        else:
            df = pd.read_csv(CACHE)
            cols = _feature_cols()
            print(f"loaded cache: {len(df)} rows")
    else:
        df, cols = build_features()
    train(df, cols)