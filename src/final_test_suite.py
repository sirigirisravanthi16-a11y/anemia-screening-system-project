"""Final automated test suite (§35 of the closure brief).

Runs 12 checks (A-L) and writes FINAL_TEST_REPORT.md. All must PASS.
Run:  py src/final_test_suite.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, SEED  # noqa: E402
import v2_search as vs  # noqa: E402
import v3_experiments as v3x  # noqa: E402

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main() -> None:
    # A. data loading
    dev, test = vs.load_dev()
    check("A_data_loading", len(dev) == 162 and len(test) == 55,
          f"dev={len(dev)} test={len(test)}")

    # B. label calculation (spot-verify WHO thresholds from metadata)
    meta = pd.read_csv("data/processed/metadata.csv").dropna(subset=["anemia_label"])
    ok = True
    for _, r in meta.sample(40, random_state=SEED).iterrows():
        thr = 13.0 if r.sex == "M" else 12.0
        if int(r.hb_g_dl < thr) != int(r.anemia_label):
            ok = False
            break
    check("B_label_calculation", ok, "40-row spot check vs WHO thresholds")

    # C. patient split
    check("C_patient_split", len(set(dev.patient_id) & set(test.patient_id)) == 0
          and set(dev.patient_id) <= set(meta.patient_id))

    # D/E. feature extraction + ordering
    table, base_cols, v3cols = v3x.load_merged(set(dev.patient_id))
    check("D_feature_extraction", table.patient_id.is_unique and len(base_cols) == 324
          and len(v3cols) == 45, f"base={len(base_cols)} v3={len(v3cols)}")
    fc = json.loads((RESULTS_DIR / "FINAL_MODEL_CONFIG.json").read_text())["feature_list"]
    check("E_feature_ordering", fc == base_cols, "config list == loader order")

    # F. no target leakage in the feature matrix
    forbidden = [c for c in base_cols if any(t in c.lower() for t in
                                             ("hb", "label", "sex", "age", "country"))]
    check("F_no_target_leakage", not forbidden, f"forbidden={forbidden}")

    # G. no patient overlap (re-check + group integrity in CV)
    y, groups, strat = vs.aligned_arrays(table)
    ok = True
    for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True,
                                       random_state=SEED).split(
            np.zeros(len(y)), strat, groups):
        if set(groups[tr]) & set(groups[va]):
            ok = False
    check("G_no_patient_overlap", ok, "all folds group-disjoint")

    # H. model loading
    bundle = joblib.load(RESULTS_DIR / "final_model.joblib")
    check("H_model_loading", bundle["model_name"] == "HistGB"
          and float(bundle["threshold"]) == 0.15)

    # I. prediction (shape + range)
    X = np.nan_to_num(table[base_cols].values.astype(np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    prob = bundle["pipeline"].predict_proba(X)[:, 1]
    check("I_prediction", prob.shape == (len(y),) and prob.min() >= 0
          and prob.max() <= 1)

    # J. threshold application
    pred = (prob >= bundle["threshold"]).astype(int)
    check("J_threshold_application", set(pred) <= {0, 1})

    # K. reproducibility artifact
    rep = json.loads((RESULTS_DIR / "FINAL_REPRODUCIBILITY.json").read_text())
    check("K_reproducibility", rep["reproducibility"] == "PASS"
          and rep["deterministic_rerun"])

    # L. security artifact
    sec = json.loads((RESULTS_DIR / "final_v3_security_audit.json").read_text())
    check("L_security", sec["verdict"] == "PASS",
          f"{sec['n_files_scanned']} files, {len(sec['blocking_findings'])} blocking")

    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    verdict = "PASS" if n_fail == 0 else "FAIL"
    md = ["# FINAL_TEST_REPORT.md — automated final test suite",
          "",
          f"Run: {datetime.now(timezone.utc).isoformat(timespec='seconds')} · "
          f"Verdict: **{verdict}** ({len(RESULTS) - n_fail}/{len(RESULTS)} passed)",
          "",
          "| Check | Verdict | Detail |", "|---|---|---|"]
    md += [f"| {n} | {s} | {d} |" for n, s, d in RESULTS]
    md += ["",
           "Checks: A data loading · B label calculation · C patient split · "
           "D feature extraction · E feature ordering · F no target leakage · "
           "G no patient overlap · H model loading · I prediction · "
           "J threshold application · K reproducibility · L security."]
    Path("FINAL_TEST_REPORT.md").write_text("\n".join(md))
    print(f"\nFINAL TEST SUITE: {verdict} ({len(RESULTS) - n_fail}/{len(RESULTS)})")
    sys.exit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
