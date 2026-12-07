# FINAL_TEST_REPORT.md — automated final test suite

Run: 2026-09-22T09:26:02+00:00 · Verdict: **PASS** (12/12 passed)

| Check | Verdict | Detail |
|---|---|---|
| A_data_loading | PASS | dev=162 test=55 |
| B_label_calculation | PASS | 40-row spot check vs WHO thresholds |
| C_patient_split | PASS |  |
| D_feature_extraction | PASS | base=324 v3=45 |
| E_feature_ordering | PASS | config list == loader order |
| F_no_target_leakage | PASS | forbidden=[] |
| G_no_patient_overlap | PASS | all folds group-disjoint |
| H_model_loading | PASS |  |
| I_prediction | PASS |  |
| J_threshold_application | PASS |  |
| K_reproducibility | PASS |  |
| L_security | PASS | 25 files, 0 blocking |

Checks: A data loading · B label calculation · C patient split · D feature extraction · E feature ordering · F no target leakage · G no patient overlap · H model loading · I prediction · J threshold application · K reproducibility · L security.