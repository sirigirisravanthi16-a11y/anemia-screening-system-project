# ABSTRACT

**Title**: Machine-Learning Anemia Screening from Conjunctival Photographs: A
Leakage-Safe Classical Pipeline with Acquisition-Robustness and Quality-Control
Analysis

**Background.** Conjunctival pallor is a recognized visual sign of anemia.
Prior work on the public EYES-DEFY-ANEMIA dataset (218 eye photographs with
laboratory hemoglobin) reports colour-feature machine-learning screeners, but
commonly with subject-level leakage risks and single-split reporting.

**Methods.** Using 217 usable subjects (WHO sex-specific Hb thresholds), we
froze a patient-level 75/25 split (162 development / 55 test) and evaluated a
classical-ML-only pipeline: 324 handcrafted colour/texture/spatial features of
the palpebral ROI under CLAHE, model and threshold selected on development
out-of-fold (OOF) predictions only, and the test set used exactly once. We then
ran a 288-configuration ablation of 45 image-quality/ROI-quality/spatial-colour
features (V3) and an acquisition-robustness program (V4): site-held-out
transfer, leakage-safe quality-predictability modelling, a reject-option
retention analysis, and controlled perturbations.

**Results.** The selected HistGradientBoosting model achieved development OOF
F2 = 0.927 and, on the untouched test set (n = 55): **accuracy 83.64% (46/55;
95% CI 71.7–91.1%), sensitivity 86.96%, specificity 81.25%, F2 84.75%, ROC-AUC
92.26%** (TP 20, TN 26, FP 6, FN 3). Quality/spatial feature augmentation did
not improve development OOF F2 (best 0.923 vs 0.927; negative result), and the
≥90% accuracy target was not met. Cross-site transfer collapsed (India→Italy
F2 0.625; Italy→India F2 0.096), while an ExtraTrees quality model predicted
per-subject correctness at ROC-AUC 0.755; restricting to high-quality cases
raised accuracy among retained images from 87.7% (100% coverage) to 92.3% (79.6%
coverage) in development OOF analysis.

**Conclusions.** A strictly leakage-safe classical pipeline reaches useful
research-grade screening performance on this dataset. Site/acquisition
variation — not feature scarcity — is the dominant generalization constraint.
Quality-based reject options are promising for flagging unreliable captures but
require external validation. This is a research screening model; it is not a
clinically validated diagnostic system.

**Keywords**: anemia screening; conjunctival pallor; handcrafted features;
classical machine learning; patient-level evaluation; dataset shift; reject
option.
