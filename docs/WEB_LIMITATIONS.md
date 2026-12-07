# Web Demonstration — Limitations

These limitations apply specifically to the web inference demonstration and
repeat, deliberately, the most important research findings.

## Critical context
1. **Research prototype.** The system is a machine-learning anemia screening
   research prototype. It is **not** a diagnostic system, not a medical
   device, does not provide medical advice, and does not replace a laboratory
   hemoglobin test or a clinician.

2. **Site/acquisition shift is severe.** In V4, cross-site transfer collapsed:
   India→Italy dev F2 **0.625** (AUC 0.886), Italy→India F2 **0.096**
   (AUC 0.582) versus within-site references of 0.955/0.843. The frozen model
   is tuned to the EYES-DEFY acquisition profile; photographs captured with
   other devices, lighting, or anatomical framing may behave materially worse
   than the research numbers suggest.

3. **Small, imbalanced dataset.** 217 usable subjects; the locked test set is
   55 subjects with ±9 pp confidence intervals on accuracy. Prevalence differs
   by site (India vs Italy), which is a possible source of bias.

4. **ROI mismatch risk.** Training used dataset-provided palpebral ROI images
   with manual masks. The website asks the user to crop the inner eyelid; user
   crops are not identical to the training ROI protocol, and the classical
   ROI-assist is a heuristic hint, not a validated segmentation.

5. **Quality gating is research-grade.** The V4-derived quality status
   (sharpness, brightness, contrast, colour signal) is a research wrapper. It
   surfaces warnings and recommends recapture but has not been validated as a
   safety mechanism; predictions are shown with quality context, never hidden.

6. **No external validation.** No independent external dataset was available;
   the 55-subject locked test set is reporting-only.

7. **Score ≠ probability.** The displayed model score is the model's output
   compared to a research threshold. It is not a calibrated probability of
   disease and must not be read as "chance of having anemia".
