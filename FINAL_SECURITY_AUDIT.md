# FINAL_SECURITY_AUDIT.md — Final project security audit

Date: 2026-09-22 · Machine-readable result: `results/FINAL_SECURITY_AUDIT.json`.

## Scope & method

Static scan of all 30 project `*.py` files (V1–V4 scripts, final suite, demo),
performed with `src/v2_security_audit.py` (self-scan excluded). Checks:

| Check | Result | Notes |
|---|---|---|
| Hardcoded secrets / API keys / passwords / tokens | **PASS** | no literals matched |
| Private key blocks | **PASS** | none |
| Unsafe pickle / marshal deserialization | **PASS** | none; `joblib.load` used only on this project's own artifacts (`final_v2_model.joblib`, `final_v3_model.joblib`, `final_model.joblib`) |
| `eval` / `exec` / `compile` / `__import__` | **PASS** | 1 informational: idiomatic `__import__("hashlib")` in `src/build_metadata.py` (reviewed; stdlib import, no user input) |
| `os.system` / `subprocess` with `shell=True` | **PASS** | no subprocess usage at all |
| Path traversal literals | **PASS** | all paths built from project-relative `Path` constants |
| Unrestricted file access / destructive FS calls | **PASS** | writes confined to `results/`, `data/features/`, `data/processed/splits/` |
| Secrets in notebooks | **PASS** | no notebooks in repo |
| Accidental data exposure | **PASS** | error CSVs contain only pseudonymous dataset IDs (`india_NNN`/`italy_NNN`) + image-derived statistics; no Hb values, no names, no raw images in results |

## Verdict

**PASS — 0 blocking findings, 1 informational (justified).**

No network code, no credential material, and no unsafe deserialization exists
anywhere in the pipeline. The demo script (`scripts/run_demo.py`) performs local
inference on a dataset row and prints a non-diagnostic research result.
