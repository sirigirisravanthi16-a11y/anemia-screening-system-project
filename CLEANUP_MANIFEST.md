# CLEANUP_MANIFEST.md — Temporary-file cleanup (classified)

Date: 2026-09-22 · Rule: remove only genuinely temporary artifacts; never touch
results, audits, reproducibility artifacts, or research logs.

## Removed (already gone before V4; listed for the record)

| File | Classification | Reason |
|---|---|---|
| `tmp_watch.py`, `tmp_watch2.py` | watcher scripts | transient run monitors, no research value |
| `tmp_procs.ps1` | debug helper | process listing used once |
| `results/v2_watch2.log` | watcher log | transient |
| `results/_tr_before.json`, `results/_runA.json`, `results/_runB.json` | debug snapshots | determinism-check scratch files |
| `results/package_contents_check/`, `results/v2_final_package/` | staging dirs | zip staging (zip itself kept) |

## Removed now (V4 closure)

| File | Classification | Reason |
|---|---|---|
| `src/__pycache__/` (all `.pyc`) | cache | regenerable; not needed in archive |
| `results/v2_extract_log.txt`, `v2_extract_log2.txt` | extract logs | superseded by per-table skip logs; content preserved in git history (first commit) |

## Deliberately KEPT (research value / required)

- `results/v2_search_log*.txt` (3–7) — stage-by-stage progress of the frozen
  V2 search; required to audit the run history.
- `results/v3_search_log.txt`, `results/v2_final_eval_log.txt`,
  `results/v3_search_log.txt` — closure-run logs referenced by reports.
- `results/v2_experiments/dev_cv_results.backup_4350.csv` — the pre-`key`-column
  checkpoint snapshot referenced by `v2_search.backfill_keys` documentation.
- `archive (4).zip`, `ESAM-main.zip` — original dataset + reference-code
  archives (kept in workspace; **excluded** from the redistributable archive and
  not committed).
- All V1/V2/V3/V4 results, configs, audits, reports, paper package.

## Net effect

Repository root contains no watcher/temp files; `src/` has no caches; the final
archive (FINAL_PROJECT_ARCHIVE.zip) excludes caches, raw data, external zips,
and large intermediate feature tables.
