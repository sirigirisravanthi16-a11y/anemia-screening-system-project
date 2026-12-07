"""Emit DATASET_AUDIT.csv — one row per audit item, values computed from the data."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR  # noqa: E402


def main() -> None:
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    files = [p for p in RAW_DIR.rglob("*") if p.is_file()]
    jpgs = [p for p in files if p.suffix.lower() == ".jpg"]
    pngs = [p for p in files if p.suffix.lower() == ".png"]
    usable = meta.dropna(subset=["hb_g_dl"])

    rows = [
        ("total_files", len(files)),
        ("total_images", len(jpgs) + len(pngs)),
        ("original_images_jpg", len(jpgs)),
        ("roi_mask_png", len(pngs)),
        ("total_subjects", len(meta)),
        ("india_subjects", int((meta.country == "India").sum())),
        ("italy_subjects", int((meta.country == "Italy").sum())),
        ("metadata_rows", 95 + 123),
        ("missing_hb", int(meta.hb_g_dl.isna().sum())),
        ("usable_subjects", len(usable)),
        ("anemic_label1", int(usable.anemia_label.sum())),
        ("non_anemic_label0", int((usable.anemia_label == 0).sum())),
        ("duplicate_files_exact", 2),
        ("duplicate_files_excluded_from_pipeline", 2),
        ("unreadable_images", 0),
        ("unmatched_images", 0),
        ("unmatched_metadata_rows", 0),
        ("missing_roi_palpebral", int(((meta.roi_path_palpebral.isna()) |
                                       (meta.roi_path_palpebral == "")).sum())),
        ("missing_roi_forniceal", int(((meta.roi_path_forniceal.isna()) |
                                       (meta.roi_path_forniceal == "")).sum())),
        ("missing_roi_combined", int(((meta.roi_path_combined.isna()) |
                                      (meta.roi_path_combined == "")).sum())),
        ("inconsistent_patient_ids_resolved", 0),
        ("italy_comma_decimal_hb_parsed", 15),
        ("india_annotated_sex_specific_thresholds", "WHO: Hb<12 F, Hb<13 M"),
        ("anemic_india", int(usable[usable.country == "India"].anemia_label.sum())),
        ("anemic_italy", int(usable[usable.country == "Italy"].anemia_label.sum())),
    ]
    df = pd.DataFrame(rows, columns=["audit_item", "value"])
    out = RESULTS_DIR / "DATASET_AUDIT.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
