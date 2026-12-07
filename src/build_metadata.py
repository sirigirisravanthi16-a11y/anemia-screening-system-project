"""Build a clean metadata.csv from the raw EYES-DEFY Excel files and folder structure.

Read-only on data/raw. Outputs data/processed/metadata.csv with one row per subject.
"""
from __future__ import annotations

import re
import sys

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from config import RAW_DIR, PROCESSED_DIR, THRESHOLD_F, THRESHOLD_M  # noqa: E402

REQUIRED_COLS = {"Number", "Hgb", "Gender", "Age"}


def parse_hb(v):
    """Parse Hb to float; handles comma decimals and the '_' placeholder."""
    if pd.isna(v):
        return None
    s = str(v).strip().replace(",", ".")
    if s in {"", "_", "-", "NA", "NaN"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def scan_subject_dirs(country: str) -> dict[int, dict]:
    """Map folder Number -> jpg path + ROI variant paths (handles typos)."""
    base = RAW_DIR / country
    out: dict[int, dict] = {}
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        m = re.fullmatch(r"(\d+)", d.name)
        if not m:
            continue
        num = int(m.group(1))
        jpgs = sorted(d.glob("*.jpg"))
        info = {
            "dir": d,
            "jpg": jpgs[0] if jpgs else None,
            "roi": {"forniceal": None, "palpebral": None, "combined": None},
        }
        for f in sorted(d.glob("*.png")):
            name = f.name.lower()
            if "(1)" in name:  # known duplicate copies
                continue
            if "forniceal_pal" in name:
                info["roi"]["combined"] = f
            elif "papebral" in name or ("pal" in name and "forniceal" not in name):
                info["roi"]["palpebral"] = f
            elif "forniceal" in name:
                info["roi"]["forniceal"] = f
        out[num] = info
    return out


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    problems = []

    for country, xlsx in [("India", RAW_DIR / "India" / "India.xlsx"),
                          ("Italy", RAW_DIR / "Italy" / "Italy.xlsx")]:
        df = pd.read_excel(xlsx, sheet_name="Foglio1")
        missing = REQUIRED_COLS - set(df.columns)
        assert not missing, f"{xlsx}: missing expected columns {missing}"
        dirs = scan_subject_dirs(country)

        for _, r in df.iterrows():
            num = int(r["Number"])
            hb = parse_hb(r["Hgb"])
            sex = str(r["Gender"]).strip().upper()[:1]
            age = int(r["Age"]) if pd.notna(r["Age"]) else None
            note = "" if pd.isna(r["Note"]) else str(r["Note"]).strip()
            if num not in dirs:
                problems.append(f"{country} #{num}: no image folder")
                continue
            info = dirs[num]
            if info["jpg"] is None:
                problems.append(f"{country} #{num}: folder has no jpg")
            if hb is None:
                problems.append(f"{country} #{num}: Hb missing/unusable ({r['Hgb']!r})")
            if sex not in {"M", "F"}:
                problems.append(f"{country} #{num}: unexpected sex {sex!r}")

            # label strictly from WHO sex-specific threshold
            label = None
            if hb is not None and sex in {"M", "F"}:
                thr = THRESHOLD_M if sex == "M" else THRESHOLD_F
                label = int(hb < thr)

            rel = lambda p: str(p.relative_to(RAW_DIR.parent)) if p else ""  # noqa: E731
            rows.append({
                "patient_id": f"{country.lower()}_{num:03d}",
                "country": country,
                "folder_number": num,
                "age": age,
                "sex": sex if sex in {"M", "F"} else "",
                "hb_g_dl": hb,
                "anemia_label": label,
                "image_path": rel(info["jpg"]),
                "roi_path_palpebral": rel(info["roi"]["palpebral"]),
                "roi_path_forniceal": rel(info["roi"]["forniceal"]),
                "roi_path_combined": rel(info["roi"]["combined"]),
                "metadata_note": note,
            })

    meta = pd.DataFrame(rows).sort_values(["country", "folder_number"]).reset_index(drop=True)
    out = PROCESSED_DIR / "metadata.csv"
    meta.to_csv(out, index=False)

    print(f"rows written: {len(meta)} -> {out}")
    usable = meta.dropna(subset=["hb_g_dl"])
    print(f"usable (Hb ok): {len(usable)} | missing Hb: {meta.hb_g_dl.isna().sum()}")
    print("label counts (usable):", usable.anemia_label.value_counts().to_dict())
    print("by country:", meta.country.value_counts().to_dict())
    for kind in ["palpebral", "forniceal", "combined"]:
        n = meta[f"roi_path_{kind}"].ne("").sum()
        print(f"ROI {kind}: present for {n}/{len(meta)} subjects")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" -", p)
    dup = meta.image_path.duplicated()
    print("duplicate image paths:", int(dup.sum()))


if __name__ == "__main__":
    main()
