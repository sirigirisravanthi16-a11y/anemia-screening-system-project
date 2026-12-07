"""Follow-up inspection: missing-Hb row, missing jpgs, ID mapping, label distributions."""
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/dataset anemia")

india = pd.read_excel(RAW / "India/India.xlsx")
italy = pd.read_excel(RAW / "Italy/Italy.xlsx")

print("=== India: Number range, gaps ===")
nums = india["Number"].tolist()
print("rows:", len(india), "min:", min(nums), "max:", max(nums), "missing dir numbers:",
      sorted(set(range(min(nums), max(nums) + 1)) - set(nums)))
print("Gender values:", india["Gender"].value_counts().to_dict())
print("Hgb stats:", india["Hgb"].describe().to_dict())
print("Hgb <12:", (india["Hgb"] < 12).sum(), "| Hgb >=12:", (india["Hgb"] >= 12).sum())
print("Note values:", india["Note"].value_counts(dropna=False).to_dict())

print("\n=== Italy: Number range, gaps, missing Hb ===")
nums_i = italy["Number"].tolist()
print("rows:", len(italy), "min:", min(nums_i), "max:", max(nums_i), "missing dir numbers:",
      sorted(set(range(min(nums_i), max(nums_i) + 1)) - set(nums_i)))
print("Gender values:", italy["Gender"].value_counts(dropna=False).to_dict())
print("Hgb dtype object — non-numeric rows:")
hb = pd.to_numeric(italy["Hgb"], errors="coerce")
print(italy.loc[hb.isna()].to_string())
print("Hgb stats:", hb.describe().to_dict())
print("Note values:", italy["Note"].value_counts(dropna=False).head(15).to_dict())
for c in italy.columns:
    if str(c).startswith("Unnamed"):
        vals = italy[c].dropna().unique().tolist()
        if vals:
            print(f"col {c}: {vals[:10]}")

print("\n=== dir vs jpg mapping ===")
for country in ["India", "Italy"]:
    base = RAW / country
    no_jpg = []
    multi_jpg = []
    for d in sorted(base.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 9999):
        jpgs = list(d.glob("*.jpg"))
        if len(jpgs) == 0:
            no_jpg.append(d.name)
        elif len(jpgs) > 1:
            multi_jpg.append((d.name, [j.name for j in jpgs]))
    print(f"{country}: dirs without jpg: {no_jpg} | dirs with >1 jpg: {multi_jpg}")

print("\n=== Italy T-number vs folder number ===")
pairs = []
for d in sorted((RAW / "Italy").iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 99999):
    jpgs = list(d.glob("*.jpg"))
    if jpgs:
        pairs.append((int(d.name), jpgs[0].stem))
print(pairs[:15])
print("...")
print(pairs[-5:])
# is folder number always = T-number + offset or matching Excel Number?
import re
tnums = []
for _, s in pairs:
    m = re.search(r"T_(\d+)_", s)
    tnums.append(int(m.group(1)) if m else None)
fnums = [f for f, _ in pairs]
print("folder == T-num for all?", all(f == t for f, t in zip(fnums, tnums)))
print("sample mismatches:", [(f, t) for f, t in zip(fnums, tnums) if f != t][:20])

print("\n=== India folder number vs Excel Number — files per folder ===")
# India folder names are 1..96; Excel Number 1..95; check which folder is extra
india_dirs = sorted(int(d.name) for d in (RAW / "India").iterdir() if d.name.isdigit())
print("India dirs:", india_dirs)

print("\n=== check ROI presence per subject (all countries) ===")
def roi_counts(country):
    base = RAW / country
    rows = []
    for d in sorted(base.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 99999):
        if not d.is_dir():
            continue
        jpgs = list(d.glob("*.jpg"))
        stems = {j.stem for j in jpgs}
        files = {f.name for f in d.iterdir()}
        has_f = any(("_forniceal" in n and "_pal" not in n) or "_forniceal." in n for n in files)
        has_fp = any(("forniceal_pal" in n) for n in files)
        has_p = any(("_pal" in n and "forniceal" not in n) for n in files)
        rows.append((d.name, len(jpgs), has_f, has_p, has_fp))
    df = pd.DataFrame(rows, columns=["dir", "n_jpg", "forniceal", "palpebral", "combined"])
    return df

for c in ["India", "Italy"]:
    df = roi_counts(c)
    print(f"\n{c}: forniceal={df.forniceal.sum()}, palpebral={df.palpebral.sum()}, combined={df.combined.sum()}")
    miss_f = df.loc[~df.forniceal, "dir"].tolist()
    miss_p = df.loc[~df.palpebral, "dir"].tolist()
    miss_fp = df.loc[~df.combined, "dir"].tolist()
    no_jpg = df.loc[df.n_jpg == 0, "dir"].tolist()
    print(f"  missing forniceal: {miss_f}")
    print(f"  missing palpebral: {miss_p}")
    print(f"  missing combined:  {miss_fp}")
    print(f"  dirs w/o jpg:      {no_jpg}")

# Sex-specific anemia thresholds (WHO): Hb<12 non-pregnant women, Hb<13 men.
print("\n=== WHO sex-specific label preview ===")
def who_label(gender, hb):
    if pd.isna(hb):
        return None
    thr = 13.0 if str(gender).strip().upper().startswith("M") else 12.0
    return 1 if hb < thr else 0

for name, df in [("India", india), ("Italy", italy)]:
    g = df["Gender"].astype(str).str.strip().str.upper().str[0]
    hbnum = pd.to_numeric(df["Hgb"], errors="coerce")
    lab = [who_label(gi, h) for gi, h in zip(g, hbnum)]
    s = pd.Series(lab)
    print(name, "anemic:", (s == 1).sum(), "non-anemic:", (s == 0).sum(), "unlabeled:", s.isna().sum())
