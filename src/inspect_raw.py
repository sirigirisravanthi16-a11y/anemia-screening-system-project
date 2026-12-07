"""One-off inspection of the raw EYES-DEFY dataset. Read-only; never modifies data/raw."""
import hashlib
import sys
from pathlib import Path

import pandas as pd

RAW = Path("data/raw/dataset anemia")

# ---------------- Excel metadata ----------------
for name in ["India/India.xlsx", "Italy/Italy.xlsx"]:
    p = RAW / name
    xl = pd.ExcelFile(p)
    print(f"\n=== {name} | sheets: {xl.sheet_names}")
    for sh in xl.sheet_names:
        df = xl.parse(sh)
        print(f"--- sheet '{sh}': shape={df.shape}")
        print("columns:", list(df.columns))
        print(df.head(8).to_string())
        print("...dtypes:", dict(df.dtypes.astype(str)))

# ---------------- docx description ----------------
try:
    import docx  # python-docx
    doc = docx.Document(RAW / "Dataset anemia.docx")
    print("\n=== Dataset anemia.docx ===")
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            print(t)
    for i, table in enumerate(doc.tables):
        print(f"--- table {i}: {len(table.rows)} rows x {len(table.columns)} cols")
        for row in table.rows[:15]:
            print(" | ".join(c.text.strip() for c in row.cells))
except ImportError:
    print("\n[python-docx not installed; skipping docx text extraction]")

# ---------------- file inventory ----------------
print("\n=== file inventory ===")
ext_counts = {}
all_files = sorted(RAW.rglob("*"))
files = [f for f in all_files if f.is_file()]
for f in files:
    ext_counts[f.suffix.lower()] = ext_counts.get(f.suffix.lower(), 0) + 1
print("total files:", len(files))
print("by extension:", ext_counts)

jpgs = [f for f in files if f.suffix.lower() == ".jpg"]
pngs = [f for f in files if f.suffix.lower() == ".png"]
print("jpg (originals):", len(jpgs), "| png (ROI variants):", len(pngs))

for country in ["India", "Italy"]:
    subj = sorted((RAW / country).iterdir())
    n_jpg = len([f for f in (RAW / country).rglob("*.jpg")])
    print(f"{country}: subject dirs={len(subj)}, originals={n_jpg}")

# ROI naming variants
suffixes = {}
for f in pngs:
    stem = f.stem
    for tag in ["_forniceal_palpebral", "_forniceal_palplebral", "_forniceal", "_palpebral", "_palplebral"]:
        if stem.endswith(tag):
            suffixes[tag] = suffixes.get(tag, 0) + 1
            break
    else:
        suffixes[stem] = suffixes.get("__other__", 0) + 1
print("ROI name variants:", suffixes)

# ---------------- duplicate detection (hash) ----------------
print("\n=== duplicate hash detection (may take ~1 min for 865 files) ===")
hashes = {}
dups = []
for f in files:
    h = hashlib.md5(f.read_bytes()).hexdigest()
    if h in hashes:
        dups.append((str(f), str(hashes[h])))
    else:
        hashes[h] = f
print("exact duplicate files:", len(dups))
for d in dups[:20]:
    print("  DUP:", d[0], "<->", d[1])

# palpebral vs forniceal_palpebral near-identical sizes hint: check a few pairs
print("\n=== check whether forniceal_palpebral == palpebral content for a sample ===")
sample = RAW / "India/1"
fp = sample / "20200118_164733_forniceal_palpebral.png"
pp = sample / "20200118_164733_palpebral.png"
print("fp == pp bytes:", fp.read_bytes() == pp.read_bytes())
