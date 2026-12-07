"""Probe ROI PNG format: channels, alpha, background, mask vs segmented-image nature."""
from pathlib import Path

import cv2
import numpy as np

RAW = Path("data/raw/dataset anemia")

probes = [
    RAW / "India/1/20200118_164733_palpebral.png",
    RAW / "India/1/20200118_164733_forniceal.png",
    RAW / "India/1/20200118_164733_forniceal_palpebral.png",
    RAW / "Italy/7/7.png",
    RAW / "Italy/95/T_64_20190612_092742_palplebral.png",
]
italy_jpg = list((RAW / "Italy/7").glob("*.jpg"))[0]

for p in probes:
    if p is None or not p.exists():
        print("MISSING:", p)
        continue
    flags = cv2.IMREAD_UNCHANGED
    img = cv2.imread(str(p), flags)
    print(f"\n=== {p.name} | shape={None if img is None else img.shape} dtype={None if img is None else img.dtype}")
    if img is None:
        continue
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3]
        print("  alpha uniq:", np.unique(a)[:10], "| alpha==0 frac:", (a == 0).mean())
        rgb = img[:, :, :3]
        solid = a > 0
    else:
        rgb = img
        solid = None
    # color distribution
    px = rgb.reshape(-1, rgb.shape[-1]) if rgb.ndim == 3 else rgb.reshape(-1, 1)
    uniq, counts = np.unique(px, axis=0, return_counts=True)
    order = np.argsort(-counts)
    print("  top colors:", [(uniq[i].tolist(), int(counts[i])) for i in order[:5]])
    n_uniq = len(uniq)
    print("  unique colors:", n_uniq, "| min/max:", px.min(0), px.max(0))

# original jpg for the same subject
jpg = cv2.imread(str(italy_jpg))
print("\n=== original jpg:", italy_jpg.name, jpg.shape)
pp = cv2.imread(str(RAW / "Italy/7/7.png"), cv2.IMREAD_UNCHANGED)
if pp is not None and pp.ndim == 3 and pp.shape[2] == 4:
    print("palpebral png shape:", pp.shape, "alpha unique:", np.unique(pp[:, :, 3])[:10])
    ys, xs = np.where(pp[:, :, 3] > 0)
    if len(ys):
        print("alpha>0 bbox: y", ys.min(), ys.max(), "x", xs.min(), xs.max())
