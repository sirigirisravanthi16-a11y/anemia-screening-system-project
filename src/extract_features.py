"""Feature extraction from EYES-DEFY ROI PNGs (alpha mask = provided segmentation).

For every subject and ROI kind (palpebral / forniceal / combined) we compute
documented color + statistical features strictly inside the provided alpha mask,
with two preprocessing variants: raw and CLAHE color constancy.

Read-only on data/raw; outputs one CSV per (roi_kind, preprocess) under data/features/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402

ROI_COL = {
    "palpebral": "roi_path_palpebral",
    "forniceal": "roi_path_forniceal",
    "combined": "roi_path_combined",
}
PERC = [10, 25, 75, 90]


def apply_clahe(rgb: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel of Lab (color constancy); input RGB uint8 -> RGB uint8."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB)


def load_roi(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load ROI PNG -> (rgb uint8 pixels of masked region, binary mask)."""
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None:
        return None
    if data.ndim == 3 and data.shape[2] == 4:
        bgr = data[:, :, :3]
        alpha = data[:, :, 3]
    elif data.ndim == 3 and data.shape[2] == 3:
        bgr = data
        alpha = None
    else:
        bgr = data
        alpha = None
    if bgr.dtype != np.uint8:
        if bgr.dtype == np.uint16:
            bgr = (bgr.astype(np.float64) / 257.0).astype(np.uint8)
        else:
            bgr = cv2.normalize(bgr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if alpha is not None and alpha.dtype != np.uint8:
        alpha = cv2.normalize(alpha, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # background is pure black with alpha 0; keep only opaque pixels that are not black
    if alpha is None:
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
    mask = (alpha > 0) & np.any(rgb > 0, axis=2)
    if mask.sum() < 500:  # degenerate mask guard
        return None
    return rgb, mask


def channel_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    """Statistics for one 1-D channel array."""
    if x.size == 0:
        return {}
    q = np.percentile(x, PERC)
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_median": float(np.median(x)),
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_p10": float(q[0]),
        f"{prefix}_p25": float(q[1]),
        f"{prefix}_p75": float(q[2]),
        f"{prefix}_p90": float(q[3]),
    }


def extract_features(rgb: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Compute the full documented feature set inside the mask."""
    px = rgb[mask].astype(np.float64)  # (N,3) RGB in 0..255
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    feats: dict[str, float] = {}

    # ---- RGB statistics ----
    for ch, arr in zip("rgb", (r, g, b)):
        feats.update(channel_stats(arr, f"rgb_{ch}"))

    # ---- channel ratios and differences (pallor-related chromaticity) ----
    eps = 1e-6
    feats["ratio_R_over_G"] = float(np.mean(r / (g + eps)))
    feats["ratio_R_over_B"] = float(np.mean(r / (b + eps)))
    feats["ratio_G_over_B"] = float(np.mean(g / (b + eps)))
    feats["diff_R_minus_G"] = float(np.mean(r - g))
    feats["diff_R_minus_B"] = float(np.mean(r - b))
    feats["diff_G_minus_B"] = float(np.mean(g - b))

    # ---- HSV statistics ----
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float64)
    hsv_px = hsv[mask]
    feats.update(channel_stats(hsv_px[:, 0], "hsv_h"))
    feats.update(channel_stats(hsv_px[:, 1], "hsv_s"))
    feats.update(channel_stats(hsv_px[:, 2], "hsv_v"))
    # High-Hue-Ratio: fraction of near-red hue pixels (ESAM-style, conceptually adapted)
    feats["hsv_high_hue_ratio"] = float(np.mean(hsv_px[:, 0] > 170))

    # ---- CIE Lab statistics (OpenCV L in 0..255 scale) ----
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float64)
    lab_px = lab[mask]
    feats.update(channel_stats(lab_px[:, 0], "lab_l"))
    feats.update(channel_stats(lab_px[:, 1], "lab_a"))
    feats.update(channel_stats(lab_px[:, 2], "lab_b"))
    # a*-b* difference: redness vs yellowness balance of the conjunctiva
    feats["lab_ab_diff_mean"] = float(np.mean(lab_px[:, 1] - lab_px[:, 2]))

    # ---- grayscale brightness / entropy ----
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray_px = gray[mask]
    feats["gray_brightness_mean"] = float(np.mean(gray_px))
    hist = np.histogram(gray_px, bins=256, range=(0, 256))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    feats["gray_entropy"] = float(-(p * np.log2(p)).sum())

    # ---- simple spatial statistics (optional group: center-vs-edge shading) ----
    ys, xs = np.where(mask)
    cy, cx = ys.mean(), xs.mean()
    dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2) + 1e-6
    feats["spatial_gray_center_minus_edge"] = float(
        np.mean(gray_px[dist < np.median(dist)]) - np.mean(gray_px[dist >= np.median(dist)])
    )
    return feats


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    rows_out = {key: [] for key in ["palpebral", "forniceal", "combined"]}

    for _, row in meta.iterrows():
        roi_rel = row[ROI_COL["palpebral"]]  # placeholder to keep flake quiet
        for kind in rows_out:
            rel = row[ROI_COL[kind]]
            if not isinstance(rel, str) or rel == "":
                continue
            path = RAW_DIR.parent / rel
            loaded = load_roi(path)
            if loaded is None:
                print(f"  !! unreadable/degenerate ROI: {rel}")
                continue
            rgb, mask = loaded
            for variant in ["raw", "clahe"]:
                img = apply_clahe(rgb) if variant == "clahe" else rgb
                f = extract_features(img, mask)
                f.update({
                    "patient_id": row["patient_id"],
                    "country": row["country"],
                    "sex": row["sex"],
                    "age": row["age"],
                    "hb_g_dl": row["hb_g_dl"],
                    "anemia_label": row["anemia_label"],
                    "roi_kind": kind,
                    "preprocess": variant,
                })
                rows_out[kind].append(f)

    for kind, rows in rows_out.items():
        df = pd.DataFrame(rows)
        out = FEATURES_DIR / f"features_{kind}.csv"
        df.to_csv(out, index=False)
        n_feat = df.shape[1] - 8
        print(f"{kind}: {df.shape[0]} rows x {n_feat} features -> {out}")


if __name__ == "__main__":
    main()
