"""V3 — quality/spatial feature extraction (extends V2 without touching it).

Computes ONLY the new V3 columns per subject, for the locked V2 viewpoint
(palpebral ROI, full mask, clahe23 preprocessing), reusing the V2 loaders so
that image semantics are identical:

  image quality (13):
    q_brightness_mean, q_brightness_std, q_contrast_rms,
    q_brightness_p05, q_brightness_p95, q_dynamic_range,
    q_clipped_hi_frac, q_clipped_lo_frac,
    q_low_intensity_frac, q_high_intensity_frac,
    q_saturation_mean, q_saturation_std,
    q_gray_entropy_extra  (64-bin entropy, complementary scale to V2 256-bin)

  ROI/mask quality (8):
    qm_bbox_w, qm_bbox_h, qm_valid_pixels,
    qm_bbox_fill_ratio, qm_extent, qm_compactness,
    qm_occupancy_q25, qm_occupancy_q75

  spatial color (24):
    qs_q{1..4}_{rgb_mean,rgb_std,rgb_median,sat_mean,lab_a_mean,lab_b_mean}
    (2x2 quadrants of the mask bounding box intersected with the mask;
    quadrants numbered 1..4 as top-left, top-right, bottom-left, bottom-right)

Total: 45 new features. All computed from image content available at inference
time; no label/Hb/demographic information is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_extract_features as v2x  # noqa: E402  (reuse loaders)
from config import FEATURES_DIR, PROCESSED_DIR  # noqa: E402

ROI_COL = v2x.ROI_COL
META = ["patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label"]

# locked V2 viewpoint
ROI_KIND, MASK_VARIANT, PREPROC = "palpebral", "full", "clahe23"


def quality_features(img: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    px = img[mask].astype(np.float64)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b  # Rec.601 luma on masked px
    f: dict[str, float] = {
        "q_brightness_mean": float(np.mean(gray)),
        "q_brightness_std": float(np.std(gray)),
        "q_contrast_rms": float(np.sqrt(np.mean((gray - gray.mean()) ** 2))),
        "q_brightness_p05": float(np.percentile(gray, 5)),
        "q_brightness_p95": float(np.percentile(gray, 95)),
        "q_dynamic_range": float(np.percentile(gray, 95) - np.percentile(gray, 5)),
        "q_clipped_hi_frac": float(np.mean((r >= 254) & (g >= 254) & (b >= 254))),
        "q_clipped_lo_frac": float(np.mean((r <= 1) & (g <= 1) & (b <= 1))),
        "q_low_intensity_frac": float(np.mean(gray < 32)),
        "q_high_intensity_frac": float(np.mean(gray > 223)),
    }
    hsv_img = _hsv(img)
    sat = hsv_img[mask][:, 1]
    f["q_saturation_mean"] = float(np.mean(sat))
    f["q_saturation_std"] = float(np.std(sat))
    hist = np.histogram(gray, bins=64, range=(0, 256))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    f["q_gray_entropy_extra"] = float(-(p * np.log2(p)).sum())
    return f


def _hsv(img: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float64)


def mask_quality_features(mask: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(mask)
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    area = float(mask.sum())
    # perimeter via 4-neighbour boundary count (mathematically simple, deterministic)
    m = mask.astype(np.uint8)
    up = np.zeros_like(m); up[1:, :] = m[:-1, :]
    dn = np.zeros_like(m); dn[:-1, :] = m[1:, :]
    lf = np.zeros_like(m); lf[:, 1:] = m[:, :-1]
    rt = np.zeros_like(m); rt[:, :-1] = m[:, 1:]
    perimeter = float((((m - up) == 1) | ((m - dn) == 1) |
                       ((m - lf) == 1) | ((m - rt) == 1)).sum())
    # occupancy: mask fraction per horizontal band (8 bands of the bbox)
    bands = np.array_split(np.arange(ys.min(), ys.max() + 1), 8)
    occ = [float(mask[b0[0]:b0[-1] + 1, :].mean()) for b0 in bands]
    return {
        "qm_bbox_w": bw, "qm_bbox_h": bh,
        "qm_valid_pixels": area,
        "qm_bbox_fill_ratio": float(area / (bw * bh)),
        "qm_extent": float(area / (bw * bh)),  # same def here; kept for dictionary clarity
        "qm_compactness": float(4.0 * np.pi * area / max(perimeter ** 2, 1.0)),
        "qm_occupancy_q25": float(np.percentile(occ, 25)),
        "qm_occupancy_q75": float(np.percentile(occ, 75)),
    }


def spatial_color_features(img: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    ys, xs = np.where(mask)
    ymid = (ys.min() + ys.max()) // 2
    xmid = (xs.min() + xs.max()) // 2
    f: dict[str, float] = {}
    h, w = mask.shape
    region = np.zeros_like(mask)
    region[:ymid + 1, :xmid + 1] = True
    q1 = region.copy()
    region = np.zeros_like(mask)
    region[:ymid + 1, xmid + 1:w] = True
    q2 = region.copy()
    region = np.zeros_like(mask)
    region[ymid + 1:h, :xmid + 1] = True
    q3 = region.copy()
    region = np.zeros_like(mask)
    region[ymid + 1:h, xmid + 1:w] = True
    q4 = region.copy()
    quads = {1: q1 & mask, 2: q2 & mask, 3: q3 & mask, 4: q4 & mask}

    px = img.astype(np.float64)
    sat = _hsv(img)[:, :, 1]
    lab = _lab(img)
    # neutral fill for (near-)empty quadrants: the subject's own whole-mask
    # statistic (computed from the same image, available at inference; slanted
    # crescent masks can leave a quadrant with almost no tissue)
    gv = px[mask]
    fill = {"rgb_mean": float(np.mean(gv)), "rgb_std": float(np.std(gv)),
            "rgb_median": float(np.median(gv)),
            "sat_mean": float(np.mean(sat[mask])),
            "lab_a_mean": float(np.mean(lab[:, :, 1][mask])),
            "lab_b_mean": float(np.mean(lab[:, :, 2][mask]))}
    for q, m in quads.items():
        n = int(m.sum())
        if n < 20:
            for s in fill:
                f[f"qs_q{q}_{s}"] = fill[s]
            continue
        v = px[m]
        f[f"qs_q{q}_rgb_mean"] = float(np.mean(v))
        f[f"qs_q{q}_rgb_std"] = float(np.std(v))
        f[f"qs_q{q}_rgb_median"] = float(np.median(v))
        f[f"qs_q{q}_sat_mean"] = float(np.mean(sat[m]))
        f[f"qs_q{q}_lab_a_mean"] = float(np.mean(lab[:, :, 1][m]))
        f[f"qs_q{q}_lab_b_mean"] = float(np.mean(lab[:, :, 2][m]))
    return f


def _lab(img: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float64)


def extract_subject(rel_path: str) -> dict[str, float] | None:
    loaded = v2x.load_roi(v2x.RAW_DIR.parent / rel_path)
    if loaded is None:
        return None
    rgb0, mask0 = loaded
    img = v2x.apply_preprocess(rgb0, PREPROC)  # same preprocessing as V2 view
    f: dict[str, float] = {}
    f.update(quality_features(img, mask0))
    f.update(mask_quality_features(mask0))
    f.update(spatial_color_features(img, mask0))
    return f


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FEATURES_DIR / "v3_quality_spatial_features.csv"
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    meta = meta[meta.anemia_label.notna()].reset_index(drop=True)
    rel_col = ROI_COL[ROI_KIND]
    rows, skipped = [], []
    for _, row in meta.iterrows():
        rel = row[rel_col]
        if not isinstance(rel, str) or rel == "":
            skipped.append(row["patient_id"])
            continue
        f = extract_subject(rel)
        if f is None:
            skipped.append(row["patient_id"])
            continue
        f.update({c: row[c] for c in META})
        f["roi_kind"], f["mask_variant"], f["preprocess"] = ROI_KIND, MASK_VARIANT, PREPROC
        rows.append(f)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"V3 features: {df.shape[0]} rows x {df.shape[1]} cols -> {out.name}")
    print("skipped (missing/unusable ROI):", skipped)


if __name__ == "__main__":
    main()
