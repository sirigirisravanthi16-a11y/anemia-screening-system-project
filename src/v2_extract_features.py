"""Steps 4-6 — V2 expanded handcrafted feature extraction (optimized, resumable).

~330 classical features per (subject, ROI kind, mask variant, preprocessing variant).
Optimizations vs first draft: crop to mask bbox (+margin), per-subject caching of
RGB/HSV/Lab/gray/LBP/quantized images across mask variants and preprocessing
variants, and joblib-parallel combo tables.

Preprocessing variants: raw, clahe18, clahe23, wb (gray-world), illumnorm, denoise.
Mask variants: full, eroded, central (dilation excluded — background contamination
risk, documented in the report).
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import cv2
# cap OpenCV threads: joblib already parallelizes across combos; nested threading
# oversubscribes cores and stalls (observed during the V2 run)
cv2.setNumThreads(1)
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as sps
from skimage.feature import local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES_DIR, PROCESSED_DIR, RAW_DIR  # noqa: E402

ROI_COL = {"palpebral": "roi_path_palpebral", "forniceal": "roi_path_forniceal",
           "combined": "roi_path_combined"}
PERC = [1, 5, 10, 25, 50, 75, 90, 95, 99]
PNAMES = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]
META_COLS = ["patient_id", "country", "sex", "age", "hb_g_dl", "anemia_label",
             "roi_kind", "mask_variant", "preprocess"]
VARIANTS = ["raw", "clahe18", "clahe23", "wb", "illumnorm", "denoise"]
MASK_VARIANTS = ["full", "eroded", "central"]


def apply_preprocess(rgb: np.ndarray, variant: str) -> np.ndarray:
    if variant == "raw":
        return rgb
    if variant in ("clahe18", "clahe23"):
        clip = 1.8 if variant == "clahe18" else 2.3
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
    if variant == "wb":
        res = rgb.astype(np.float64)
        means = res.reshape(-1, 3).mean(0)
        res *= means.mean() / np.maximum(means, 1e-6)
        return np.clip(res, 0, 255).astype(np.uint8)
    if variant == "illumnorm":
        res = rgb.astype(np.float64)
        for c in range(3):
            ref = np.percentile(res[:, :, c].ravel(), 90)
            if ref > 1e-6:
                res[:, :, c] *= 200.0 / ref
        return np.clip(res, 0, 255).astype(np.uint8)
    if variant == "denoise":
        return cv2.bilateralFilter(rgb, d=7, sigmaColor=40, sigmaSpace=7)
    raise ValueError(variant)


def load_roi(path: Path):
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None:
        return None
    if data.ndim == 3 and data.shape[2] == 4:
        bgr, alpha = data[:, :, :3], data[:, :, 3]
    else:
        bgr, alpha = data, None
    if bgr.dtype != np.uint8:
        if bgr.dtype == np.uint16:
            bgr = (bgr.astype(np.float64) / 257.0).astype(np.uint8)
        else:
            bgr = cv2.normalize(bgr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if alpha is not None and alpha.dtype != np.uint8:
        alpha = cv2.normalize(alpha, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if alpha is None:
        alpha = np.full(bgr.shape[:2], 255, np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = (alpha > 0) & np.any(rgb > 0, axis=2)
    if mask.sum() < 500:
        return None
    return rgb, mask


def mask_variants(mask: np.ndarray) -> dict[str, np.ndarray]:
    m8 = (mask * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    eroded = cv2.erode(m8, k) > 0
    ys, xs = np.where(mask)
    cy, cx = ys.mean(), xs.mean()
    h, w = mask.shape
    yy, xx = np.ogrid[:h, :w]
    central = mask & (((yy - cy) ** 2 + (xx - cx) ** 2) <= (0.5 * max(
        ys.max() - ys.min(), xs.max() - xs.min())) ** 2)
    return {"full": mask,
            "eroded": eroded & mask if eroded.sum() >= 500 else mask,
            "central": central if central.sum() >= 500 else mask}


def channel_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    if x.size == 0:
        return {}
    q = np.percentile(x, PERC)
    mean, std = float(np.mean(x)), float(np.std(x))
    f = {f"{prefix}_mean": mean, f"{prefix}_std": std,
         f"{prefix}_median": float(np.median(x)),
         f"{prefix}_min": float(np.min(x)), f"{prefix}_max": float(np.max(x))}
    f.update({f"{prefix}_{n}": float(v) for n, v in zip(PNAMES, q)})
    f[f"{prefix}_iqr"] = float(q[5] - q[3])
    f[f"{prefix}_skew"] = float(sps.skew(x)) if std > 1e-9 else 0.0
    f[f"{prefix}_kurtosis"] = float(sps.kurtosis(x)) if std > 1e-9 else 0.0
    f[f"{prefix}_cv"] = float(std / mean) if abs(mean) > 1e-9 and std > 1e-9 else 0.0
    return f


def glcm_features(q: np.ndarray, mask: np.ndarray, prefix: str) -> dict[str, float]:
    ys, xs = np.where(mask)
    h, w = q.shape
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    agg: dict[str, list[float]] = {}
    i, j = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    diff = np.abs(i - j)
    for d in (1, 2, 3):
        for oy, ox in offsets:
            y2, x2 = ys + oy * d, xs + ox * d
            inb = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
            y2c, x2c = np.clip(y2, 0, h - 1), np.clip(x2, 0, w - 1)
            valid = inb & mask[y2c, x2c]
            if valid.sum() < 50:
                continue
            p1, p2 = q[ys[valid], xs[valid]], q[y2c[valid], x2c[valid]]
            # bincount is ~100x faster than np.add.at for this accumulation
            flat = (p1.astype(np.int64) << 5) | p2.astype(np.int64)
            glcm = np.bincount(flat, minlength=1024).reshape(32, 32).astype(np.float64)
            glcm += glcm.T
            glcm /= max(glcm.sum(), 1.0)
            corr = float(((i - i.mean()) * (j - j.mean()) * glcm).sum() /
                         (i.std() * j.std() + 1e-9))
            agg.setdefault("contrast", []).append(float((glcm * diff ** 2).sum()))
            agg.setdefault("dissimilarity", []).append(float((glcm * diff).sum()))
            agg.setdefault("homogeneity", []).append(float((glcm / (1 + diff)).sum()))
            agg.setdefault("energy", []).append(float(np.sqrt((glcm ** 2).sum())))
            agg.setdefault("correlation", []).append(corr)
    return {f"{prefix}_{k}_mean": float(np.mean(v)) for k, v in agg.items()}


def extract_cropped(img: np.ndarray, mask: np.ndarray,
                    lbp_hist: np.ndarray) -> dict[str, float]:
    """img/mask are bbox-cropped; lbp_hist computed once per subject/variant."""
    f: dict[str, float] = {}
    px = img[mask].astype(np.float64)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    f.update(channel_stats(r, "rgb_r")); f.update(channel_stats(g, "rgb_g"))
    f.update(channel_stats(b, "rgb_b"))
    s = r + g + b + 1e-6
    f.update(channel_stats(r / s, "nrgb_r"))
    f.update(channel_stats(g / s, "nrgb_g"))
    f.update(channel_stats(b / s, "nrgb_b"))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float64)
    hp = hsv[mask]
    f.update(channel_stats(hp[:, 0], "hsv_h"))
    f.update(channel_stats(hp[:, 1], "hsv_s"))
    f.update(channel_stats(hp[:, 2], "hsv_v"))
    ang = hp[:, 0] / 179.0 * 2 * np.pi
    f["hue_R"] = float(np.mean(np.cos(ang)))
    f["hue_phi"] = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
    f["hsv_high_hue_ratio"] = float(np.mean(hp[:, 0] > 170))

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float64)
    lp = lab[mask]
    f.update(channel_stats(lp[:, 0], "lab_l"))
    f.update(channel_stats(lp[:, 1], "lab_a"))
    f.update(channel_stats(lp[:, 2], "lab_b"))
    for name, arr in [("lab_L_minus_a", lp[:, 0] - lp[:, 1]),
                      ("lab_L_minus_b", lp[:, 0] - lp[:, 2]),
                      ("lab_a_minus_b", lp[:, 1] - lp[:, 2])]:
        f.update(channel_stats(arr, name))

    eps = 1e-6
    for name, arr in [("ratio_R_G", r / (g + eps)), ("ratio_R_B", r / (b + eps)),
                      ("ratio_G_B", g / (b + eps)), ("diff_R_G", r - g),
                      ("diff_R_B", r - b), ("diff_G_B", g - b)]:
        f[name] = float(np.mean(arr))

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gp = gray[mask]
    f["gray_mean"] = float(np.mean(gp))
    hist = np.histogram(gp, bins=256, range=(0, 256))[0].astype(np.float64)
    p = hist / max(hist.sum(), 1); p = p[p > 0]
    f["gray_entropy"] = float(-(p * np.log2(p)).sum())
    lap = cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F)
    f["blur_lapvar"] = float(lap[mask].var())

    ys, xs = np.where(mask)
    cy, cx = ys.mean(), xs.mean()
    dist = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2) + 1e-6
    med = np.median(dist)
    f["spatial_gray_center_minus_edge"] = float(np.mean(gp[dist < med]) - np.mean(gp[dist >= med]))
    f["spatial_sat_center_minus_edge"] = float(
        np.mean(hp[dist < med, 1]) - np.mean(hp[dist >= med, 1]))
    f["mask_area_frac"] = float(mask.mean())
    f["mask_aspect"] = float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))

    yb = np.array_split(np.arange(ys.min(), ys.max() + 1), 3)
    xb = np.array_split(np.arange(xs.min(), xs.max() + 1), 3)
    for iy, b0 in enumerate(yb):
        for ix, b1 in enumerate(xb):
            cell = np.zeros_like(mask)
            cell[b0[0]:b0[-1] + 1, b1[0]:b1[-1] + 1] = True
            cell &= mask
            n = int(cell.sum())
            f[f"grid3x3_gray_r{iy}c{ix}"] = float(np.mean(gray[cell])) if n > 20 else 0.0
            f[f"grid3x3_sat_r{iy}c{ix}"] = float(np.mean(hsv[:, :, 1][cell])) if n > 20 else 0.0

    lut = (np.arange(256) // 8).clip(0, 31).astype(np.uint8)
    q = cv2.LUT(gray.astype(np.uint8), lut)
    f.update(glcm_features(q, mask, "glcm_gray"))
    ql = cv2.LUT(lab[:, :, 0].astype(np.uint8), lut)
    f.update(glcm_features(ql, mask, "glcm_labL"))
    for i in range(10):
        f[f"lbp_u8r1_bin{i}"] = float(lbp_hist[i])
    return f


def lbp_hist_for(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Uniform LBP(8,1) 10-bin histogram over masked pixels (img already preprocessed)."""
    lbp = local_binary_pattern(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), P=8, R=1,
                               method="uniform").astype(np.float32)
    vals = lbp[mask]
    hist, _ = np.histogram(vals, bins=np.arange(0, 11), range=(0, 10))
    return hist.astype(np.float64) / max(hist.sum(), 1.0)


def build_combo(kind: str, mv: str, pv: str, meta: pd.DataFrame) -> str:
    out = FEATURES_DIR / f"v2_features_{kind}__{mv}__{pv}.csv"
    if out.exists():
        existing = pd.read_csv(out)
        if len(existing) >= 200:  # full table (palpebral 218 / others 212)
            return f"skip {out.name} ({len(existing)} rows)"
    rows = []
    for _, row in meta.iterrows():
        rel = row[ROI_COL[kind]]
        if not isinstance(rel, str) or rel == "":
            continue
        loaded = load_roi(RAW_DIR.parent / rel)
        if loaded is None:
            continue
        rgb0, mask0 = loaded
        mask = mask_variants(mask0)[mv]
        img = apply_preprocess(rgb0, pv)
        # crop to bbox once (margin 1 px for GLCM offsets)
        ys, xs = np.where(mask)
        y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, img.shape[0])
        x0, x1 = max(xs.min() - 1, 0), min(xs.max() + 2, img.shape[1])
        img_c, mask_c = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        hist = lbp_hist_for(img_c, mask_c)
        feats = extract_cropped(img_c, mask_c, hist)
        feats.update({"patient_id": row["patient_id"], "country": row["country"],
                      "sex": row["sex"], "age": row["age"], "hb_g_dl": row["hb_g_dl"],
                      "anemia_label": row["anemia_label"], "roi_kind": kind,
                      "mask_variant": mv, "preprocess": pv})
        rows.append(feats)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return f"{kind}__{mv}__{pv}: {df.shape[0]} rows x {df.shape[1] - len(META_COLS)} feats"


def main() -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(PROCESSED_DIR / "metadata.csv")
    combos = [(k, m, p) for k in ROI_COL for m in MASK_VARIANTS for p in VARIANTS]
    print(f"{len(combos)} feature tables", flush=True)
    results = Parallel(n_jobs=2, verbose=0)(
        delayed(build_combo)(k, m, p, meta) for k, m, p in combos)
    for r in results:
        print(r, flush=True)


if __name__ == "__main__":
    main()
