# V3_FEATURE_DICTIONARY.md — The 45 new V3 features (quality + spatial)

Computed by `src/v3_extract_quality.py` for the locked V2 viewpoint
(**palpebral ROI · full mask · clahe23 preprocessing**), reusing the V2 loaders
(`load_roi`, `apply_preprocess`) so image semantics are identical to the V2 table
they join (`data/features/v2_features_palpebral__full__clahe23.csv`, 1 row per
subject). Group membership: G1 = image-quality (13), G2 = ROI-quality (8),
G3 = G1+G2, G4 = spatial (24), G5 = all 45.

Common properties of all 45 features:

- **Source image**: the clahe23-preprocessed palpebral ROI (same file/alpha-mask
  convention as V2; mask = `(alpha>0) & any(rgb>0)`).
- **Computed at inference**: yes — every feature uses only the input ROI PNG.
- **Preprocessing applied**: yes, clahe23 (identical to the model's input view).
- **Leakage risk**: none — no Hb, label, sex, age, or country enters any formula.
- **NaN policy**: none (sparse quadrants filled with the subject's own whole-mask
  statistic, itself inference-available).

## G1 — Image quality (13, prefix `q_`)

| Feature | Definition |
|---|---|
| `q_brightness_mean` | mean of Rec.601 luma `0.299R+0.587G+0.114B` over masked px |
| `q_brightness_std` | luma std over masked px |
| `q_contrast_rms` | RMS contrast = sqrt(mean((luma − mean)²)) |
| `q_brightness_p05` / `q_brightness_p95` | 5th / 95th luma percentile |
| `q_dynamic_range` | p95 − p05 (robust dynamic range) |
| `q_clipped_hi_frac` | fraction of masked px with R≥254 & G≥254 & B≥254 |
| `q_clipped_lo_frac` | fraction with R≤1 & G≤1 & B≤1 |
| `q_low_intensity_frac` | fraction with luma < 32 |
| `q_high_intensity_frac` | fraction with luma > 223 |
| `q_saturation_mean` / `q_saturation_std` | HSV-S mean / std over masked px (OpenCV 0–255 scale) |
| `q_gray_entropy_extra` | Shannon entropy of the 64-bin luma histogram (complementary scale to V2's 256-bin gray entropy) |

Note: V2 already contains `blur_lapvar`, `gray_mean`, `gray_entropy`,
`mask_area_frac`, `mask_aspect`; those stay in G0 and are NOT duplicated here.
(`q_brightness_mean` is numerically close to V2 `gray_mean` by design — it
documents that the block was verified, at negligible dimensionality cost.)

## G2 — ROI/mask quality (8, prefix `qm_`)

| Feature | Definition |
|---|---|
| `qm_bbox_w` / `qm_bbox_h` | mask bounding-box width / height in px |
| `qm_valid_pixels` | number of masked px |
| `qm_bbox_fill_ratio` | masked px / bbox area |
| `qm_extent` | same ratio as bbox_fill_ratio for this axis-aligned bbox (kept for dictionary completeness; one of the two is redundant by construction) |
| `qm_compactness` | 4π·area / perimeter², perimeter = 4-neighbour boundary pixel count (1.0 for a perfect circle; valid, deterministic, resolution-dependent) |
| `qm_occupancy_q25` / `qm_occupancy_q75` | 25th/75th pct of mask fraction across 8 horizontal bbox bands (occupancy profile of the crescent) |

## G4 — Spatial color (24, prefix `qs_`)

The mask bounding box is split at its midpoints into **2×2 quadrants**
(q1 top-left, q2 top-right, q3 bottom-left, q4 bottom-right); each quadrant is
intersected with the mask. Per quadrant (≥20 px required; otherwise the subject's
own whole-mask value is recorded — slanted crescent masks can leave a corner
nearly empty, e.g. 12 subjects have an almost-empty q1):

| Feature per quadrant q ∈ {1..4} | Definition |
|---|---|
| `qs_q{q}_rgb_mean` / `_rgb_std` / `_rgb_median` | mean / std / median over the quadrant's masked pixels of all three RGB channels pooled (single scalar per statistic) |
| `qs_q{q}_sat_mean` | mean HSV-S of quadrant pixels |
| `qs_q{q}_lab_a_mean` | mean Lab a* (OpenCV 0–255 scale, 128-centered) |
| `qs_q{q}_lab_b_mean` | mean Lab b* |

Left/right and top/bottom contrasts are intentionally omitted: with a single
eye image of varying orientation they are not anatomically anchored, and quadrant
means already span the axes (documented decision to avoid feature-count
inflation).

## Excluded by design

- Any Hb/label/sex/age/country-derived quantity (leakage guard).
- Neural embeddings, learned quality scores (project prohibits deep learning).
- Focus/blur maps beyond the existing `blur_lapvar` (redundant at this image scale).
