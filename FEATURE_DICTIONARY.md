# FEATURE_DICTIONARY.md

92 features per (ROI kind × preprocessing variant). Every feature is computed strictly
inside the dataset-provided manual ROI mask (alpha channel of the ROI PNG). No Hb-derived,
demographic, or label information is included. OpenCV Lab scale: L ∈ [0, 255], a/b ∈
[0, 255] centred at 128; OpenCV HSV: H ∈ [0, 179], S/V ∈ [0, 255].

## Per-channel statistic block (applied to 9 base channels)

For each base channel `C` below, the following statistics are computed over the masked
pixels: `mean, std, median, min, max, p10, p25, p75, p90` → feature names
`<prefix>_<stat>` (e.g. `rgb_r_mean`, `lab_b_p25`).

| Base channels | Prefix | Color space | Definition | Reason for inclusion |
|---|---|---|---|---|
| R, G, B | `rgb_r/rgb_g/rgb_b` | RGB (0–255) | raw channel intensities of conjunctival pixels | anemic conjunctiva is paler ⇒ lower red saturation/intensity pattern; the core published colour-feature signal |
| H, S, V | `hsv_h/hsv_s/hsv_v` | HSV | hue/saturation/brightness | saturation and value track pallor and vascularity; hue separates reddish vessel pixels |
| L, a, b | `lab_l/lab_a/lab_b` | CIE Lab (OpenCV) | perceptual lightness, green–red, blue–yellow | Lab a*/b* are the standard redness/yellowness axes used in pallor studies; L is perceptual brightness |

9 channels × 9 statistics = **81 features** (group: `rgb_*`, `hsv_*`, `lab_*`).

## Derived chromatic features (6)

| Feature | Definition | Reason |
|---|---|---|
| `ratio_R_over_G` | mean of R/(G+ε) per pixel | relative redness; pallor reduces R/G contrast |
| `ratio_R_over_B` | mean of R/(B+ε) | red vs blue balance of the mucosa |
| `ratio_G_over_B` | mean of G/(B+ε) | green–yellow balance, vessel coverage proxy |
| `diff_R_minus_G` | mean of R−G | alternative (additive) redness measure, robust to brightness shifts |
| `diff_R_minus_B` | mean of R−B | red–blue difference, cited in conjunctival pallor literature |
| `diff_G_minus_B` | mean of G−B | yellowish tint indicator |

## Derived HSV / Lab / gray / spatial features (5)

| Feature | Definition | Reason |
|---|---|---|
| `hsv_high_hue_ratio` | fraction of masked pixels with hue > 170 (near-red in OpenCV hue) | "High Hue Ratio" from the ESAM reference methodology — vascular redness proxy |
| `lab_ab_diff_mean` | mean of a* − b* | redness vs yellowness balance in a single perceptual number |
| `gray_brightness_mean` | mean grayscale intensity | overall pallor/brightness (ESAM "B") |
| `gray_entropy` | Shannon entropy of the 256-bin grayscale histogram | texture/busyness of the mucosa (ESAM "Ent") |
| `spatial_gray_center_minus_edge` | mean gray in the inner half of the mask (by radius) − outer half | simple shading/geometry normalisation check; documents whether central vs peripheral pallor differs |

## Preprocessing variants

- `raw`: features computed on the ROI PNG pixels as shipped.
- `clahe`: CLAHE (clipLimit 2.0, 8×8 tiles) applied to the L channel before feature
  computation — colour-constancy experiment, selected against `raw` by CV only.

## Excluded by design

- Any histogram-of-Hb, label-derived, sex/age/country feature (leakage guard).
- High-dimensional texture descriptors (LBP/Haralick banks): deliberately omitted to keep
  the feature count modest (92) relative to n=217; every group above has a documented reason.
