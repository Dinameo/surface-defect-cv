# Real Industrial Dataset Evaluation — KolektorSDD Benchmark & Illumination Stress Study

## 1. Executive Summary

This report documents the empirical Wave-2 evaluation of the `surface-defect-cv` classical surface-defect segmentation baseline (`src/surface_defect_cv/cli.py`) and modular 6-chapter image-processing ablation suite (`src/surface_defect_cv/ablation.py`) using the quantitative harness (`src/surface_defect_cv/eval.py`) on the normalized **Kolektor Surface-Defect Dataset (`KolektorSDD`)** industrial subset (`data/real_subset`).

Key empirical outcomes measured across **48 byte-unique physical electrical commutators** (`24 val` [`kos01`–`kos24`] + `24 test` [`kos25, kos27–kos33, kos35–kos50`], **48/48 unique SHA-256 digests** after excluding upstream ViCoS duplicates `kos26` and `kos34`):

1. **Coarse Speckled Texture Breaks Global and Fixed-Offset Thresholds:** Real KolektorSDD commutator surfaces exhibit strong thermoset/graphite composite speckle ($\sigma_{\text{global}} \approx 21$ gray levels, sparkling micro-grains reaching `255`) while defects occupy only `0.12%–0.80%` of image area. Consequently, global Otsu (`raw_otsu`, `hist_eq_otsu`) produces **`49.3%–50.6%` (`49.33%–50.62%`) False Positive Pixel Rate (FPR)** and **`100%` False Alarm Rate (FAR)**, and the uncalibrated fixed-offset `cli_baseline` (`offset = 5.0`, `min_area = 0`) triggers **`24.28%` (`val`) / `18.58%` (`test`) Good FPR** (`100%` FAR, Micro F1 `0.0201` / `0.0342`).
2. **Local MAD Z-Score Normalization Cuts False Positives by >20× Out-of-the-Box:** Switching from fixed additive offsets to local median + robust MAD Z-score (`baseline_flatfield_zscore` and `homomorphic_fft_zscore`) reduces Good FPR from `24.28%` down to **`0.80%–0.86%` (`val`)** and **`0.99%–1.11%` (`test`)**, lifting Micro F1 by **6×–9×** (`0.1645–0.1796` on `val`, `0.2093–0.2240` on `test`).
3. **`val`-Only Domain Calibration Achieves `0.00%` Hold-Out False Alarm Rate & `92.1%` Precision:** Using exclusively `val` (`kos01`–`kos24`) to observe that all commutator fractures have negative contrast ($\Delta I \in [-93.6, -38.5]$) and areas $\ge 790\text{ px}$, the frozen configuration `ksdd_val_calibrated` (`division_flatfield` + `gaussian(3)` + `zscore_local(polarity='dark', ksize=31, thresh=3.8)` + `ellipse(open=3, close=9, min_area=180)`) achieves:
   - **`val` (`kos01`–`kos24`):** Micro IoU **`0.3175`**, Micro Dice/F1 **`0.4820`**, Micro Precision **`92.29%`**, Macro Dice/F1 **`0.3549`**, Good FPR **`0.000036` (`0.0036%`)**, Good FAR **`8.33%` (`1/12`)**, Mean Latency **`190.08 ms`**.
   - **Locked Deduplicated `test` (`kos25, kos27–kos33, kos35–kos50`, zero retuning):** Micro IoU **`0.1585`**, Micro Dice/F1 **`0.2736`**, Micro Precision **`92.08%`**, Macro Dice/F1 **`0.2405`**, Good FPR **`0.000000` (`0.0000%`)**, Good FAR **`0.00%` (`0/12`)**, Mean Latency **`86.12 ms`**.
4. **High Photometric Resilience Under Spatial Shading & Glare, Bounded by High-Gamma Compression:** Under `linear_gradient`, `vignette_shadow`, and `specular_glare`, `ksdd_val_calibrated` keeps hold-out `test` FAR at **`0.00%–8.33%`** and Macro F1 within **`[-0.0116, +0.0322]`** of nominal `uniform`. Severe underexposure compression ($\gamma = 2.0$ in `low_high_gamma`) compresses dark-crack contrast against dark surface pores, lowering Recall while maintaining `0.00%` false alarms.

---

## 2. Dataset Specification & Anti-Leakage Protocol

### 2.1 Source, License & Split Hygiene
- **Dataset:** Kolektor Surface-Defect Dataset (`KolektorSDD`), ViCoS Lab, University of Ljubljana & Kolektor Group d.o.o. (Tabernik et al., *Journal of Intelligent Manufacturing*, 2019, DOI: `10.1007/s10845-019-01476-x`).
- **License:** `CC BY-NC-SA 4.0` (academic, non-commercial use; full attribution and SHA-256 archive checksum recorded in `data/real_subset/DATASET_LICENSE.md` and `data/real_subset/manifest.json`).
- **Group-Disjoint & Byte-Deduplicated Partitioning:** 48 distinct, byte-unique physical commutators (1 image per physical object, verified **48/48 unique SHA-256 digests** across both PNG files and decoded RGB pixels):
  - **`val` (`kos01`–`kos24`):** `12 defective` (`kos01`–`kos12`, `500 × 1248..1282` px, defect area `790–3,402` px, total `20,804` defect px) + `12 good` (`kos13`–`kos24`, `500 × 1247..1282` px).
  - **`test` (`kos25, kos27–kos33, kos35–kos50`):** `12 defective` (`kos25, kos27–kos33, kos35–kos36, kos49–kos50`, `500 × 1240..1274` px, defect area `2,070–5,017` px, total `45,229` defect px) + `12 good` (`kos37`–`kos48`, `500 × 1243..1275` px).
  - **Upstream Duplicate Remediation (`kos26`, `kos34` excluded):** Byte-level SHA-256 inspection of ViCoS's raw `KolektorSDD.zip` showed that `kos26/Part5.jpg` is a 100% byte-identical copy of `kos01/Part5.jpg` (`val` ↔ `test` leakage) and `kos34/Part0.jpg` is a 100% byte-identical copy of `kos27/Part0.jpg` (internal `test` duplicate). Both were removed from `test/defective` and replaced with unused independent commutators `kos49_Part2` (`5,017` defect px) and `kos50_Part4` (`4,853` defect px) without altering `val` or retuning any frozen parameters.

### 2.2 Empirical Image Properties Measured on `val`
- **Monochrome Industrial Sensor ($\Delta_{\text{chroma}} = 0$):** Across all `val` images, $\max_{x,y}(\max(|R - G|, |G - B|)) = 0$. Images are lossless 8-bit 3-channel PNGs converted from monochrome industrial camera captures ($R = G = B$). As predicted in the ablation protocol, chromatic saturation (`hsv_s`) is identically zero on monochrome acquisitions (`gray` and `hsv_v` are identical, while `lab_l` acts as a nonlinear CIE $L^*$ perceptual tone curve).
- **Surface Speckle vs. Defect Contrast:** Commutator surfaces exhibit coarse, high-variance composite grain (`val/good` sample 0: $\mu = 194.2, \sigma = 21.0$, range `[57, 255]`). All `12/12` `val/defective` fractures are **dark** relative to their local `25×25` ring neighborhood ($\Delta I_{\text{fg}-\text{bg}}$ ranging from **`-38.5`** on `kos12_Part5` to **`-93.6`** on `kos05_Part5`).

### 2.3 Parameter Freeze Gate (`val` $\to$ `test`)
1. `cli_baseline` (`src/surface_defect_cv/cli.py`: `segment_defects`) and all seven `PRESET_ABLATION_CONFIGS` (`src/surface_defect_cv/ablation.py`) were evaluated **unmodified** with their exact default parameters.
2. Using **only `val`**, a single domain-calibrated configuration (`ksdd_val_calibrated`) was selected to satisfy the protocol safety gate ($\text{FPR}_{\text{micro}} \le 0.005$, $\text{FAR}(\tau_{\text{px}}=0) \le 0.20$) while maximizing `val` Macro Dice/F1:
   - `color_channel="gray"`, `illumination="division_flatfield"` (`flatfield_sigma_ratio=8.0`), `denoise="gaussian"` (`denoise_ksize=3`), `segmentation="zscore_local"` (`polarity="dark"`, `zscore_ksize=31`, `zscore_thresh=3.8`, `zscore_min_std=5.0`), `morph_shape="ellipse"`, `open_ksize=3`, `close_ksize=9`, `min_area=180`.
3. All nine configurations and all stress-scenario parameters were **frozen** prior to executing the single hold-out run on `test`.

---

## 3. Nominal (`uniform`) Quantitative Results (`val` and Hold-Out `test`)

Timing (`Mean` and `P95` in `ms/image`) measures pure in-memory algorithmic segmentation (`time.perf_counter()`) after one untimed warm-up pass per scenario on `500 × ~1260` px images. False Alarm Rate (`FAR`) uses strict zero-tolerance threshold $\tau_{\text{px}} = 0$ (`FP > 0` pixels on a `good` image).

### Table 1 — `val` Split (`kos01`–`kos24`: 12 Defective, 12 Good) Under Nominal Lighting (`uniform`)

| Configuration | Micro IoU | Micro Dice/F1 | Micro Prec | Micro Rec | Macro IoU ± Std | Macro F1 ± Std | Macro Prec ± Std | Macro Rec ± Std | Good FPR (micro) | Good FPR (max) | Good FAR ($\tau=0$) | Mean (ms) | P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cli_baseline` | 0.0102 | 0.0201 | 0.0102 | 0.8727 | 0.0101 ± 0.0044 | 0.0201 ± 0.0087 | 0.0102 ± 0.0044 | 0.8918 ± 0.0595 | 0.242818 | 0.297271 | 1.0000 | 494.15 | 598.86 |
| `raw_otsu` | 0.0056 | 0.0112 | 0.0056 | 0.9996 | 0.0056 ± 0.0027 | 0.0112 ± 0.0054 | 0.0056 ± 0.0027 | 0.9993 ± 0.0024 | 0.494926 | 0.644592 | 1.0000 | 2.14 | 2.58 |
| `hist_eq_otsu` | 0.0056 | 0.0111 | 0.0056 | 0.9994 | 0.0056 ± 0.0027 | 0.0111 ± 0.0054 | 0.0056 ± 0.0027 | 0.9989 ± 0.0037 | 0.494671 | 0.503664 | 1.0000 | 3.53 | 4.35 |
| `clahe_adaptive_gaussian` | 0.0067 | 0.0133 | 0.0067 | 0.9750 | 0.0067 ± 0.0034 | 0.0134 ± 0.0066 | 0.0067 ± 0.0034 | 0.9788 ± 0.0233 | 0.391654 | 0.408087 | 1.0000 | 12.20 | 14.65 |
| `baseline_flatfield_zscore` | 0.0896 | 0.1645 | 0.0976 | 0.5220 | 0.0950 ± 0.0607 | 0.1681 ± 0.0992 | 0.1125 ± 0.0736 | 0.5110 ± 0.2496 | 0.008040 | 0.021804 | 1.0000 | 131.61 | 154.72 |
| `homomorphic_fft_zscore` | 0.0986 | 0.1796 | 0.1106 | 0.4772 | 0.1019 ± 0.0736 | 0.1771 ± 0.1177 | 0.1167 ± 0.0818 | 0.4530 ± 0.2476 | 0.008555 | 0.016736 | 1.0000 | 435.08 | 617.49 |
| `lab_bilateral_tophat` | 0.0072 | 0.0142 | 0.0072 | 0.9024 | 0.0072 ± 0.0034 | 0.0143 ± 0.0067 | 0.0072 ± 0.0034 | 0.9168 ± 0.0533 | 0.340569 | 0.377963 | 1.0000 | 48.11 | 57.45 |
| `canny_morphology` | 0.0014 | 0.0027 | 0.0014 | 0.2439 | 0.0014 ± 0.0007 | 0.0028 ± 0.0014 | 0.0014 ± 0.0007 | 0.2772 ± 0.1532 | 0.438148 | 0.530081 | 1.0000 | 16.08 | 20.62 |
| **`ksdd_val_calibrated`** | **0.3175** | **0.4820** | **0.9229** | 0.3261 | **0.2749 ± 0.2872** | **0.3549 ± 0.3425** | **0.5621 ± 0.4767** | 0.2821 ± 0.2962 | **0.000036** | **0.000434** | **0.0833** | 190.08 | 254.21 |

### Table 2 — Locked Hold-Out Deduplicated `test` Split (`kos25, kos27–kos33, kos35–kos50`: 12 Defective, 12 Good) Under Nominal Lighting (`uniform`)

| Configuration | Micro IoU | Micro Dice/F1 | Micro Prec | Micro Rec | Macro IoU ± Std | Macro F1 ± Std | Macro Prec ± Std | Macro Rec ± Std | Good FPR (micro) | Good FPR (max) | Good FAR ($\tau=0$) | Mean (ms) | P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cli_baseline` | 0.0174 | 0.0342 | 0.0176 | 0.6317 | 0.0177 ± 0.0043 | 0.0347 ± 0.0083 | 0.0179 ± 0.0044 | 0.6465 ± 0.1017 | 0.185819 | 0.243036 | 1.0000 | 336.91 | 362.94 |
| `raw_otsu` | 0.0139 | 0.0275 | 0.0139 | 0.9950 | 0.0140 ± 0.0036 | 0.0275 ± 0.0071 | 0.0140 ± 0.0036 | 0.9953 ± 0.0045 | 0.506153 | 0.601311 | 1.0000 | 1.99 | 2.37 |
| `hist_eq_otsu` | 0.0122 | 0.0241 | 0.0122 | 0.9979 | 0.0122 ± 0.0031 | 0.0241 ± 0.0062 | 0.0122 ± 0.0031 | 0.9980 ± 0.0018 | 0.493259 | 0.507663 | 1.0000 | 2.62 | 3.09 |
| `clahe_adaptive_gaussian` | 0.0130 | 0.0257 | 0.0131 | 0.8139 | 0.0131 ± 0.0031 | 0.0258 ± 0.0060 | 0.0131 ± 0.0031 | 0.8257 ± 0.0817 | 0.369873 | 0.394431 | 1.0000 | 9.29 | 11.03 |
| `baseline_flatfield_zscore` | 0.1261 | 0.2240 | 0.1821 | 0.2908 | 0.1290 ± 0.0825 | 0.2197 ± 0.1193 | 0.2003 ± 0.1170 | 0.3035 ± 0.1898 | 0.011058 | 0.030642 | 1.0000 | 90.59 | 97.22 |
| `homomorphic_fft_zscore` | 0.1169 | 0.2093 | 0.1658 | 0.2840 | 0.1249 ± 0.0957 | 0.2108 ± 0.1325 | 0.1799 ± 0.1236 | 0.2984 ± 0.1770 | 0.009930 | 0.021587 | 1.0000 | 274.85 | 330.66 |
| `lab_bilateral_tophat` | 0.0124 | 0.0245 | 0.0125 | 0.6552 | 0.0125 ± 0.0028 | 0.0247 ± 0.0054 | 0.0126 ± 0.0028 | 0.6740 ± 0.1171 | 0.299879 | 0.345028 | 1.0000 | 28.33 | 30.26 |
| `canny_morphology` | 0.0041 | 0.0081 | 0.0041 | 0.2590 | 0.0047 ± 0.0050 | 0.0094 ± 0.0097 | 0.0048 ± 0.0050 | 0.2482 ± 0.1359 | 0.392511 | 0.661286 | 1.0000 | 11.94 | 14.73 |
| **`ksdd_val_calibrated`** | **0.1585** | **0.2736** | **0.9208** | 0.1607 | **0.1637 ± 0.1898** | **0.2405 ± 0.2524** | **0.6289 ± 0.4528** | 0.1690 ± 0.1946 | **0.000000** | **0.000000** | **0.0000** | 86.12 | 90.12 |

> **Latency note on `cli_baseline` vs. `baseline_flatfield_zscore`:** `cli_baseline` calls `cv2.GaussianBlur(uint8_gray, ...)` with $\sigma = 500/8 = 62.5$, whereas `ablation.py` casts to `float32` before `GaussianBlur` (`131.6 ms` / `90.6 ms`), which takes a faster AVX float convolution path in OpenCV on Windows x64 than `uint8` large-sigma Gaussian filtering (`494.2 ms` / `336.9 ms`). Meanwhile, `homomorphic_fft_zscore` incurs `274.9–435.1 ms` due to `BORDER_REFLECT_101` padding (`~1000 × 2520` px) + 2D `rfft2`/`irfft2`.

---

## 4. Illumination Stress Robustness Study (`val` and `test`)

### 4.1 Exact Deterministic Stress Transform Parameters
All five protocol scenarios in `surface_defect_cv.eval.PROTOCOL_ILLUMINATION_SCENARIOS` preserve image geometry `(H, W)` and ground-truth masks identically:
1. **`uniform`:** Nominal baseline ($\alpha = 1.0, \beta = 0.0$).
2. **`linear_gradient` (`gradient`):** Multiplicative directional shading ramp $L_g(x, y) = 1 + g \cdot \text{ramp}_\theta(x, y)$ with $g = 0.45$ (`0.55×` to `1.45×`, `2.64:1` ratio) and $\theta = 30^\circ$.
3. **`vignette_shadow`:** Radial lens falloff $L_v(r) = \max(1 - 0.40 r^2, 0.25)$ multiplied by a localized soft cast shadow $L_s(x, y)$ of depth $d_s = 0.45$ centered at $(0.35W, 0.40H)$ with penumbra $\sigma_s = 0.15\min(H, W)$.
4. **`low_high_gamma`:** Symmetric bidirectional exposure distortion evaluating every sample at **both** $\gamma_{\text{low}} = 0.50$ (overexposure / dark-noise stretch) and $\gamma_{\text{high}} = 2.00$ (underexposure / shadow compression), i.e., `gamma_pair = [0.5, 2.0]` (`24 defective + 24 good = 48` image evaluations per split).
5. **`specular_glare` (`glare`):** Additive achromatic elliptical Gaussian hotspot $A_g = 180.0$ centered at $(0.55W, 0.45H)$ with $\sigma_{gx} = 0.06\min(H, W)$, $\sigma_{gy} = 0.035\min(H, W)$, rotated by $\phi = 25^\circ$ and clipped at `255`.

### Table 3 — `val` Illumination Stress Retention (`Macro F1 (ΔF1 vs. uniform) / FAR`)

| Configuration | `uniform` mF1 / FAR | `linear_gradient` mF1 ($\Delta$F1) / FAR | `vignette_shadow` mF1 ($\Delta$F1) / FAR | `low_high_gamma` mF1 ($\Delta$F1) / FAR | `specular_glare` mF1 ($\Delta$F1) / FAR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cli_baseline` | 0.0201 / 1.00 | 0.0209 (+0.0008) / 1.00 | 0.0202 (+0.0001) / 1.00 | 0.0292 (+0.0091) / 1.00 | 0.0194 (-0.0007) / 1.00 |
| `raw_otsu` | 0.0112 / 1.00 | 0.0104 (-0.0008) / 1.00 | 0.0114 (+0.0002) / 1.00 | 0.0112 (+0.0000) / 1.00 | 0.0103 (-0.0009) / 1.00 |
| `hist_eq_otsu` | 0.0111 / 1.00 | 0.0105 (-0.0005) / 1.00 | 0.0109 (-0.0002) / 1.00 | 0.0111 (+0.0000) / 1.00 | 0.0104 (-0.0007) / 1.00 |
| `clahe_adaptive_gaussian` | 0.0134 / 1.00 | 0.0140 (+0.0006) / 1.00 | 0.0144 (+0.0010) / 1.00 | 0.0147 (+0.0013) / 1.00 | 0.0130 (-0.0004) / 1.00 |
| `baseline_flatfield_zscore` | 0.1681 / 1.00 | 0.1775 (+0.0094) / 1.00 | 0.1659 (-0.0022) / 1.00 | 0.1732 (+0.0051) / 1.00 | 0.1641 (-0.0040) / 1.00 |
| `homomorphic_fft_zscore` | 0.1771 / 1.00 | 0.1732 (-0.0039) / 1.00 | 0.1735 (-0.0036) / 1.00 | 0.1383 (-0.0388) / 1.00 | 0.1539 (-0.0233) / 1.00 |
| `lab_bilateral_tophat` | 0.0143 / 1.00 | 0.0152 (+0.0009) / 1.00 | 0.0155 (+0.0012) / 1.00 | 0.0165 (+0.0023) / 1.00 | 0.0138 (-0.0005) / 1.00 |
| `canny_morphology` | 0.0028 / 1.00 | 0.0030 (+0.0003) / 1.00 | 0.0037 (+0.0009) / 1.00 | 0.0046 (+0.0018) / 1.00 | 0.0027 (-0.0000) / 1.00 |
| **`ksdd_val_calibrated`** | **0.3549 / 0.08** | **0.3865 (+0.0316) / 0.08** | **0.3584 (+0.0035) / 0.08** | **0.2454 (-0.1095) / 0.04** | **0.3186 (-0.0363) / 0.08** |

### Table 4 — Hold-Out `test` Illumination Stress Retention (`Macro F1 (ΔF1 vs. uniform) / FAR`) & Micro Good FPR

| Configuration | `uniform` mF1 / FAR (`FPR`) | `linear_gradient` mF1 ($\Delta$F1) / FAR (`FPR`) | `vignette_shadow` mF1 ($\Delta$F1) / FAR (`FPR`) | `low_high_gamma` mF1 ($\Delta$F1) / FAR (`FPR`) | `specular_glare` mF1 ($\Delta$F1) / FAR (`FPR`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cli_baseline` | 0.0347 / 1.00 (`0.185819`) | 0.0360 (+0.0013) / 1.00 (`0.177631`) | 0.0348 (+0.0000) / 1.00 (`0.184608`) | 0.0470 (+0.0123) / 1.00 (`0.195252`) | 0.0341 (-0.0006) / 1.00 (`0.184446`) |
| `raw_otsu` | 0.0275 / 1.00 (`0.506153`) | 0.0205 (-0.0070) / 1.00 (`0.498368`) | 0.0239 (-0.0036) / 1.00 (`0.470765`) | 0.0271 (-0.0005) / 1.00 (`0.516408`) | 0.0252 (-0.0024) / 1.00 (`0.532080`) |
| `hist_eq_otsu` | 0.0241 / 1.00 (`0.493259`) | 0.0209 (-0.0032) / 1.00 (`0.501762`) | 0.0228 (-0.0013) / 1.00 (`0.492209`) | 0.0243 (+0.0002) / 1.00 (`0.489706`) | 0.0227 (-0.0014) / 1.00 (`0.495901`) |
| `clahe_adaptive_gaussian` | 0.0258 / 1.00 (`0.369873`) | 0.0274 (+0.0016) / 1.00 (`0.349836`) | 0.0272 (+0.0014) / 1.00 (`0.337810`) | 0.0276 (+0.0018) / 1.00 (`0.333181`) | 0.0254 (-0.0004) / 1.00 (`0.367477`) |
| `baseline_flatfield_zscore` | 0.2197 / 1.00 (`0.011058`) | 0.2139 (-0.0059) / 1.00 (`0.014916`) | 0.2172 (-0.0026) / 1.00 (`0.011204`) | 0.1934 (-0.0263) / 0.96 (`0.006955`) | 0.2090 (-0.0108) / 1.00 (`0.010851`) |
| `homomorphic_fft_zscore` | 0.2108 / 1.00 (`0.009930`) | 0.2106 (-0.0002) / 1.00 (`0.011509`) | 0.2128 (+0.0020) / 1.00 (`0.010039`) | 0.1667 (-0.0441) / 1.00 (`0.009437`) | 0.2057 (-0.0051) / 1.00 (`0.010804`) |
| `lab_bilateral_tophat` | 0.0247 / 1.00 (`0.299879`) | 0.0268 (+0.0021) / 1.00 (`0.279631`) | 0.0267 (+0.0020) / 1.00 (`0.262959`) | 0.0283 (+0.0037) / 1.00 (`0.273500`) | 0.0241 (-0.0006) / 1.00 (`0.297268`) |
| `canny_morphology` | 0.0094 / 1.00 (`0.392511`) | 0.0086 (-0.0007) / 1.00 (`0.354410`) | 0.0138 (+0.0045) / 1.00 (`0.354868`) | 0.0184 (+0.0090) / 1.00 (`0.316262`) | 0.0093 (-0.0001) / 1.00 (`0.390155`) |
| **`ksdd_val_calibrated`** | **0.2405 / 0.00 (`0.000000`)** | **0.2728 (+0.0322) / 0.08 (`0.000064`)** | **0.2396 (-0.0009) / 0.00 (`0.000000`)** | **0.1544 (-0.0861) / 0.00 (`0.000000`)** | **0.2290 (-0.0116) / 0.00 (`0.000000`)** |

### Table 5 — Disaggregated `low_high_gamma` Analysis ($\gamma = 0.50$ Overexposure vs. $\gamma = 2.00$ Underexposure)

Disaggregating the symmetric `gamma_pair = [0.5, 2.0]` records in `eval_per_image.csv` reveals opposite physical regimes on KolektorSDD's bright background ($\mu \approx 190$):

| Split | Configuration | $\gamma=0.50$ Micro F1 | $\gamma=0.50$ Macro F1 | $\gamma=0.50$ Good FPR | $\gamma=0.50$ FAR | $\gamma=2.00$ Micro F1 | $\gamma=2.00$ Macro F1 | $\gamma=2.00$ Good FPR | $\gamma=2.00$ FAR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `val` | `cli_baseline` | 0.0443 | 0.0447 | 0.094802 | 1.0000 | 0.0136 | 0.0136 | 0.380262 | 1.0000 |
| `val` | `baseline_flatfield_zscore` | 0.2472 | 0.2287 | 0.006076 | 1.0000 | 0.1276 | 0.1178 | 0.008275 | 1.0000 |
| `val` | `homomorphic_fft_zscore` | 0.1915 | 0.1843 | 0.009214 | 1.0000 | 0.0968 | 0.0924 | 0.009380 | 1.0000 |
| `val` | **`ksdd_val_calibrated`** | **0.4759** | **0.3302** | **0.000025** | **0.0833** | **0.2102** | **0.1607** | **0.000000** | **0.0000** |
| `test` | `cli_baseline` | 0.0657 | 0.0688 | 0.052127 | 1.0000 | 0.0252 | 0.0252 | 0.338377 | 1.0000 |
| `test` | `baseline_flatfield_zscore` | 0.2897 | 0.2791 | 0.002372 | 0.9167 | 0.1104 | 0.1077 | 0.011538 | 1.0000 |
| `test` | `homomorphic_fft_zscore` | 0.2462 | 0.2491 | 0.006246 | 1.0000 | 0.0879 | 0.0844 | 0.012628 | 1.0000 |
| `test` | **`ksdd_val_calibrated`** | **0.2738** | **0.2429** | **0.000000** | **0.0000** | **0.0701** | **0.0659** | **0.000000** | **0.0000** |

---

## 5. Chapter-by-Chapter Analysis, Failure Modes & Classical Limitations

### 5.1 Verification of Protocol Hypotheses (`H1`–`H4`) on Real Data
- **H1 Confirmed (Failure of Global Thresholding — Chapters 1 & 6):** Because KolektorSDD defects cover only `0.12%–0.80%` of pixels on a high-variance speckled background, the gray-level histogram is unimodal with heavy tails. Global Otsu (`raw_otsu`) and global histogram equalization (`hist_eq_otsu`) bisect the background texture distribution, flagging ~`50%` of every `good` commutator as defective (`FAR = 100%`).
- **H2 Confirmed with Nuance (Fixed Additive Offset vs. Local MAD Z-Score — Chapters 5 & 6):**
  - On bright commutator surfaces ($I_{\text{bg}} \approx 190$), the derivative of the power-law curve $\frac{d}{dI}(255(I/255)^\gamma) = \gamma (I/255)^{\gamma-1}$ is **smaller** at $\gamma = 0.50$ ($\approx 0.58$, compressing high-intensity bright-grain fluctuations below `cli_baseline`'s fixed `offset = 5.0` while stretching dark cracks at $I \approx 110$, reducing `cli_baseline` FPR to `5.2%–9.5%`) and **larger** at $\gamma = 2.00$ ($\approx 1.49$ at $I=190$, amplifying high-intensity background grain fluctuations and driving `cli_baseline` Good FPR up to `33.8%–38.0%`, while squashing dark cracks near $I \approx 100$).
  - By normalizing residuals against `mad_std = 1.4826 * median(|I - median_31(I)|)`, `zscore_local` automatically adapts to background grain amplitude across `uniform`, `linear_gradient`, and `vignette_shadow`.
  - Crucially, comparing `baseline_flatfield_zscore` (`polarity='both'`, `zscore_thresh=3.2`, `min_area=16`, `test FAR = 100%`) against `ksdd_val_calibrated` (`polarity='dark'`, `zscore_thresh=3.8`, `close_ksize=9`, `min_area=180`, `test FAR = 0.00%`) demonstrates two decisive factors on KolektorSDD:
    1. Rejecting bright specular composite flecks via `polarity="dark"` eliminates nearly half of false-positive grain clusters.
    2. Scaling morphological closing (`close_ksize = 9`) and connected-component area filtering (`min_area = 180`) to match high-resolution `500 × 1260` px imagery bridges fractured crack segments while suppressing isolated graphite pores (`< 180 px`).
- **H3 Confirmed (Spatial Flat-Field vs. Frequency-Domain Homomorphic FFT — Chapters 1 & 3):** Out-of-the-box on `val`, `homomorphic_fft_zscore` slightly edges `baseline_flatfield_zscore` (`Micro F1 0.1796` vs. `0.1645`), whereas on deduplicated `test`, `baseline_flatfield_zscore` leads slightly (`0.2240` vs. `0.2093`), at a **~3.0×–3.3× lower latency cost** (`90.6–131.6 ms` vs. `274.9–435.1 ms`).
- **H4 Confirmed (Specular Glare Saturation Limit):** Under `specular_glare`, any crack pixels falling inside the saturated `I' = 255` core lose all reflectance contrast (irrecoverable FN in `kos05_Part5` / `kos29_Part0` glare overlap), resulting in a modest Macro F1 drop (`-0.0363` on `val`, `-0.0116` on `test` for `ksdd_val_calibrated`) while maintaining `0.00%` `test` FAR because `zscore_thresh = 3.8` + `min_area = 180` rejects thin dark-ring halo fragments around the hotspot.

### 5.2 Real Failure Modes & Intrinsic Classical CV Limits on KolektorSDD
Inspecting per-image results (`eval_per_image.csv` and `contact_sheet.png`) highlights a sharp bimodal split across defective commutators under `ksdd_val_calibrated`:
- **High-Contrast / Cohesive Fractures Localize Cleanly with >92% Precision:**
  - `val`: `kos05_Part5` (`IoU = 0.7864, F1 = 0.8804, Prec = 93.88%`), `kos10_Part3` (`IoU = 0.7012, F1 = 0.8244, Prec = 97.90%`), `kos11_Part4` (`IoU = 0.5871, F1 = 0.7398, Prec = 100.0%`), `kos09_Part6` (`F1 = 0.6314, Prec = 99.87%`).
  - `test`: `kos29_Part0` (`IoU = 0.5992, F1 = 0.7494, Prec = 99.93%`), `kos25_Part4` (`IoU = 0.3935, F1 = 0.5648, Prec = 85.12%`), `kos30_Part0` (`IoU = 0.3668, F1 = 0.5368, Prec = 99.84%`), `kos33_Part6` (`F1 = 0.4148, Prec = 69.81%`).
- **Shallow / Hairline Fractures Fragment Into Sub-Threshold Speckles (False Negatives):**
  - On `val` (`kos04_Part3`, `kos06_Part7`, `kos08_Part2`, `kos12_Part5`) and `test` (`kos28_Part3`, `kos31_Part1`, `kos32_Part2`, `kos50_Part4`), defects are either narrow hairline cracks (`2–4 px` wide) whose core gray level (`128–142`) overlaps natural dark graphite pores in the composite surface, or broad shallow surface abrasions partially absorbed by local `zscore_ksize = 31` median estimation.
  - Lowering `zscore_thresh` to `3.2` and `min_area` to `16` (`baseline_flatfield_zscore` / `homomorphic_fft_zscore`) recovers partial detections on those samples (`test` Micro Recall rises from `16.07%` to `29.08%`), **but immediately admits `2,125–19,044` false-positive grain pixels on `baseline_flatfield_zscore` and `2,791–13,762` false-positive grain pixels on `homomorphic_fft_zscore` across `test/good` commutators (`FAR = 100%`)**.
  - Furthermore, human ground-truth annotations in KolektorSDD (`PartX_label.bmp`) intentionally paint a dilated ribbon (`~12–25 px` wide) around thin fractures, capping pixel-wise Recall and IoU for tight intensity-core segmentations even when the crack centerline is accurately hit (e.g., `kos27_Part0`: `Prec = 100.0%, Rec = 14.95%`; `kos35_Part5`: `Prec = 100.0%, Rec = 10.29%`; `kos49_Part2`: `Prec = 100.0%, Rec = 3.79%`).

---

## 6. Visual Verification Gallery

Error overlays encode pixel outcomes as **Green = True Positive (TP)**, **Red = False Positive (FP)**, and **Yellow = False Negative (FN)**. Real-image sheets crop a `500 × 320` horizontal band around the defect (or center for `good`) while reporting full-resolution `(H, W)` metrics.

### 6.1 Real Industrial Verification: Deduplicated Hold-Out `test` (`KolektorSDD`)
![KolektorSDD Deduplicated Hold-Out Test Contact Sheet](assets/ksdd_test_contact_sheet.png)

### 6.2 Real Industrial Verification: Validation `val` (`KolektorSDD`)
![KolektorSDD Validation Contact Sheet](assets/ksdd_val_contact_sheet.png)

### 6.3 Real Industrial Verification: Controlled Illumination Stress (`kos29_Part0`, `KolektorSDD`)
![KolektorSDD Illumination Stress Comparison](assets/ksdd_illumination_stress_comparison.png)

### 6.4 Controlled Synthetic Sanity Check (9 Simulated Patterns — Non-Industrial)
> *Note: The 9 procedural `240 × 180` patterns below are synthetic sanity checks generated by `scripts/generate_verification_assets.py`, not real industrial camera captures.*

![Synthetic 9-Case Verification Contact Sheet](assets/synthetic_9cases_contact_sheet.png)

---

## 7. Reproducibility & Generated Artifacts

### 7.1 CLI Reproduction Commands
```powershell
# Reproduce all 9 frozen configurations (cli_baseline + 7 PRESET_ABLATION_CONFIGS + ksdd_val_calibrated)
# across the 5 protocol illumination scenarios on val and locked deduplicated hold-out test:
python -m surface_defect_cv.eval --manifest data/real_subset/manifest.json --split val --mask-mode strict --include-ablation --include-ksdd-calibrated --protocol-illuminations --max-contact-rows 36 --output-dir data/real_subset/eval_outputs/val
python -m surface_defect_cv.eval --manifest data/real_subset/manifest.json --split test --mask-mode strict --include-ablation --include-ksdd-calibrated --protocol-illuminations --max-contact-rows 36 --output-dir data/real_subset/eval_outputs/test

# Regenerate the 4 visual verification PNGs in docs/assets/:
python scripts/generate_verification_assets.py
```

### 7.2 Tracked Subset & Local Output Locations
- **Bundled Dataset Subset (Git-tracked under `CC BY-NC-SA 4.0`):** `data/real_subset/` (48 lossless PNG images, 24 strict `{0, 255}` binary masks, `manifest.json`, and `DATASET_LICENSE.md`).
- **Gitignored Artifacts (`.gitignore`):** `data/raw/` (`KolektorSDD.zip`) and generated `data/real_subset/eval_outputs/{val,test}/` (`eval_summary.json`, `eval_per_image.csv`, `eval_report.md`, `contact_sheet.png`).
