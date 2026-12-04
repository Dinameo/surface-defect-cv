# surface-defect-cv

**surface-defect-cv** is a midterm course project focused on classical computer vision for surface-defect detection and localization under changing illumination. The repository pairs a single-image illumination-normalization CLI (`surface_defect_cv.cli`) with a modular 6-chapter classical image-processing ablation suite (`surface_defect_cv.ablation`), a quantitative evaluation harness (`surface_defect_cv.eval`), and a bundled, byte-deduplicated 48-commutator real industrial subset (`data/real_subset/`) from **KolektorSDD**. Backward-compatible `dinameo` module and CLI shims are also retained. It does not train AI/ML models or assume a particular product class.

## Method

1. **Single-Image Baseline (`surface_defect_cv.cli`):** Reads one color image, converts it to grayscale, estimates broad illumination with a Gaussian-smoothed background, and divides the image by that background (`division_flatfield`). It then applies Gaussian adaptive thresholding (`dark` or `bright`) followed by elliptical morphological opening and closing.
2. **Modular 6-Chapter Ablation (`surface_defect_cv.ablation`):** Exposes five independently configurable classical stages (`color_channel`, `illumination`, `denoise`, `segmentation`, `morphology` + connected-component `min_area` filtering) spanning grayscale/HSV/CIELAB channels, flat-field division, CLAHE, morphological top-hat/black-hat, homomorphic FFT filtering, Gaussian/median/bilateral denoising, Otsu/adaptive/MAD-Z-score/Canny segmentation, and seven `PRESET_ABLATION_CONFIGS`.
3. **Quantitative & Stress Evaluation (`surface_defect_cv.eval`):** Evaluates pipelines on `defective` (Micro/Macro Pixel IoU, Dice/F1, Precision, Recall) and `good` (Micro/Max FPR, zero-tolerance False Alarm Rate) splits alongside per-image latency (`mean`/`p95` ms) under nominal (`uniform`) and deterministic lighting stress (`linear_gradient`, `vignette_shadow`, `low_high_gamma`, `specular_glare`).

## Installation & How to Obtain/Run

### 1. Clone & Install

The normalized 48-item real industrial subset (`data/real_subset/`, 15.34 MiB total across 74 files) is bundled directly in this repository under `CC BY-NC-SA 4.0`, so evaluation runs out of the box after cloning:

```bash
git clone https://github.com/Dinameo/surface-defect-cv.git
cd surface-defect-cv
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -e .
```

*(Optional — Full Upstream Archive)*: If you wish to inspect all 399 raw captures or verify the upstream archive checksum (`SHA-256: 65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc`, `101,831,129` bytes), download `KolektorSDD.zip` from [ViCoS KolektorSDD](https://www.vicos.si/resources/kolektorsdd/) (`https://go.vicos.si/kolektorsdd`) into `data/raw/` (excluded from Git via `.gitignore`).

### 2. Single-Image CLI Usage

```text
surface-defect-cv path/to/product.png --output-dir outputs
# or: python -m surface_defect_cv.cli path/to/product.png --output-dir outputs
# (backward-compatible alias `dinameo` / `python -m dinameo.cli` is also available)
```

The CLI accepts PNG, JPEG, and other formats supported by OpenCV. Useful options are:

```text
surface-defect-cv product.png --polarity bright --block-size 41 --offset 4 --kernel-size 5
```

- `--polarity`: `dark` (default) or `bright` local deviations.
- `--block-size`: odd adaptive-threshold neighborhood, at least 3 and no larger than the image's shorter side (default 31).
- `--offset`: finite local-threshold offset (default 5).
- `--kernel-size`: positive odd morphology kernel size no larger than the image's shorter side (default 3).
- `--output-dir`: output directory (default `outputs`).

For an input named `product.png`, the command writes `product_mask.png`, a single-channel binary mask with values 0 and 255, and `product_overlay.png`, the original color image with selected pixels highlighted in green. Both files are staged before publication. Existing outputs are not replaced: each staged file is published with a no-replace hard link. The pair is not published atomically, and a failed second link or process termination between links can leave one output behind. The source image is never used as an output path.

### 3. Reproducing Quantitative Benchmark, Visual Assets & Unit Tests

```bash
# Run quantitative evaluation + 5-scenario illumination stress on val and deduplicated hold-out test
python -m surface_defect_cv.eval --manifest data/real_subset/manifest.json --split val --mask-mode strict --include-ablation --include-ksdd-calibrated --protocol-illuminations --max-contact-rows 36 --output-dir data/real_subset/eval_outputs/val
python -m surface_defect_cv.eval --manifest data/real_subset/manifest.json --split test --mask-mode strict --include-ablation --include-ksdd-calibrated --protocol-illuminations --max-contact-rows 36 --output-dir data/real_subset/eval_outputs/test

# Regenerate all 4 verification PNGs under docs/assets/
python scripts/generate_verification_assets.py

# Run the complete unit and integration test suite
python -m pytest -v
```

## Empirical Benchmark Summary (`KolektorSDD` 48-Item Byte-Unique Subset)

Evaluated across **48 byte-unique physical electrical commutators** (`24 val` [`kos01`–`kos24`] + `24 test` [`kos25, kos27–kos33, kos35–kos50`], **48/48 unique SHA-256 checksums** after removing upstream ViCoS byte-identical duplicates `kos26` [`=== kos01`] and `kos34` [`=== kos27`], replaced by `kos49_Part2` and `kos50_Part4`). All parameters were frozen strictly on `val` prior to the locked `test` evaluation:

### Nominal Acquisition (`uniform`) Results on `val` and Hold-Out `test`

| Configuration | `val` Micro IoU | `val` Micro F1 | `val` Macro F1 | `val` Good FPR / FAR | `test` Micro IoU | `test` Micro F1 | `test` Macro F1 | `test` Good FPR / FAR | `test` Mean (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cli_baseline` | 0.0102 | 0.0201 | 0.0201 | 0.242818 / 1.00 | 0.0174 | 0.0342 | 0.0347 | 0.185819 / 1.00 | 336.91 |
| `raw_otsu` | 0.0056 | 0.0112 | 0.0112 | 0.494926 / 1.00 | 0.0139 | 0.0275 | 0.0275 | 0.506153 / 1.00 | 1.99 |
| `hist_eq_otsu` | 0.0056 | 0.0111 | 0.0111 | 0.494671 / 1.00 | 0.0122 | 0.0241 | 0.0241 | 0.493259 / 1.00 | 2.62 |
| `clahe_adaptive_gaussian` | 0.0067 | 0.0133 | 0.0134 | 0.391654 / 1.00 | 0.0130 | 0.0257 | 0.0258 | 0.369873 / 1.00 | 9.29 |
| `baseline_flatfield_zscore` | 0.0896 | 0.1645 | 0.1681 | 0.008040 / 1.00 | 0.1261 | 0.2240 | 0.2197 | 0.011058 / 1.00 | 90.59 |
| `homomorphic_fft_zscore` | 0.0986 | 0.1796 | 0.1771 | 0.008555 / 1.00 | 0.1169 | 0.2093 | 0.2108 | 0.009930 / 1.00 | 274.85 |
| `lab_bilateral_tophat` | 0.0072 | 0.0142 | 0.0143 | 0.340569 / 1.00 | 0.0124 | 0.0245 | 0.0247 | 0.299879 / 1.00 | 28.33 |
| `canny_morphology` | 0.0014 | 0.0027 | 0.0028 | 0.438148 / 1.00 | 0.0041 | 0.0081 | 0.0094 | 0.392511 / 1.00 | 11.94 |
| **`ksdd_val_calibrated`** | **0.3175** | **0.4820** | **0.3549** | **0.000036 / 0.08** | **0.1585** | **0.2736** | **0.2405** | **0.000000 / 0.00** | **86.12** |

### Key Takeaways & Stress Retention (`ksdd_val_calibrated`)

- **Out-of-the-Box Local MAD Z-Score Cuts Speckle False Positives by >20×:** On noisy graphite commutator surfaces, `raw_otsu` / `hist_eq_otsu` produce `49.3%–50.6%` Good FPR (`100%` FAR), whereas `baseline_flatfield_zscore` and `homomorphic_fft_zscore` drop Good FPR to `0.80%–1.11%`.
- **Frozen `val`-Only Calibration Achieves `92.08%` Precision & `0.00%` Hold-Out FAR:** Across `test`, `ksdd_val_calibrated` keeps zero false alarms (`0/12` `good` images) under `uniform` (`Macro F1 = 0.2405`), `vignette_shadow` (`0.2396`), `low_high_gamma` (`0.1544`), and `specular_glare` (`0.2290`), with `8.33%` FAR (`0.000064` FPR) and `Macro F1 = 0.2728` under `linear_gradient`.
- See [docs/real_dataset_evaluation.md](docs/real_dataset_evaluation.md) for all 5 protocol illumination tables (`uniform`, `linear_gradient`, `vignette_shadow`, `low_high_gamma`, `specular_glare`), disaggregated $\gamma=0.50$ vs. $\gamma=2.00$ metrics, and per-image failure analysis.

## Visual Verification

All error overlays below use **Green = True Positive (TP)**, **Red = False Positive (FP)**, and **Yellow = False Negative (FN)**. Real `KolektorSDD` captures are `500 × ~1260` px monochrome industrial sensor images; contact sheets crop a `500 × 320` horizontal band centered on the defect while reporting exact full-resolution `(H, W)` metrics.

### 1. Real Industrial Surface Verification (`KolektorSDD` Dataset Captures)

#### Deduplicated Hold-Out `test` Split (`kos25`–`kos50`, including `kos49_Part2` & `kos50_Part4`)
![KolektorSDD Deduplicated Hold-Out Test Contact Sheet](docs/assets/ksdd_test_contact_sheet.png)

#### Validation (`val`) Split (`kos01`–`kos24`)
![KolektorSDD Validation Contact Sheet](docs/assets/ksdd_val_contact_sheet.png)

#### Controlled Illumination Stress on Real Defect (`kos29_Part0`)
![KolektorSDD Illumination Stress Comparison](docs/assets/ksdd_illumination_stress_comparison.png)

### 2. Controlled Synthetic Sanity Check (Simulated Patterns — Non-Industrial)

> *Note: The contact sheet below evaluates 9 procedural `240 × 180` synthetic test patterns generated by `scripts/generate_verification_assets.py` to verify algorithm behavior under controlled ramps, noise, polarity, and highlight clipping; these are simulated sanity checks, not real industrial camera photographs.*

![Synthetic 9-Case Verification Contact Sheet](docs/assets/synthetic_9cases_contact_sheet.png)

## Dataset Source, Attribution & License (`CC BY-NC-SA 4.0`)

- **Dataset:** Kolektor Surface-Defect Dataset (`KolektorSDD` / `KSDD`)
- **Authors & Providers:** Domen Tabernik, Samo Šela, Jure Skvarč, and Danijel Skočaj — **Visual Cognitive Systems Laboratory (ViCoS Lab)**, Faculty of Computer and Information Science, University of Ljubljana, Slovenia, in collaboration with **Kolektor Group d.o.o.**
- **Official Source Links:** [ViCoS KolektorSDD Page](https://www.vicos.si/resources/kolektorsdd/) · [Fine Pixel Annotations Download](https://go.vicos.si/kolektorsdd) · Upstream archive SHA-256: `65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc`.
- **Bundled Subset (`data/real_subset/`):** Contains 48 byte-unique normalized lossless PNG images (`24 val` + `24 test`), 24 strict `{0, 255}` binary PNG ground-truth masks, [manifest.json](data/real_subset/manifest.json), and [DATASET_LICENSE.md](data/real_subset/DATASET_LICENSE.md) (`74` files, `15.34 MiB` total).
- **License & Redistribution Terms:** Licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/))**. Strictly permitted for **non-commercial academic, educational, and research use** with proper attribution, citation below, and ShareAlike propagation on the bundled subset (`data/real_subset/`) and real-image contact sheets (`docs/assets/ksdd_*.png`).

```bibtex
@article{Tabernik2019JIM,
  author  = {Tabernik, Domen and {\v{S}}ela, Samo and Skvar{\v{c}}, Jure and Sko{\v{c}}aj, Danijel},
  journal = {Journal of Intelligent Manufacturing},
  title   = {{Segmentation-Based Deep-Learning Approach for Surface-Defect Detection}},
  year    = {2019},
  month   = {May},
  day     = {15},
  issn    = {1572-8145},
  doi     = {10.1007/s10845-019-01476-x}
}
```

## Limits

These are classical single-image segmentation pipelines, not trained defect classifiers or validated production inspection systems. Global and fixed-offset methods can select coarse surface grain, edges, shadows, glare halos, and noise along with defects; thin or low-contrast hairline fractures remain sensitive to background grain thresholding, and saturated specular glare (`I = 255`) destroys underlying reflectance contrast. Results require domain-calibrated area/variance thresholds and visual review against labeled inspection data.
