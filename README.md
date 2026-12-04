# Dinameo

Dinameo is a midterm course project focused on classical computer vision for surface-defect detection and localization under changing illumination. The repository pairs a single-image illumination-normalization CLI (`dinameo.cli`) with a modular 6-chapter classical image-processing ablation suite (`dinameo.ablation`) and a quantitative evaluation harness (`dinameo.eval`). It does not train AI/ML models or assume a particular product class.

## Method

1. **Single-Image Baseline (`dinameo.cli`):** Reads one color image, converts it to grayscale, estimates broad illumination with a Gaussian-smoothed background, and divides the image by that background (`division_flatfield`). It then applies Gaussian adaptive thresholding (`dark` or `bright`) followed by elliptical morphological opening and closing.
2. **Modular 6-Chapter Ablation (`dinameo.ablation`):** Exposes five independently configurable classical stages (`color_channel`, `illumination`, `denoise`, `segmentation`, `morphology` + connected-component `min_area` filtering) spanning grayscale/HSV/CIELAB channels, flat-field division, CLAHE, morphological top-hat/black-hat, homomorphic FFT filtering, Gaussian/median/bilateral denoising, Otsu/adaptive/MAD-Z-score/Canny segmentation, and seven `PRESET_ABLATION_CONFIGS`.
3. **Quantitative & Stress Evaluation (`dinameo.eval`):** Evaluates pipelines on `defective` (Micro/Macro Pixel IoU, Dice/F1, Precision, Recall) and `good` (Micro/Max FPR, zero-tolerance False Alarm Rate) splits alongside per-image latency (`mean`/`p95` ms) under nominal (`uniform`) and deterministic lighting stress (`linear_gradient`, `vignette_shadow`, `low_high_gamma`, `specular_glare`).

## Usage

Install the package in an environment with Python 3.10 or newer, then run:

```text
dinameo path/to/product.png --output-dir outputs
```

Or run the module directly:

```text
python -m dinameo.cli path/to/product.png --output-dir outputs
```

The CLI accepts PNG, JPEG, and other formats supported by OpenCV. Useful options are:

```text
dinameo product.png --polarity bright --block-size 41 --offset 4 --kernel-size 5
```

- `--polarity`: `dark` (default) or `bright` local deviations.
- `--block-size`: odd adaptive-threshold neighborhood, at least 3 and no larger than the image's shorter side (default 31).
- `--offset`: finite local-threshold offset (default 5).
- `--kernel-size`: positive odd morphology kernel size no larger than the image's shorter side (default 3).
- `--output-dir`: output directory (default `outputs`).

For an input named `product.png`, the command writes `product_mask.png`, a single-channel binary mask with values 0 and 255, and `product_overlay.png`, the original color image with selected pixels highlighted in green. Both files are staged before publication. Existing outputs are not replaced: each staged file is published with a no-replace hard link. The pair is not published atomically, and a failed second link or process termination between links can leave one output behind. The source image is never used as an output path.

## Benchmark Summary (`KolektorSDD` 48-Item Byte-Unique Subset)

Evaluated across **48 byte-unique physical electrical commutators** (`24 val` [`kos01`–`kos24`] + `24 test` [`kos25, kos27–kos33, kos35–kos50`], **48/48 unique SHA-256 checksums** after removing upstream ViCoS duplicates `kos26` and `kos34`). All parameters were frozen strictly on `val` prior to the locked `test` evaluation (`uniform` nominal condition):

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

See [docs/real_dataset_evaluation.md](docs/real_dataset_evaluation.md) for full `val`/`test` tables, stress-scenario retention (`linear_gradient`, `vignette_shadow`, `low_high_gamma`, `specular_glare`), and per-image failure analysis.

## Visual Verification

All error overlays below use **Green = True Positive (TP)**, **Red = False Positive (FP)**, and **Yellow = False Negative (FN)**. For `500 × ~1260` px KolektorSDD captures, contact sheets display a `500 × 320` horizontal band centered on the defect while reporting exact full-resolution `(H, W)` metrics.

### Synthetic 9-Case Verification (`baseline_flatfield_zscore`)
![Synthetic 9-Case Verification Contact Sheet](docs/assets/synthetic_9cases_contact_sheet.png)

### KolektorSDD Validation (`val`) Contact Sheet
![KolektorSDD Validation Contact Sheet](docs/assets/ksdd_val_contact_sheet.png)

### KolektorSDD Deduplicated Hold-Out `test` Contact Sheet
![KolektorSDD Deduplicated Hold-Out Test Contact Sheet](docs/assets/ksdd_test_contact_sheet.png)

### KolektorSDD Illumination Stress Comparison (`kos29_Part0`)
![KolektorSDD Illumination Stress Comparison](docs/assets/ksdd_illumination_stress_comparison.png)

## Reproducing Quantitative & Visual Results

```powershell
# Run quantitative evaluation + 5-scenario illumination stress on val and deduplicated test
python -m dinameo.eval --manifest data/real_subset/manifest.json --split val --mask-mode strict --include-ablation --include-ksdd-calibrated --protocol-illuminations --max-contact-rows 36 --output-dir data/real_subset/eval_outputs/val
python -m dinameo.eval --manifest data/real_subset/manifest.json --split test --mask-mode strict --include-ablation --include-ksdd-calibrated --protocol-illuminations --max-contact-rows 36 --output-dir data/real_subset/eval_outputs/test

# Regenerate the 4 visual verification assets under docs/assets/
python scripts/generate_verification_assets.py

# Run the unit and integration test suite
python -m pytest -v
```

## Dataset Attribution & License

- **Dataset:** Kolektor Surface-Defect Dataset (`KolektorSDD`), Visual Cognitive Systems Laboratory (ViCoS Lab), University of Ljubljana & Kolektor Group d.o.o.
- **Official Links:** [ViCoS KolektorSDD](https://www.vicos.si/resources/kolektorsdd/) · Paper DOI: `10.1007/s10845-019-01476-x` (Tabernik et al., *Journal of Intelligent Manufacturing*, 2019).
- **License:** **CC BY-NC-SA 4.0** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International — non-commercial academic/educational research use; raw dataset and evaluation outputs remain excluded from Git via `.gitignore`). See local `data/real_subset/DATASET_LICENSE.md` after dataset setup.

## Limits

These are classical single-image segmentation pipelines, not trained defect classifiers or validated production inspection systems. Global and fixed-offset methods can select coarse surface grain, edges, shadows, glare halos, and noise along with defects; thin or low-contrast hairline fractures remain sensitive to background grain thresholding, and saturated specular glare (`I = 255`) destroys underlying reflectance contrast. Results require domain-calibrated area/variance thresholds and visual review against labeled inspection data.
