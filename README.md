# Dinameo

Dinameo is a midterm course project focused on classical computer vision for surface-defect detection and localization under changing illumination. The first implementation milestone is a small, single-image baseline; it does not train a model or assume a particular product or defect class.

## Method

The CLI reads one color image, converts it to grayscale, estimates broad illumination with a Gaussian-smoothed background, and divides the image by that background. It then applies Gaussian adaptive thresholding to select pixels darker or brighter than their local neighborhood, followed by morphological opening and closing. The threshold polarity is configurable because the baseline has no universal assumption about defect contrast.

## Usage

Install the package in an environment with Python 3.10 or newer, then run:

```text
dinameo path/to/product.png --output-dir outputs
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

## Ablation & Quantitative Evaluation

Dinameo also provides a modular 5-stage classical pipeline spanning six digital image processing topics (`dinameo.ablation`) and a quantitative evaluation harness with controlled illumination stress tests (`dinameo.eval`):

```text
python -m dinameo.eval --manifest data/real_subset/manifest.json --split val --mask-mode strict --include-ablation --protocol-illuminations --output-dir outputs/eval_val
```

- `dinameo.ablation`: configurable color channels (`gray`, `hsv_v`, `hsv_s`, `lab_l`), illumination/shading normalization (`none`, `hist_eq`, `clahe`, `division_flatfield`, `tophat_blackhat`, `homomorphic_fft`), spatial denoising (`none`, `gaussian`, `median`, `bilateral`), segmentation (`otsu`, `adaptive_mean`, `adaptive_gaussian`, `zscore_local`, `canny_closed`), morphological refinement with 8-connected component area filtering, and seven `PRESET_ABLATION_CONFIGS`.
- `dinameo.eval`: evaluates `cli_baseline` (`dinameo.cli.segment_defects`) and ablation configurations across `defective` (micro/macro Pixel IoU, Dice/F1, Precision, Recall) and `good` (False Positive Pixel Rate, False Alarm Rate) splits plus latency (`mean`/`p95` ms/image) under nominal and stress lighting (`uniform`, `linear_gradient`, `vignette_shadow`, `low_high_gamma`, `specular_glare`). Writes `eval_summary.json`, `eval_per_image.csv`, `eval_report.md`, and `contact_sheet.png`.

See `docs/real_dataset_evaluation.md` for empirical benchmark results and failure-mode analysis on the KolektorSDD industrial commutator subset.

## Limits

These are classical single-image segmentation pipelines, not trained defect classifiers or validated production inspection systems. Global and fixed-offset methods can select coarse surface grain, edges, shadows, glare halos, and noise along with defects, while saturated specular glare (`I = 255`) destroys underlying reflectance contrast. Results require domain-calibrated area/variance thresholds and visual review against labeled inspection data.
