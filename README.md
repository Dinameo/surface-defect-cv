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

For an input named `product.png`, the command writes `product_mask.png`, a single-channel binary mask with values 0 and 255, and `product_overlay.png`, the original color image with selected pixels highlighted in green. Existing outputs are not overwritten: each file is published with a no-replace hard link, and ordinary publication failures trigger rollback of files created by that command. The pair is not published atomically; process termination between the two links, or a rollback unlink failure, can leave one output behind. The source image is never used as an output path.

## Limits

This is a segmentation baseline, not a defect classifier or a validated inspection system. It can select texture, edges, shadows, glare, and noise along with defects; it may miss defects whose local contrast is weak or unlike the selected polarity. The Gaussian illumination estimate and fixed neighborhood may not suit all image sizes or lighting patterns. Results need visual review and later evaluation against representative labeled images, which are outside this milestone.
