"""Generate the 4 visual verification PNG assets in docs/assets/ from current code."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from surface_defect_cv import ablation, eval as eval_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "real_subset" / "manifest.json"
DEFAULT_ASSETS_DIR = REPO_ROOT / "docs" / "assets"


def _save_png_optimized(bgr_image: np.ndarray, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb, mode="RGB")
    pil_img.save(destination, format="PNG", optimize=True, compress_level=9)


def _crop_band(
    arr: np.ndarray,
    center_y: int,
    band_height: int = 320,
) -> np.ndarray:
    height = arr.shape[0]
    if height <= band_height:
        return arr.copy()
    half = band_height // 2
    y0 = max(0, min(height - band_height, center_y - half))
    return arr[y0 : y0 + band_height].copy()


def _defect_center_y(gt_mask: np.ndarray) -> int:
    ys = np.nonzero(gt_mask > 0)[0]
    if ys.size == 0:
        return gt_mask.shape[0] // 2
    return int(np.rint(np.mean(ys)))


def _make_segmenters() -> dict[str, eval_mod.SegmenterSpec]:
    specs: dict[str, eval_mod.SegmenterSpec] = {
        "cli_baseline": eval_mod.make_baseline_segmenter("cli_baseline"),
    }
    for preset_name, cfg in ablation.PRESET_ABLATION_CONFIGS.items():
        specs[preset_name] = eval_mod.SegmenterSpec(
            name=preset_name,
            fn=lambda img, _cfg=cfg: ablation.run_ablation_pipeline(img, _cfg),
            params=cfg.to_dict(),
        )
    cal_cfg = ablation.AblationConfig(**eval_mod.KSDD_VAL_CALIBRATED_PARAMS)
    specs["ksdd_val_calibrated"] = eval_mod.SegmenterSpec(
        name="ksdd_val_calibrated",
        fn=lambda img, _cfg=cal_cfg: ablation.run_ablation_pipeline(img, _cfg),
        params=cal_cfg.to_dict(),
    )
    return specs


def _load_split_map(manifest_path: Path, split: str) -> dict[str, eval_mod.DatasetSample]:
    ds = eval_mod.load_dataset_from_manifest(manifest_path, split=split, mask_mode="strict")
    return {sample.sample_id: sample for sample in ds.samples}


def _build_ksdd_contact_sheet(
    *,
    manifest_path: Path,
    split: str,
    row_specs: list[tuple[str, str, str]],
    segmenters: dict[str, eval_mod.SegmenterSpec],
    output_path: Path,
    banner_title: str,
) -> None:
    samples = _load_split_map(manifest_path, split)
    visual_rows: list[dict[str, Any]] = []

    for config_name, sample_id, note in row_specs:
        sample = samples[sample_id]
        img_bgr = eval_mod._read_color_image(sample.image_path)
        if sample.split == "defective":
            assert sample.mask_path is not None
            gt_mask = eval_mod.load_and_validate_mask(
                sample.mask_path, expected_shape=img_bgr.shape[:2], mode="strict"
            )
        else:
            gt_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)

        pred_mask = eval_mod.validate_binary_mask(
            segmenters[config_name].fn(img_bgr),
            expected_shape=img_bgr.shape[:2],
            mode="nonzero",
            source_name=f"{config_name}({sample_id})",
        )
        counts = eval_mod.compute_confusion_counts(gt_mask, pred_mask)
        metrics = eval_mod.compute_segmentation_metrics_from_counts(**counts)
        overlay = eval_mod.render_error_overlay(img_bgr, gt_mask, pred_mask, alpha=0.75)

        center_y = _defect_center_y(gt_mask)
        crop_in = _crop_band(img_bgr, center_y, band_height=320)
        crop_gt = _crop_band(gt_mask, center_y, band_height=320)
        crop_pr = _crop_band(pred_mask, center_y, band_height=320)
        crop_ov = _crop_band(overlay, center_y, band_height=320)

        tag = f" [{note}]" if note else ""
        if sample.split == "defective":
            caption = (
                f"{config_name} | {sample_id}{tag} | "
                f"IoU={metrics['iou']:.3f} F1={metrics['dice']:.3f} Prec={metrics['precision']:.3f}"
            )
        else:
            caption = (
                f"{config_name} | {sample_id}{tag} | "
                f"FP={counts['fp']:,}px FPR={metrics['fpr']:.5f} alarm={counts['fp'] > 0}"
            )

        visual_rows.append(
            {
                "caption": caption,
                "input": crop_in,
                "gt_mask": crop_gt,
                "pred_mask": crop_pr,
                "overlay": crop_ov,
            }
        )

    sheet = eval_mod.build_contact_sheet(visual_rows, tile_width=250, tile_height=160)
    # Add concise title strip on top so GitHub readers know split & crop geometry.
    title_h = 34
    canvas = np.full((sheet.shape[0] + title_h, sheet.shape[1], 3), 24, dtype=np.uint8)
    canvas[title_h:] = sheet
    cv2.putText(
        canvas,
        banner_title,
        (16, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    _save_png_optimized(canvas, output_path)


def _build_illumination_stress_comparison(
    *,
    manifest_path: Path,
    segmenters: dict[str, eval_mod.SegmenterSpec],
    output_path: Path,
    sample_id: str = "kos29_Part0",
) -> None:
    samples = _load_split_map(manifest_path, "test")
    sample = samples[sample_id]
    raw_bgr = eval_mod._read_color_image(sample.image_path)
    assert sample.mask_path is not None
    gt_mask = eval_mod.load_and_validate_mask(
        sample.mask_path, expected_shape=raw_bgr.shape[:2], mode="strict"
    )
    center_y = _defect_center_y(gt_mask)

    configs = [
        "cli_baseline",
        "baseline_flatfield_zscore",
        "homomorphic_fft_zscore",
        "ksdd_val_calibrated",
    ]
    scenarios = [
        ("uniform", "uniform (nominal)", {}),
        ("linear_gradient", "linear_gradient (g=0.45, 30 deg)", {}),
        ("vignette_shadow", "vignette_shadow (kv=0.40, ds=0.45)", {}),
        ("low_high_gamma", "low_high_gamma (shown: gamma=2.00)", {"gamma": 2.00}),
        ("specular_glare", "specular_glare (A=180, clip=255)", {}),
    ]

    tile_w, tile_h = 240, 154
    pad = 12
    header_h = 68
    row_cap_h = 26
    num_cols = 5
    sheet_w = pad + num_cols * (tile_w + pad)
    row_h = row_cap_h + tile_h + pad
    sheet_h = header_h + len(scenarios) * row_h + pad
    canvas = np.full((sheet_h, sheet_w, 3), 246, dtype=np.uint8)

    # Header + legend
    canvas[:header_h, :] = (32, 37, 43)
    cv2.putText(
        canvas,
        "KolektorSDD Illumination Stress Comparison (test: kos29_Part0 | 500x320 defect-band crop, full-image metrics)",
        (pad + 4, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    col_titles = [
        "Stressed Input (GT cyan)",
        "cli_baseline",
        "baseline_flatfield_zscore",
        "homomorphic_fft_zscore",
        "ksdd_val_calibrated",
    ]
    for idx, title in enumerate(col_titles):
        x0 = pad + idx * (tile_w + pad)
        cv2.putText(
            canvas,
            title,
            (x0 + 4, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (215, 224, 234),
            1,
            cv2.LINE_AA,
        )
    legend_x = pad + 4
    for label, bgr in (
        ("TP: Green", eval_mod.TP_COLOR_BGR),
        ("FP: Red", eval_mod.FP_COLOR_BGR),
        ("FN: Yellow", eval_mod.FN_COLOR_BGR),
    ):
        cv2.rectangle(canvas, (legend_x, 53), (legend_x + 12, 63), bgr, -1)
        cv2.putText(
            canvas,
            label,
            (legend_x + 16, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (210, 215, 220),
            1,
            cv2.LINE_AA,
        )
        legend_x += 110

    gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for row_idx, (mode, row_label, extra_kw) in enumerate(scenarios):
        y_cap = header_h + 6 + row_idx * row_h
        y_tile = y_cap + row_cap_h

        stressed = eval_mod.apply_illumination_transform(raw_bgr, mode, **extra_kw)
        input_with_gt = stressed.copy()
        cv2.drawContours(input_with_gt, gt_contours, -1, (255, 255, 0), 2)

        subtitle = row_label
        if mode == "low_high_gamma":
            # Also report gamma=0.50 ksdd_val_calibrated metric alongside shown gamma=2.00
            stressed_low = eval_mod.apply_illumination_transform(raw_bgr, mode, gamma=0.50)
            pred_low = segmenters["ksdd_val_calibrated"].fn(stressed_low)
            m_low = eval_mod.compute_segmentation_metrics_from_counts(
                **eval_mod.compute_confusion_counts(gt_mask, pred_low)
            )
            subtitle = f"{row_label} | ksdd @gamma=0.50 F1={m_low['dice']:.3f}"

        cv2.putText(
            canvas,
            subtitle,
            (pad + 2, y_cap + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (25, 28, 32),
            1,
            cv2.LINE_AA,
        )

        # Column 0: stressed input with cyan GT contour
        crop_in = _crop_band(input_with_gt, center_y, band_height=320)
        tile_in = eval_mod._letterbox_tile(crop_in, tile_w, tile_h, nearest=False)
        canvas[y_tile : y_tile + tile_h, pad : pad + tile_w] = tile_in
        cv2.rectangle(canvas, (pad, y_tile), (pad + tile_w - 1, y_tile + tile_h - 1), (185, 190, 195), 1)

        # Columns 1..4: method overlays
        for col_idx, cfg_name in enumerate(configs, start=1):
            pred = eval_mod.validate_binary_mask(
                segmenters[cfg_name].fn(stressed),
                expected_shape=raw_bgr.shape[:2],
                mode="nonzero",
                source_name=f"{cfg_name}({mode})",
            )
            metrics = eval_mod.compute_segmentation_metrics_from_counts(
                **eval_mod.compute_confusion_counts(gt_mask, pred)
            )
            ov = eval_mod.render_error_overlay(stressed, gt_mask, pred, alpha=0.75)
            crop_ov = _crop_band(ov, center_y, band_height=320)
            tile_ov = eval_mod._letterbox_tile(crop_ov, tile_w, tile_h, nearest=False)

            # Metric badge in top-left of tile
            badge = f"IoU={metrics['iou']:.2f} F1={metrics['dice']:.2f}"
            cv2.rectangle(tile_ov, (4, 4), (138, 22), (24, 28, 32), -1)
            cv2.putText(
                tile_ov,
                badge,
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (245, 248, 250),
                1,
                cv2.LINE_AA,
            )

            x0 = pad + col_idx * (tile_w + pad)
            canvas[y_tile : y_tile + tile_h, x0 : x0 + tile_w] = tile_ov
            cv2.rectangle(canvas, (x0, y_tile), (x0 + tile_w - 1, y_tile + tile_h - 1), (185, 190, 195), 1)

    _save_png_optimized(canvas, output_path)


def _build_synthetic_9cases_contact_sheet(
    *,
    segmenter: eval_mod.SegmenterSpec,
    output_path: Path,
) -> None:
    rng = np.random.default_rng(2026)
    h, w = 180, 240
    yy, xx = np.mgrid[0:h, 0:w]

    gt_scratch = np.zeros((h, w), dtype=np.uint8)
    cv2.line(gt_scratch, (58, 96), (184, 72), 255, thickness=9)

    gt_spot = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(gt_spot, (120, 90), 8, 255, -1)

    def _to_bgr(arr: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return cv2.cvtColor(clipped, cv2.COLOR_GRAY2BGR)

    # 1. uniform
    base1 = np.full((h, w), 175.0, dtype=np.float32) + rng.normal(0.0, 2.0, (h, w))
    img1 = _to_bgr(np.where(gt_scratch > 0, base1 * 0.42, base1))

    # 2. gradient-left (brighter on right, darker on left)
    ramp_lr = 75.0 + 135.0 * (xx / float(w - 1))
    img2 = _to_bgr(np.where(gt_scratch > 0, ramp_lr * 0.42, ramp_lr) + rng.normal(0.0, 2.0, (h, w)))

    # 3. gradient-right (brighter on left, darker on right)
    ramp_rl = 210.0 - 135.0 * (xx / float(w - 1))
    img3 = _to_bgr(np.where(gt_scratch > 0, ramp_rl * 0.42, ramp_rl) + rng.normal(0.0, 2.0, (h, w)))

    # 4. shadow/vignette
    img4 = eval_mod.apply_illumination_transform(img1, "vignette_shadow")

    # 5. periodic texture
    stripes = 165.0 + 11.0 * np.sin(2.0 * np.pi * xx / 12.0)
    img5 = _to_bgr(np.where(gt_spot > 0, stripes * 0.40, stripes) + rng.normal(0.0, 2.0, (h, w)))

    # 6. strong noise
    img6 = _to_bgr(np.where(gt_spot > 0, 175.0 * 0.36, 175.0) + rng.normal(0.0, 10.0, (h, w)))

    # 7. bright polarity (bright defect on uneven ramp)
    ramp_b = 70.0 + 100.0 * (0.6 * xx / w + 0.4 * yy / h)
    img7 = _to_bgr(np.where(gt_scratch > 0, ramp_b * 1.65, ramp_b) + rng.normal(0.0, 2.0, (h, w)))

    # 8. low contrast (subtle dark crack under mild gradient)
    ramp_lc = 135.0 + 55.0 * (xx / float(w - 1))
    img8 = _to_bgr(np.where(gt_spot > 0, ramp_lc * 0.72, ramp_lc) + rng.normal(0.0, 1.8, (h, w)))

    # 9. clipped highlight (specular glare overlap on surface with dark crack)
    img9_base = _to_bgr(np.where(gt_scratch > 0, 165.0 * 0.38, 165.0) + rng.normal(0.0, 2.0, (h, w)))
    img9 = eval_mod.apply_illumination_transform(
        img9_base, "specular_glare", center=(0.45, 0.50), amplitude=150.0, sigma_gx_ratio=0.11, sigma_gy_ratio=0.07
    )

    cases = [
        ("01_uniform", img1, gt_scratch),
        ("02_gradient-left", img2, gt_scratch),
        ("03_gradient-right", img3, gt_scratch),
        ("04_shadow/vignette", img4, gt_scratch),
        ("05_periodic texture", img5, gt_spot),
        ("06_strong noise", img6, gt_spot),
        ("07_bright polarity", img7, gt_scratch),
        ("08_low contrast", img8, gt_spot),
        ("09_clipped highlight", img9, gt_scratch),
    ]

    visual_rows: list[dict[str, Any]] = []
    for case_name, bgr, gt in cases:
        pred = eval_mod.validate_binary_mask(
            segmenter.fn(bgr),
            expected_shape=bgr.shape[:2],
            mode="nonzero",
            source_name=case_name,
        )
        counts = eval_mod.compute_confusion_counts(gt, pred)
        metrics = eval_mod.compute_segmentation_metrics_from_counts(**counts)
        ov = eval_mod.render_error_overlay(bgr, gt, pred, alpha=0.75)
        visual_rows.append(
            {
                "caption": (
                    f"{segmenter.name} | {case_name} | "
                    f"IoU={metrics['iou']:.3f} F1={metrics['dice']:.3f} "
                    f"Prec={metrics['precision']:.3f} Rec={metrics['recall']:.3f}"
                ),
                "input": bgr,
                "gt_mask": gt,
                "pred_mask": pred,
                "overlay": ov,
            }
        )

    sheet = eval_mod.build_contact_sheet(visual_rows, tile_width=240, tile_height=180)
    _save_png_optimized(sheet, output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate surface-defect-cv docs/assets verification images.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    args = parser.parse_args(argv)

    segmenters = _make_segmenters()

    test_rows = [
        ("raw_otsu", "kos29_Part0", "global Otsu"),
        ("cli_baseline", "kos29_Part0", "fixed offset=5"),
        ("baseline_flatfield_zscore", "kos29_Part0", "uncalibrated preset"),
        ("ksdd_val_calibrated", "kos29_Part0", "val-frozen"),
        ("ksdd_val_calibrated", "kos25_Part4", "val-frozen"),
        ("ksdd_val_calibrated", "kos49_Part2", "new deduplicated"),
        ("ksdd_val_calibrated", "kos50_Part4", "new deduplicated"),
        ("baseline_flatfield_zscore", "kos37_Part1", "good surface"),
        ("ksdd_val_calibrated", "kos37_Part1", "good surface"),
    ]
    _build_ksdd_contact_sheet(
        manifest_path=args.manifest,
        split="test",
        row_specs=test_rows,
        segmenters=segmenters,
        output_path=args.assets_dir / "ksdd_test_contact_sheet.png",
        banner_title="KolektorSDD Deduplicated Hold-Out Test Contact Sheet (500x320 band crop; full-image metrics)",
    )

    val_rows = [
        ("raw_otsu", "kos05_Part5", "global Otsu"),
        ("cli_baseline", "kos05_Part5", "fixed offset=5"),
        ("baseline_flatfield_zscore", "kos05_Part5", "uncalibrated preset"),
        ("homomorphic_fft_zscore", "kos05_Part5", "FFT preset"),
        ("ksdd_val_calibrated", "kos05_Part5", "val-calibrated"),
        ("ksdd_val_calibrated", "kos10_Part3", "val-calibrated"),
        ("ksdd_val_calibrated", "kos04_Part3", "shallow crack FN"),
        ("baseline_flatfield_zscore", "kos13_Part0", "good surface"),
        ("ksdd_val_calibrated", "kos13_Part0", "good surface"),
    ]
    _build_ksdd_contact_sheet(
        manifest_path=args.manifest,
        split="val",
        row_specs=val_rows,
        segmenters=segmenters,
        output_path=args.assets_dir / "ksdd_val_contact_sheet.png",
        banner_title="KolektorSDD Validation Contact Sheet (500x320 band crop; full-image metrics)",
    )

    _build_illumination_stress_comparison(
        manifest_path=args.manifest,
        segmenters=segmenters,
        output_path=args.assets_dir / "ksdd_illumination_stress_comparison.png",
    )

    _build_synthetic_9cases_contact_sheet(
        segmenter=segmenters["baseline_flatfield_zscore"],
        output_path=args.assets_dir / "synthetic_9cases_contact_sheet.png",
    )

    for fname in (
        "ksdd_test_contact_sheet.png",
        "ksdd_val_contact_sheet.png",
        "ksdd_illumination_stress_comparison.png",
        "synthetic_9cases_contact_sheet.png",
    ):
        p = args.assets_dir / fname
        with Image.open(p) as im:
            print(f"Generated {p.name}: size={im.size}, bytes={p.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
