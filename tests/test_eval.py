"""Unit and integration tests for surface-defect-cv quantitative evaluation harness (src/surface_defect_cv/eval.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import types

import cv2
import numpy as np
import pytest

from surface_defect_cv import cli
from surface_defect_cv import eval as eval_mod


def _write_png(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", array)
    assert ok
    path.write_bytes(buf.tobytes())


def _make_synthetic_dataset(root: Path, *, height: int = 80, width: int = 96) -> Path:
    """Create a synthetic industrial surface dataset with defective + good splits."""
    # Defective image 1: dark scratch bar on textured gray surface
    img1 = np.full((height, width, 3), 180, dtype=np.uint8)
    mask1 = np.zeros((height, width), dtype=np.uint8)
    img1[24:34, 20:70] = (35, 35, 35)
    mask1[24:34, 20:70] = 255
    _write_png(root / "defective" / "images" / "sample_01.png", img1)
    _write_png(root / "defective" / "masks" / "sample_01.png", mask1)

    # Defective image 2: dark spot defect, paired via <stem>_mask.png naming
    img2 = np.full((height, width, 3), 190, dtype=np.uint8)
    mask2 = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(img2, (48, 40), 7, (25, 25, 25), thickness=-1)
    cv2.circle(mask2, (48, 40), 7, 255, thickness=-1)
    _write_png(root / "defective" / "images" / "sample_02.png", img2)
    _write_png(root / "defective" / "masks" / "sample_02_mask.png", mask2)

    # Good image 1: uniform clean surface
    good1 = np.full((height, width, 3), 185, dtype=np.uint8)
    _write_png(root / "good" / "images" / "good_01.png", good1)

    # Good image 2: smooth mild illumination ramp (no local defect)
    ramp = np.linspace(160, 200, width, dtype=np.float32)[None, :]
    good2_gray = np.broadcast_to(ramp, (height, width)).astype(np.uint8)
    good2 = cv2.cvtColor(good2_gray, cv2.COLOR_GRAY2BGR)
    _write_png(root / "good" / "images" / "good_02.png", good2)

    return root


# ---------------------------------------------------------------------------
# 1. Confusion Counts, Segmentation Metrics & Timing Statistics
# ---------------------------------------------------------------------------


def test_confusion_counts_and_segmentation_metrics_exact() -> None:
    gt = np.zeros((4, 5), dtype=np.uint8)
    pred = np.zeros((4, 5), dtype=np.uint8)

    # GT positive = 6 pixels; Pred positive = 5 pixels; overlap TP = 3; FP = 2; FN = 3; TN = 12
    gt[0, :4] = 255
    gt[1, :2] = 255
    pred[0, 1:4] = 255
    pred[2, :2] = 255

    counts = eval_mod.compute_confusion_counts(gt, pred)
    assert counts == {"tp": 3, "fp": 2, "fn": 3, "tn": 12}

    metrics = eval_mod.compute_segmentation_metrics_from_counts(**counts)
    assert metrics["iou"] == pytest.approx(3 / 8)
    assert metrics["dice"] == pytest.approx(6 / 11)
    assert metrics["f1"] == pytest.approx(6 / 11)
    assert metrics["precision"] == pytest.approx(3 / 5)
    assert metrics["recall"] == pytest.approx(3 / 6)
    assert metrics["fpr"] == pytest.approx(2 / 14)


def test_segmentation_metrics_zero_denominator_edge_cases() -> None:
    # Both GT and Pred empty -> exact match (1.0), FPR = 0.0
    both_empty = eval_mod.compute_segmentation_metrics_from_counts(tp=0, fp=0, fn=0, tn=100)
    assert both_empty["iou"] == 1.0
    assert both_empty["dice"] == 1.0
    assert both_empty["precision"] == 1.0
    assert both_empty["recall"] == 1.0
    assert both_empty["fpr"] == 0.0

    # Missed all GT pixels with all-zero prediction -> all 0.0
    missed_all = eval_mod.compute_segmentation_metrics_from_counts(tp=0, fp=0, fn=10, tn=90)
    assert missed_all["iou"] == 0.0
    assert missed_all["dice"] == 0.0
    assert missed_all["f1"] == 0.0
    assert missed_all["precision"] == 0.0
    assert missed_all["recall"] == 0.0

    # Pure false alarm on empty GT -> precision 0.0, recall 0.0, IoU 0.0
    pure_fp = eval_mod.compute_segmentation_metrics_from_counts(tp=0, fp=5, fn=0, tn=95)
    assert pure_fp["iou"] == 0.0
    assert pure_fp["precision"] == 0.0
    assert pure_fp["recall"] == 0.0
    assert pure_fp["fpr"] == pytest.approx(0.05)


def test_timing_stats_mean_and_p95() -> None:
    samples = [1.0, 2.0, 3.0, 4.0, 20.0]
    stats = eval_mod.compute_timing_stats(samples)
    assert stats["mean"] == pytest.approx(6.0)
    assert stats["p95"] == pytest.approx(float(np.percentile(samples, 95)))
    assert stats["median"] == pytest.approx(3.0)
    assert stats["min"] == pytest.approx(1.0)
    assert stats["max"] == pytest.approx(20.0)
    assert stats["total"] == pytest.approx(30.0)

    empty_stats = eval_mod.compute_timing_stats([])
    assert empty_stats["mean"] is None
    assert empty_stats["p95"] is None
    assert empty_stats["total"] == 0.0


# ---------------------------------------------------------------------------
# 2. Mask Validation & Dataset Loading (Directory + Manifest)
# ---------------------------------------------------------------------------


def test_validate_binary_mask_modes_and_errors() -> None:
    raw_01 = np.array([[0, 1], [2, 0]], dtype=np.uint8)

    # Nonzero (>0) mode normalizes >0 to 255
    norm = eval_mod.validate_binary_mask(raw_01, expected_shape=(2, 2), mode="nonzero")
    assert norm.dtype == np.uint8
    assert np.array_equal(norm, np.array([[0, 255], [255, 0]], dtype=np.uint8))

    # Strict (0/255) mode rejects values other than 0 and 255
    with pytest.raises(ValueError, match="strict binary mask"):
        eval_mod.validate_binary_mask(raw_01, expected_shape=(2, 2), mode="strict")

    valid_strict = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    assert np.array_equal(
        eval_mod.validate_binary_mask(valid_strict, expected_shape=(2, 2), mode="strict"),
        valid_strict,
    )

    # Shape mismatch raises clear error
    with pytest.raises(ValueError, match="does not match image shape"):
        eval_mod.validate_binary_mask(valid_strict, expected_shape=(4, 4))

    # Multi-channel colored mask raises error
    colored = np.zeros((4, 4, 3), dtype=np.uint8)
    colored[1, 1] = (0, 255, 0)
    with pytest.raises(ValueError, match="differing color channels"):
        eval_mod.validate_binary_mask(colored)

    # 4-channel RGBA mask with transparent background raises ambiguity error
    rgba_transparent = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba_transparent[:, :, :3] = 255
    rgba_transparent[1:3, 1:3, 3] = 255
    with pytest.raises(ValueError, match="non-opaque alpha"):
        eval_mod.validate_binary_mask(rgba_transparent)


def test_load_dataset_from_dir_errors_on_missing_or_mismatched_mask(tmp_path: Path) -> None:
    ds_root = tmp_path / "broken_ds"
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    _write_png(ds_root / "defective" / "images" / "a.png", img)
    (ds_root / "defective" / "masks").mkdir(parents=True)

    # Missing mask for defective image a.png
    with pytest.raises(FileNotFoundError, match="missing ground-truth mask"):
        eval_mod.load_dataset_from_dir(ds_root)

    # Mismatched mask size (32x32 vs 64x64)
    wrong_mask = np.zeros((32, 32), dtype=np.uint8)
    _write_png(ds_root / "defective" / "masks" / "a.png", wrong_mask)
    with pytest.raises(ValueError, match="does not match image shape"):
        eval_mod.load_dataset_from_dir(ds_root)

    # Fix mask size, then add orphan mask -> caught
    right_mask = np.zeros((64, 64), dtype=np.uint8)
    _write_png(ds_root / "defective" / "masks" / "a.png", right_mask)
    _write_png(ds_root / "defective" / "masks" / "orphan.png", right_mask)
    with pytest.raises(ValueError, match="unmatched mask files"):
        eval_mod.load_dataset_from_dir(ds_root)


def test_load_dataset_from_manifest_schemas(tmp_path: Path) -> None:
    ds_root = _make_synthetic_dataset(tmp_path / "real_subset")

    # Schema 1: {"samples": [...]} with relative paths and category metadata
    manifest_samples = {
        "dataset": "real_subset",
        "samples": [
            {
                "id": "metal_01",
                "image_relpath": "defective/images/sample_01.png",
                "mask_relpath": "defective/masks/sample_01.png",
                "split": "defective",
                "category": "scratch",
            },
            {
                "id": "metal_good_01",
                "image": "good/images/good_01.png",
                "label": "good",
                "category": "metal",
            },
        ],
    }
    manifest_path = ds_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_samples), encoding="utf-8")

    loaded = eval_mod.load_dataset(ds_root)
    assert len(loaded.defective_samples) == 1
    assert len(loaded.good_samples) == 1
    assert loaded.defective_samples[0].sample_id == "metal_01"
    assert loaded.defective_samples[0].category == "scratch"

    # Schema 2: {"defective": [...], "good": [...]}
    manifest_grouped = {
        "defective": [
            {
                "image": "defective/images/sample_02.png",
                "mask": "defective/masks/sample_02_mask.png",
            }
        ],
        "good": ["good/images/good_01.png", "good/images/good_02.png"],
    }
    grouped_path = tmp_path / "grouped_manifest.json"
    grouped_path.write_text(
        json.dumps({"root": str(ds_root), **manifest_grouped}),
        encoding="utf-8",
    )
    loaded_grouped = eval_mod.load_dataset_from_manifest(grouped_path)
    assert len(loaded_grouped.defective_samples) == 1
    assert len(loaded_grouped.good_samples) == 2

    # Missing mask in defective manifest entry raises ValueError
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps([{"image": str(ds_root / "defective/images/sample_01.png"), "split": "defective"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing a 'mask' path"):
        eval_mod.load_dataset_from_manifest(bad_manifest)


# ---------------------------------------------------------------------------
# 3. Baseline Pipeline Parity, Delegation & Optional Ablation Integration
# ---------------------------------------------------------------------------


def test_segment_defects_matches_cli_process_image_bit_for_bit(tmp_path: Path) -> None:
    ds_root = _make_synthetic_dataset(tmp_path / "ds")
    img_path = ds_root / "defective" / "images" / "sample_01.png"
    cli_out = tmp_path / "cli_out"

    mask_path, _ = cli.process_image(
        img_path,
        cli_out,
        block_size=31,
        offset=5.0,
        kernel_size=3,
        polarity="dark",
    )
    cli_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    eval_mask = eval_mod.segment_defects(
        img_bgr,
        block_size=31,
        offset=5.0,
        kernel_size=3,
        polarity="dark",
    )
    assert np.array_equal(cli_mask, eval_mask)


def test_segment_defects_delegates_to_cli_segment_defects_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: dict[str, object] = {}

    def fake_cli_segment(gray: np.ndarray, block_size: int = 31, polarity: str = "dark") -> np.ndarray:
        called["ndim"] = gray.ndim
        called["block_size"] = block_size
        called["polarity"] = polarity
        out = np.zeros(gray.shape[:2], dtype=np.uint8)
        out[2:5, 3:6] = 255
        return out

    monkeypatch.setattr(cli, "segment_defects", fake_cli_segment, raising=False)
    sample_bgr = np.full((32, 32, 3), 150, dtype=np.uint8)
    res = eval_mod.segment_defects(sample_bgr, block_size=15, polarity="bright")
    assert called == {"ndim": 2, "block_size": 15, "polarity": "bright"}
    assert int(np.count_nonzero(res)) == 9


def test_discover_ablation_segmenters_optional_and_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure absence of surface_defect_cv.ablation does not raise
    monkeypatch.setitem(sys.modules, "surface_defect_cv.ablation", None)
    assert eval_mod.discover_ablation_segmenters() == []

    # Inject a fake surface_defect_cv.ablation module to verify multi-config discovery
    fake_ablation = types.ModuleType("surface_defect_cv.ablation")
    fake_ablation.ABLATION_CONFIGS = {  # type: ignore[attr-defined]
        "ablation_zero": lambda img: np.zeros(img.shape[:2], dtype=np.uint8),
        "ablation_center": lambda img: np.pad(
            np.full((img.shape[0] - 4, img.shape[1] - 4), 255, dtype=np.uint8), 2
        ),
    }
    monkeypatch.setitem(sys.modules, "surface_defect_cv.ablation", fake_ablation)
    specs = eval_mod.discover_ablation_segmenters()
    assert [s.name for s in specs] == ["ablation_zero", "ablation_center"]

    # Also verify config-object + run_pipeline(image, config) discovery pattern
    fake_ablation2 = types.ModuleType("surface_defect_cv.ablation")
    fake_ablation2.ABLATION_PRESETS = {  # type: ignore[attr-defined]
        "preset_a": {"thresh": 50},
        "preset_b": {"thresh": 200},
    }
    fake_ablation2.run_pipeline = (  # type: ignore[attr-defined]
        lambda img, cfg: np.where(img[:, :, 0] < cfg["thresh"], np.uint8(255), np.uint8(0))
    )
    monkeypatch.setitem(sys.modules, "surface_defect_cv.ablation", fake_ablation2)
    specs2 = eval_mod.discover_ablation_segmenters()
    assert [s.name for s in specs2] == ["preset_a", "preset_b"]
    test_img = np.full((16, 16, 3), 100, dtype=np.uint8)
    assert int(np.count_nonzero(specs2[0].fn(test_img))) == 0
    assert int(np.count_nonzero(specs2[1].fn(test_img))) == 256


def test_micro_vs_macro_aggregation_across_unequal_defects(tmp_path: Path) -> None:
    ds_root = tmp_path / "micro_macro_ds"
    img = np.full((40, 40, 3), 128, dtype=np.uint8)

    # Sample A: small 2-pixel defect, completely missed (IoU_A = 0.0)
    mask_a = np.zeros((40, 40), dtype=np.uint8)
    mask_a[0, :2] = 255
    _write_png(ds_root / "defective" / "images" / "a.png", img)
    _write_png(ds_root / "defective" / "masks" / "a.png", mask_a)

    # Sample B: large 100-pixel defect, perfectly predicted (IoU_B = 1.0)
    img_b = img.copy()
    img_b[10:20, 10:20] = 10
    mask_b = np.zeros((40, 40), dtype=np.uint8)
    mask_b[10:20, 10:20] = 255
    _write_png(ds_root / "defective" / "images" / "b.png", img_b)
    _write_png(ds_root / "defective" / "masks" / "b.png", mask_b)

    def dark_lt_50(image: np.ndarray) -> np.ndarray:
        return np.where(image[:, :, 0] < 50, np.uint8(255), np.uint8(0))

    res = eval_mod.evaluate_dataset(ds_root, segmenters={"dark_lt_50": dark_lt_50})
    sc = res.scenarios[0]
    # Micro IoU = 100 / (100 + 2) = 100 / 102; Macro IoU = (0.0 + 1.0) / 2 = 0.5
    assert sc.defective_metrics["micro"]["iou"] == pytest.approx(100 / 102)
    assert sc.defective_metrics["per_image"]["iou"]["mean"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4. Controlled Illumination Stress Transforms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "transform_name",
    list(eval_mod.SUPPORTED_ILLUMINATION_MODES),
)
def test_illumination_stress_transforms_preserve_shape_and_dtype(transform_name: str) -> None:
    bgr = np.full((64, 80, 3), 140, dtype=np.uint8)
    gray = np.full((64, 80), 140, dtype=np.uint8)

    out_bgr = eval_mod.apply_illumination_transform(bgr, transform_name)
    out_gray = eval_mod.apply_illumination_transform(gray, transform_name)

    assert out_bgr.shape == bgr.shape and out_bgr.dtype == np.uint8
    assert out_gray.shape == gray.shape and out_gray.dtype == np.uint8

    # Deterministic check
    assert np.array_equal(out_bgr, eval_mod.apply_illumination_transform(bgr, transform_name))


def test_illumination_transforms_spatial_behavior_and_validation() -> None:
    img = np.full((80, 80, 3), 160, dtype=np.uint8)

    # Vignette darkens corners relative to center
    vig = eval_mod.apply_illumination_transform(img, "vignette", strength=0.6)
    assert int(vig[40, 40, 0]) > int(vig[0, 0, 0])

    # Gradient creates directional intensity difference across x-axis when angle_deg=0
    grad = eval_mod.apply_illumination_transform(img, "gradient", strength=0.4, angle_deg=0.0)
    assert int(grad[40, -1, 0]) > int(grad[40, 0, 0])

    # Glare increases intensity near hotspot
    glare = eval_mod.apply_illumination_transform(img, "glare", center=(0.0, 0.0), amplitude=80.0)
    assert int(glare[40, 40, 0]) > int(glare[0, 0, 0])

    # Gamma > 1 darkens midtones
    dark_gamma = eval_mod.apply_illumination_transform(img, "gamma", gamma=2.0)
    assert int(dark_gamma[20, 20, 0]) < 160

    with pytest.raises(ValueError, match="unknown illumination transform"):
        eval_mod.apply_illumination_transform(img, "strobe_unknown")


# ---------------------------------------------------------------------------
# 5. Error Overlay Colors, End-to-End Outputs & CLI Execution
# ---------------------------------------------------------------------------


def test_render_error_overlay_bgr_colors() -> None:
    base = np.full((10, 10, 3), 100, dtype=np.uint8)
    gt = np.zeros((10, 10), dtype=np.uint8)
    pred = np.zeros((10, 10), dtype=np.uint8)

    gt[1, 1] = 255
    pred[1, 1] = 255  # TP -> Green (0, 255, 0)

    pred[2, 2] = 255  # FP -> Red (0, 0, 255)

    gt[3, 3] = 255    # FN -> Yellow (0, 255, 255)

    exact = eval_mod.render_error_overlay(base, gt, pred, alpha=1.0)
    assert tuple(int(c) for c in exact[1, 1]) == (0, 255, 0)
    assert tuple(int(c) for c in exact[2, 2]) == (0, 0, 255)
    assert tuple(int(c) for c in exact[3, 3]) == (0, 255, 255)
    assert tuple(int(c) for c in exact[0, 0]) == (100, 100, 100)

    blended = eval_mod.render_error_overlay(base, gt, pred)
    # TP green dominates
    assert blended[1, 1, 1] > blended[1, 1, 0] and blended[1, 1, 1] > blended[1, 1, 2]
    # FP red dominates
    assert blended[2, 2, 2] > blended[2, 2, 0] and blended[2, 2, 2] > blended[2, 2, 1]
    # FN yellow: green == red > blue
    assert blended[3, 3, 1] == blended[3, 3, 2] and blended[3, 3, 1] > blended[3, 3, 0]


def test_evaluate_dataset_micro_macro_good_alarms_and_outputs(tmp_path: Path) -> None:
    ds_root = _make_synthetic_dataset(tmp_path / "eval_ds")
    out_dir = tmp_path / "kết_quả_đánh_giá"  # Also verifies Unicode path safety on Windows

    def noisy_detector(image: np.ndarray) -> np.ndarray:
        mask = eval_mod.segment_defects(image)
        # Inject 3 false-positive pixels in top-left corner on every image
        out = mask.copy()
        out[0, :3] = 255
        return out

    result = eval_mod.evaluate_dataset(
        ds_root,
        segmenters={
            "baseline": eval_mod.make_baseline_segmenter("baseline"),
            "noisy": noisy_detector,
        },
        illuminations=["none", "gamma"],
        false_alarm_pixel_threshold=0,
        output_dir=out_dir,
    )

    assert len(result.scenarios) == 4
    assert len(result.per_image) == 4 * 4  # 4 scenarios * 4 images

    by_sc = {s.scenario: s for s in result.scenarios}
    baseline_clean = by_sc["baseline__none"]
    noisy_clean = by_sc["noisy__none"]

    # Baseline on synthetic clean dark defects should achieve strong IoU and 0 false alarms
    assert baseline_clean.defective_metrics["micro"]["iou"] > 0.7
    assert baseline_clean.good_metrics["fpr_micro"] == 0.0
    assert baseline_clean.good_metrics["false_alarm_rate"] == 0.0
    assert baseline_clean.timing_ms["mean"] is not None and baseline_clean.timing_ms["mean"] >= 0.0
    assert baseline_clean.timing_ms["p95"] is not None and baseline_clean.timing_ms["p95"] >= 0.0

    # Noisy detector triggers false alarms on 100% of good images when threshold == 0
    assert noisy_clean.good_metrics["false_alarm_rate"] == 1.0
    assert noisy_clean.good_metrics["fp_pixels"] >= 6

    # Raising false_alarm_pixel_threshold above 3 suppresses the 3-pixel false alarm
    suppressed = eval_mod.evaluate_dataset(
        ds_root,
        segmenters={"noisy": noisy_detector},
        false_alarm_pixel_threshold=5,
    )
    assert suppressed.scenarios[0].good_metrics["false_alarm_rate"] == 0.0

    # Verify all 4 output artifacts exist and are valid
    summary_file = out_dir / "eval_summary.json"
    csv_file = out_dir / "eval_per_image.csv"
    report_file = out_dir / "eval_report.md"
    sheet_file = out_dir / "contact_sheet.png"

    for artifact in (summary_file, csv_file, report_file, sheet_file):
        assert artifact.is_file() and artifact.stat().st_size > 0

    summary_json = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary_json["num_defective"] == 2
    assert summary_json["num_good"] == 2
    assert "baseline__none" in summary_json["by_scenario"]

    with csv_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16
    assert {"iou", "dice", "f1", "precision", "recall", "fpr", "elapsed_ms"}.issubset(
        rows[0].keys()
    )

    md_text = report_file.read_text(encoding="utf-8")
    assert "baseline__none" in md_text
    assert "noisy__gamma" in md_text

    # Decode contact sheet PNG and verify 4-column width (10 + 4 * (240 + 10) = 1010 px)
    raw_png = np.fromfile(sheet_file, dtype=np.uint8)
    decoded_sheet = cv2.imdecode(raw_png, cv2.IMREAD_COLOR)
    assert decoded_sheet is not None
    assert decoded_sheet.ndim == 3 and decoded_sheet.shape[2] == 3
    assert decoded_sheet.shape[1] == 1010


def test_cli_python_m_surface_defect_cv_eval_and_error_exit_code(tmp_path: Path) -> None:
    ds_root = _make_synthetic_dataset(tmp_path / "cli_ds")
    out_dir = tmp_path / "cli_outputs"

    # Direct main() invocation with multiple illumination stress conditions
    rc = eval_mod.main(
        [
            str(ds_root),
            "--output-dir",
            str(out_dir),
            "--illumination",
            "none",
            "uniform",
            "glare",
        ]
    )
    assert rc == 0
    assert (out_dir / "eval_summary.json").is_file()
    assert (out_dir / "eval_per_image.csv").is_file()
    assert (out_dir / "eval_report.md").is_file()
    assert (out_dir / "contact_sheet.png").is_file()

    # Subprocess execution via `python -m surface_defect_cv.eval`
    sub_out = tmp_path / "sub_outputs"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "surface_defect_cv.eval",
            "--dataset",
            str(ds_root),
            "--output-dir",
            str(sub_out),
            "--all-illuminations",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary_data = json.loads((sub_out / "eval_summary.json").read_text(encoding="utf-8"))
    assert len(summary_data["scenarios"]) == len(eval_mod.ALL_ILLUMINATION_MODES)

    # Error handling returns exit code 2
    bad_rc = eval_mod.main([str(tmp_path / "nonexistent_dir"), "--output-dir", str(tmp_path / "x")])
    assert bad_rc == 2


def test_real_integration_cli_segment_defects_and_ablation_presets(tmp_path: Path) -> None:
    ds_root = _make_synthetic_dataset(tmp_path / "int_ds", height=96, width=96)
    sample_img_path = ds_root / "defective" / "images" / "sample_01.png"
    sample_bgr = cv2.imread(str(sample_img_path), cv2.IMREAD_COLOR)

    # 1. Verify cli.segment_defects exists natively and matches cli.process_image
    direct_cli_mask = cli.segment_defects(sample_bgr)
    proc_mask_path, _ = cli.process_image(sample_img_path, tmp_path / "proc_out")
    proc_mask = cv2.imread(str(proc_mask_path), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(direct_cli_mask, proc_mask)

    # 2. Verify discover_ablation_segmenters loads all 7 real PRESET_ABLATION_CONFIGS
    real_specs = eval_mod.discover_ablation_segmenters()
    assert {s.name for s in real_specs} == {
        "raw_otsu",
        "hist_eq_otsu",
        "clahe_adaptive_gaussian",
        "baseline_flatfield_zscore",
        "homomorphic_fft_zscore",
        "lab_bilateral_tophat",
        "canny_morphology",
    }
    for spec in real_specs:
        assert "segmentation" in spec.params

    # 3. Verify CLI --include-ablation + --protocol-illuminations + multi-split manifest.json
    split_manifest = {
        "dataset_name": "synthetic_splits",
        "splits": {
            "val": {
                "defective": [
                    {
                        "id": "v_def_01",
                        "image": "defective/images/sample_01.png",
                        "mask": "defective/masks/sample_01.png",
                    }
                ],
                "good": [{"id": "v_good_01", "image": "good/images/good_01.png"}],
            },
            "test": {
                "defective": [
                    {
                        "id": "t_def_02",
                        "image": "defective/images/sample_02.png",
                        "mask": "defective/masks/sample_02_mask.png",
                    }
                ],
                "good": [{"id": "t_good_02", "image": "good/images/good_02.png"}],
            },
        },
    }
    manifest_file = ds_root / "manifest.json"
    manifest_file.write_text(json.dumps(split_manifest), encoding="utf-8")

    out_val = tmp_path / "int_val_out"
    rc = eval_mod.main(
        [
            "--manifest",
            str(manifest_file),
            "--split",
            "val",
            "--include-ablation",
            "--include-ksdd-calibrated",
            "--protocol-illuminations",
            "--output-dir",
            str(out_val),
        ]
    )
    assert rc == 0
    summary = json.loads((out_val / "eval_summary.json").read_text(encoding="utf-8"))
    # 9 configs (cli_baseline + 7 presets + ksdd_val_calibrated) * 5 protocol illuminations = 45 scenarios
    assert len(summary["scenarios"]) == 9 * 5
    # Verify low_high_gamma ran symmetric pair (2x evaluations: 2 defective, 2 good)
    lhg = summary["by_scenario"]["cli_baseline__low_high_gamma"]
    assert lhg["num_defective"] == 2
    assert lhg["num_good"] == 2
    assert lhg["params"]["illumination_params"]["gamma_pair"] == [0.5, 2.0]


@pytest.mark.parametrize(
    "bad_dtype",
    [np.float32, np.float64, np.uint16, np.int32, np.bool_],
)
def test_cli_segment_defects_rejects_non_uint8_dtypes(bad_dtype: object) -> None:
    arr_2d = np.zeros((32, 32), dtype=bad_dtype)  # type: ignore[call-overload]
    arr_3d = np.zeros((32, 32, 3), dtype=bad_dtype)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="Input image must have dtype uint8\\."):
        cli.segment_defects(arr_2d)
    with pytest.raises(ValueError, match="Input image must have dtype uint8\\."):
        cli.segment_defects(arr_3d)


def test_cli_python_m_surface_defect_cv_cli_entrypoint(tmp_path: Path) -> None:
    ds_root = _make_synthetic_dataset(tmp_path / "cli_main_ds")
    sample_img = ds_root / "defective" / "images" / "sample_01.png"
    out_dir = tmp_path / "cli_main_out"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "surface_defect_cv.cli",
            str(sample_img),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "sample_01_mask.png").is_file()
    assert (out_dir / "sample_01_overlay.png").is_file()

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "surface_defect_cv.cli",
            str(tmp_path / "missing.png"),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2


def test_bundled_real_subset_integrity_and_license() -> None:
    import hashlib

    repo_root = Path(__file__).resolve().parents[1]
    subset_root = repo_root / "data" / "real_subset"
    license_file = subset_root / "DATASET_LICENSE.md"
    manifest_file = subset_root / "manifest.json"

    assert license_file.is_file()
    assert manifest_file.is_file()
    license_text = license_file.read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in license_text
    assert "Tabernik2019JIM" in license_text

    val_ds = eval_mod.load_dataset_from_manifest(manifest_file, split="val", mask_mode="strict")
    test_ds = eval_mod.load_dataset_from_manifest(manifest_file, split="test", mask_mode="strict")
    assert len(val_ds.defective_samples) == 12
    assert len(val_ds.good_samples) == 12
    assert len(test_ds.defective_samples) == 12
    assert len(test_ds.good_samples) == 12

    all_samples = val_ds.samples + test_ds.samples
    assert len(all_samples) == 48
    file_shas = {hashlib.sha256(s.image_path.read_bytes()).hexdigest() for s in all_samples}
    assert len(file_shas) == 48

    max_bytes = 100 * 1024 * 1024
    for path in subset_root.rglob("*"):
        if path.is_file() and "eval_outputs" not in path.parts:
            assert path.stat().st_size < max_bytes


def test_backward_compatible_dinameo_shims_and_entrypoints(tmp_path: Path) -> None:
    import dinameo
    import dinameo.cli as legacy_cli
    import dinameo.eval as legacy_eval
    import surface_defect_cv

    assert dinameo.__version__ == surface_defect_cv.__version__
    assert legacy_cli.segment_defects is cli.segment_defects
    assert legacy_eval.evaluate_dataset is eval_mod.evaluate_dataset

    for mod_name in ("surface_defect_cv.cli", "surface_defect_cv.eval", "dinameo.cli", "dinameo.eval"):
        proc = subprocess.run(
            [sys.executable, "-m", mod_name, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    ds_root = _make_synthetic_dataset(tmp_path / "shim_ds")
    sample_img = ds_root / "defective" / "images" / "sample_01.png"
    shim_out = tmp_path / "shim_out"
    cli_proc = subprocess.run(
        [sys.executable, "-m", "dinameo.cli", str(sample_img), "--output-dir", str(shim_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert (shim_out / "sample_01_mask.png").is_file()
