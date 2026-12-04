"""Comprehensive unit tests for surface-defect-cv 6-chapter classical ablation module."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from surface_defect_cv.ablation import (
    CHAPTER_STAGE_MAP,
    COLOR_CHANNELS,
    DENOISE_METHODS,
    ILLUMINATION_METHODS,
    MORPH_SHAPES,
    POLARITY_MODES,
    PRESET_ABLATION_CONFIGS,
    SEGMENTATION_METHODS,
    AblationConfig,
    AblationResult,
    apply_denoise,
    extract_color_channel,
    get_preset_config,
    normalize_illumination,
    refine_mask_morphology,
    run_ablation_pipeline,
    run_ablation_with_intermediates,
    segment_defects,
)

EXPECTED_PRESETS = {
    "raw_otsu",
    "hist_eq_otsu",
    "clahe_adaptive_gaussian",
    "baseline_flatfield_zscore",
    "homomorphic_fft_zscore",
    "lab_bilateral_tophat",
    "canny_morphology",
}


def _compute_iou(pred: np.ndarray, target: np.ndarray) -> float:
    pred_fg = pred > 0
    target_fg = target > 0
    intersection = int(np.logical_and(pred_fg, target_fg).sum())
    union = int(np.logical_or(pred_fg, target_fg).sum())
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return intersection / union


def _make_synthetic_defect_scene(
    *,
    height: int = 128,
    width: int = 128,
    polarity: str = "dark",
    uneven_lighting: bool = True,
    noise_std: float = 2.0,
    seed: int = 42,
    as_bgr: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    if uneven_lighting:
        background = 70.0 + 140.0 * (0.6 * xx / width + 0.4 * yy / height)
    else:
        background = np.full((height, width), 170.0, dtype=np.float64)

    gt = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(gt, (width // 2, height // 2), max(5, min(height, width) // 12), 255, -1)

    if polarity == "dark":
        factor = np.where(gt > 0, 0.40, 1.0)
    elif polarity == "bright":
        factor = np.where(gt > 0, 1.55, 1.0)
    else:
        raise ValueError(f"unsupported synthetic polarity: {polarity}")

    gray = np.clip(
        np.rint(background * factor + rng.normal(0.0, noise_std, size=(height, width))),
        0,
        255,
    ).astype(np.uint8)
    if not as_bgr:
        return gray, gt
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return bgr, gt


def _assert_valid_binary_mask(mask: np.ndarray, expected_shape: tuple[int, int]) -> None:
    assert isinstance(mask, np.ndarray)
    assert mask.dtype == np.uint8
    assert mask.shape == expected_shape
    assert set(np.unique(mask).tolist()).issubset({0, 255})


# ---------------------------------------------------------------------------
# 1. Color space stage (Chapter 1)
# ---------------------------------------------------------------------------


def test_color_channels_on_bgr_detect_chromatic_and_lightness_defects() -> None:
    # Iso-luminant chromatic patch: same intensity V/L contrast, high saturation difference.
    bgr = np.full((64, 64, 3), (120, 120, 120), dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(gt, (32, 32), 10, 255, -1)
    bgr[gt > 0] = (40, 120, 220)

    for channel in COLOR_CHANNELS:
        extracted = extract_color_channel(bgr, channel)
        assert extracted.dtype == np.uint8
        assert extracted.shape == (64, 64)

    sat = extract_color_channel(bgr, "hsv_s")
    assert int(sat[gt > 0].mean()) > int(sat[gt == 0].mean()) + 120

    cfg = AblationConfig(
        color_channel="hsv_s",
        illumination="none",
        denoise="none",
        segmentation="otsu",
        polarity="bright",
        open_ksize=0,
        close_ksize=0,
        min_area=0,
    )
    mask = run_ablation_pipeline(bgr, cfg)
    assert _compute_iou(mask, gt) > 0.95


@pytest.mark.parametrize("channel", COLOR_CHANNELS)
def test_color_channels_on_2d_grayscale_fallback_and_strict(channel: str) -> None:
    gray, _ = _make_synthetic_defect_scene(height=48, width=48, uneven_lighting=True, as_bgr=False)
    neutral_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    fallback_out = extract_color_channel(gray, channel, grayscale_policy="fallback")
    assert fallback_out.dtype == np.uint8
    assert fallback_out.shape == gray.shape

    if channel in ("gray", "hsv_v", "lab_l"):
        bgr_out = extract_color_channel(neutral_bgr, channel)
        if channel == "gray":
            assert np.array_equal(fallback_out, gray)
        else:
            assert np.max(np.abs(fallback_out.astype(int) - bgr_out.astype(int))) <= 1

    if channel == "gray":
        strict_out = extract_color_channel(gray, channel, grayscale_policy="strict")
        assert np.array_equal(strict_out, gray)
    else:
        with pytest.raises(ValueError, match="requires a 3-channel BGR image"):
            extract_color_channel(gray, channel, grayscale_policy="strict")


# ---------------------------------------------------------------------------
# 2. Illumination & contrast stage (Chapters 2 & 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ILLUMINATION_METHODS)
def test_illumination_methods_flatten_shading_and_handle_constant_images(method: str) -> None:
    gray, gt = _make_synthetic_defect_scene(
        height=128, width=128, polarity="dark", uneven_lighting=True, noise_std=1.5
    )
    cfg = AblationConfig(illumination=method)
    out = normalize_illumination(gray, cfg)
    assert out.dtype == np.uint8
    assert out.shape == gray.shape

    bg_mask = gt == 0
    if method in ("division_flatfield", "tophat_blackhat", "homomorphic_fft"):
        raw_bg_std = float(np.std(gray[bg_mask]))
        norm_bg_std = float(np.std(out[bg_mask]))
        assert norm_bg_std < 0.4 * raw_bg_std
        # Defect contrast remains darker than surrounding normalized background.
        assert float(out[gt > 0].mean()) + 15.0 < float(out[bg_mask].mean())

    for const_val in (0, 128, 255):
        flat = np.full((32, 32), const_val, dtype=np.uint8)
        flat_out = normalize_illumination(flat, cfg)
        assert flat_out.dtype == np.uint8
        assert flat_out.shape == flat.shape
        assert int(flat_out.max()) == int(flat_out.min())


def test_homomorphic_fft_handles_minimum_odd_dimensions() -> None:
    rng = np.random.default_rng(7)
    tiny = rng.integers(30, 220, size=(3, 5), dtype=np.uint8)
    cfg = AblationConfig(illumination="homomorphic_fft")
    out = normalize_illumination(tiny, cfg)
    assert out.dtype == np.uint8
    assert out.shape == (3, 5)


# ---------------------------------------------------------------------------
# 3. Denoise stage (Chapter 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", DENOISE_METHODS)
def test_denoise_methods_reduce_noise_and_preserve_shapes(method: str) -> None:
    rng = np.random.default_rng(11)
    clean_step = np.full((64, 64), 90, dtype=np.uint8)
    clean_step[:, 32:] = 190
    noisy = np.clip(
        clean_step.astype(np.float32) + rng.normal(0.0, 12.0, size=clean_step.shape), 0, 255
    ).astype(np.uint8)

    cfg = AblationConfig(denoise=method, denoise_ksize=5)
    out = apply_denoise(noisy, cfg)
    assert out.dtype == np.uint8
    assert out.shape == noisy.shape

    if method == "none":
        assert np.array_equal(out, noisy)
    else:
        raw_flat_std = float(np.std(noisy[:, :24]))
        filt_flat_std = float(np.std(out[:, :24]))
        assert filt_flat_std < 0.65 * raw_flat_std


def test_median_suppresses_salt_pepper_and_bilateral_preserves_edges() -> None:
    rng = np.random.default_rng(19)
    step = np.full((64, 64), 60, dtype=np.uint8)
    step[:, 32:] = 200

    # Impulse (salt & pepper) noise -> median must restore cleanly.
    impulse = step.copy()
    mask_salt = rng.random(step.shape) < 0.04
    mask_pepper = rng.random(step.shape) < 0.04
    impulse[mask_salt] = 255
    impulse[mask_pepper] = 0

    med_out = apply_denoise(impulse, AblationConfig(denoise="median", denoise_ksize=5))
    gauss_out = apply_denoise(impulse, AblationConfig(denoise="gaussian", denoise_ksize=5))
    med_mae = float(np.mean(np.abs(med_out.astype(np.float32) - step.astype(np.float32))))
    gauss_mae = float(np.mean(np.abs(gauss_out.astype(np.float32) - step.astype(np.float32))))
    assert med_mae < gauss_mae * 0.5

    # Clean step edge -> bilateral keeps sharper gradient at x=31..32 than Gaussian.
    gauss_edge = apply_denoise(step, AblationConfig(denoise="gaussian", denoise_ksize=7, gaussian_sigma=2.5))
    bilateral_edge = apply_denoise(
        step,
        AblationConfig(
            denoise="bilateral",
            denoise_ksize=7,
            bilateral_sigma_color=20.0,
            bilateral_sigma_space=5.0,
        ),
    )
    gauss_jump = float(gauss_edge[:, 32].mean() - gauss_edge[:, 31].mean())
    bilateral_jump = float(bilateral_edge[:, 32].mean() - bilateral_edge[:, 31].mean())
    assert bilateral_jump > gauss_jump + 40.0

    identity_out = apply_denoise(impulse, AblationConfig(denoise="gaussian", denoise_ksize=1))
    assert np.array_equal(identity_out, impulse)


# ---------------------------------------------------------------------------
# 4. Segmentation stage (Chapter 5) & Polarities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seg_method", SEGMENTATION_METHODS)
@pytest.mark.parametrize("polarity", POLARITY_MODES)
def test_segmentation_methods_return_zero_mask_on_uniform_images(
    seg_method: str, polarity: str
) -> None:
    for level in (0, 127, 255):
        flat = np.full((48, 48), level, dtype=np.uint8)
        cfg = AblationConfig(segmentation=seg_method, polarity=polarity)
        mask = segment_defects(flat, cfg)
        _assert_valid_binary_mask(mask, flat.shape)
        assert int(np.count_nonzero(mask)) == 0


@pytest.mark.parametrize("polarity", ("dark", "bright"))
@pytest.mark.parametrize(
    "seg_method",
    ("otsu", "adaptive_mean", "adaptive_gaussian", "zscore_local", "canny_closed"),
)
def test_segmentation_methods_localize_defects_under_uneven_lighting(
    seg_method: str, polarity: str
) -> None:
    gray, gt = _make_synthetic_defect_scene(
        height=128, width=128, polarity=polarity, uneven_lighting=True, noise_std=1.5, seed=99
    )
    cfg = AblationConfig(
        color_channel="gray",
        illumination="division_flatfield",
        denoise="gaussian",
        denoise_ksize=3,
        segmentation=seg_method,
        polarity=polarity,
        open_ksize=3,
        close_ksize=5,
        min_area=16,
    )
    mask = run_ablation_pipeline(gray, cfg)
    _assert_valid_binary_mask(mask, gray.shape)
    assert _compute_iou(mask, gt) > 0.75


def test_zscore_local_both_polarity_detects_dark_and_bright_defects_simultaneously() -> None:
    rng = np.random.default_rng(101)
    yy, xx = np.mgrid[0:128, 0:128]
    illum = 75.0 + 130.0 * (0.5 * xx / 128.0 + 0.5 * yy / 128.0)
    gt_dark = np.zeros((128, 128), dtype=np.uint8)
    gt_bright = np.zeros((128, 128), dtype=np.uint8)
    cv2.circle(gt_dark, (38, 42), 8, 255, -1)
    cv2.circle(gt_bright, (90, 86), 8, 255, -1)
    gt_both = cv2.bitwise_or(gt_dark, gt_bright)

    scale = np.ones((128, 128), dtype=np.float64)
    scale[gt_dark > 0] = 0.40
    scale[gt_bright > 0] = 1.60
    img = np.clip(np.rint(illum * scale + rng.normal(0.0, 2.0, (128, 128))), 0, 255).astype(np.uint8)

    mask = run_ablation_pipeline(img, "baseline_flatfield_zscore")
    assert _compute_iou(mask, gt_both) > 0.80


def test_canny_max_fill_ratio_prevents_full_frame_flood_fill() -> None:
    # Large frame-spanning square outline covers > 70% of image area -> should stay outline only.
    img = np.full((64, 64), 40, dtype=np.uint8)
    cv2.rectangle(img, (4, 4), (59, 59), 220, thickness=2)
    cfg = AblationConfig(
        illumination="none",
        denoise="none",
        segmentation="canny_closed",
        canny_close_ksize=3,
        canny_fill_contours=True,
        canny_max_fill_ratio=0.4,
        open_ksize=0,
        close_ksize=0,
        min_area=0,
    )
    mask = run_ablation_pipeline(img, cfg)
    # Center interior must remain unfilled because contour area exceeds max_fill_ratio.
    assert mask[32, 32] == 0


# ---------------------------------------------------------------------------
# 5. Morphology, connected-component filtering & kernel safeguards (Chapter 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_name", MORPH_SHAPES)
def test_morphology_shapes_and_disable_zero_kernels(shape_name: str) -> None:
    raw = np.zeros((48, 48), dtype=np.uint8)
    cv2.rectangle(raw, (14, 14), (34, 34), 255, -1)
    raw[24, 24] = 0  # single-pixel pinhole closed by closing
    raw[3, 3] = 255  # 1px isolated speckle opened away

    cfg = AblationConfig(morph_shape=shape_name, open_ksize=3, close_ksize=3, min_area=0)
    refined = refine_mask_morphology(raw, cfg)
    _assert_valid_binary_mask(refined, raw.shape)
    assert refined[3, 3] == 0
    assert refined[24, 24] == 255

    disabled = refine_mask_morphology(
        raw, AblationConfig(morph_shape=shape_name, open_ksize=0, close_ksize=0, min_area=0)
    )
    assert np.array_equal(disabled, raw)


def test_connected_component_min_area_filters_small_blobs() -> None:
    raw = np.zeros((64, 64), dtype=np.uint8)
    raw[5:8, 5:8] = 255  # area 9 < min_area=20 -> removed
    raw[20:24, 20:24] = 255  # area 16 < min_area=20 -> removed
    raw[40:50, 40:50] = 255  # area 100 >= min_area=20 -> kept

    cfg = AblationConfig(open_ksize=0, close_ksize=0, min_area=20)
    refined = refine_mask_morphology(raw, cfg)
    assert int(np.count_nonzero(refined[:30, :30])) == 0
    assert int(np.count_nonzero(refined[40:50, 40:50])) == 100


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"open_ksize": 13, "close_ksize": 0},
        {"open_ksize": 0, "close_ksize": 15},
        {"segmentation": "adaptive_gaussian", "block_size": 15},
        {"segmentation": "adaptive_mean", "block_size": 15},
        {"segmentation": "zscore_local", "zscore_ksize": 15},
        {"illumination": "tophat_blackhat", "tophat_ksize": 15},
        {"denoise": "gaussian", "denoise_ksize": 15},
        {"segmentation": "canny_closed", "canny_close_ksize": 15},
    ],
)
def test_kernel_upper_bound_safeguard_strict_vs_clamped(bad_kwargs: dict[str, object]) -> None:
    small_img, _ = _make_synthetic_defect_scene(height=12, width=14, uneven_lighting=False)

    strict_cfg = AblationConfig(
        illumination="none",
        denoise="none",
        segmentation="otsu",
        open_ksize=3,
        close_ksize=3,
        min_area=0,
        clamp_kernels=False,
    ).with_overrides(**bad_kwargs)

    with pytest.raises(ValueError, match="cannot exceed the image's shorter side"):
        run_ablation_pipeline(small_img, strict_cfg)

    clamped_cfg = strict_cfg.with_overrides(clamp_kernels=True)
    mask = run_ablation_pipeline(small_img, clamped_cfg)
    _assert_valid_binary_mask(mask, small_img.shape)


def test_inactive_oversized_parameters_do_not_trigger_safeguard() -> None:
    small_img, _ = _make_synthetic_defect_scene(height=15, width=15, uneven_lighting=False)
    # block_size=31 and tophat_ksize=21 are inactive when using otsu + none illumination.
    cfg = AblationConfig(
        illumination="none",
        denoise="none",
        segmentation="otsu",
        block_size=31,
        zscore_ksize=31,
        tophat_ksize=21,
        open_ksize=0,
        close_ksize=0,
        clamp_kernels=False,
    )
    mask = run_ablation_pipeline(small_img, cfg)
    _assert_valid_binary_mask(mask, small_img.shape)


# ---------------------------------------------------------------------------
# 6. Presets, pipeline orchestration & API helpers
# ---------------------------------------------------------------------------


def test_preset_configs_keys_and_chapter_map() -> None:
    assert set(PRESET_ABLATION_CONFIGS.keys()) == EXPECTED_PRESETS
    assert len(CHAPTER_STAGE_MAP) == 6
    for preset_name in EXPECTED_PRESETS:
        cfg = get_preset_config(preset_name)
        assert isinstance(cfg, AblationConfig)
        assert isinstance(cfg.to_dict(), dict)


@pytest.mark.parametrize("preset_name", sorted(EXPECTED_PRESETS))
@pytest.mark.parametrize("as_bgr", [False, True])
def test_all_presets_run_on_2d_gray_and_3d_bgr(preset_name: str, as_bgr: bool) -> None:
    img, gt = _make_synthetic_defect_scene(
        height=128, width=128, polarity="dark", uneven_lighting=True, noise_std=2.0, as_bgr=as_bgr
    )
    mask = run_ablation_pipeline(img, preset_name)
    _assert_valid_binary_mask(mask, (128, 128))

    # Illumination-normalized presets should strongly outperform raw_otsu on strong shading ramp.
    if preset_name in {
        "clahe_adaptive_gaussian",
        "baseline_flatfield_zscore",
        "homomorphic_fft_zscore",
        "lab_bilateral_tophat",
        "canny_morphology",
    }:
        assert _compute_iou(mask, gt) > 0.70


def test_raw_otsu_works_on_uniform_lighting_but_degrades_on_strong_ramp() -> None:
    uniform_img, uniform_gt = _make_synthetic_defect_scene(
        height=128, width=128, polarity="dark", uneven_lighting=False, noise_std=2.0, seed=55
    )
    ramp_img, ramp_gt = _make_synthetic_defect_scene(
        height=128, width=128, polarity="dark", uneven_lighting=True, noise_std=2.0, seed=55
    )

    raw_uniform_iou = _compute_iou(run_ablation_pipeline(uniform_img, "raw_otsu"), uniform_gt)
    raw_ramp_iou = _compute_iou(run_ablation_pipeline(ramp_img, "raw_otsu"), ramp_gt)
    norm_ramp_iou = _compute_iou(
        run_ablation_pipeline(ramp_img, "baseline_flatfield_zscore"), ramp_gt
    )

    assert raw_uniform_iou > 0.85
    assert raw_ramp_iou < 0.30
    assert norm_ramp_iou > 0.80


@pytest.mark.parametrize("preset_name", sorted(EXPECTED_PRESETS))
@pytest.mark.parametrize("as_bgr", [False, True])
def test_all_presets_handle_small_images_safely(preset_name: str, as_bgr: bool) -> None:
    img, _ = _make_synthetic_defect_scene(
        height=11, width=13, polarity="dark", uneven_lighting=False, as_bgr=as_bgr
    )
    mask = run_ablation_pipeline(img, preset_name)
    _assert_valid_binary_mask(mask, (11, 13))


def test_pipeline_supports_dict_none_polarity_override_and_intermediates() -> None:
    gray_bright, gt = _make_synthetic_defect_scene(
        height=96, width=96, polarity="bright", uneven_lighting=True, as_bgr=False
    )

    default_mask = run_ablation_pipeline(gray_bright)
    _assert_valid_binary_mask(default_mask, (96, 96))

    dict_mask = run_ablation_pipeline(
        gray_bright,
        {
            "illumination": "division_flatfield",
            "denoise_ksize": 3,
            "segmentation": "zscore_local",
            "open_ksize": 3,
        },
        polarity="bright",
    )
    assert _compute_iou(dict_mask, gt) > 0.75

    result = run_ablation_with_intermediates(
        gray_bright,
        "baseline_flatfield_zscore",
        polarity="bright",
    )
    assert isinstance(result, AblationResult)
    assert result.config.polarity == "bright"
    assert result.channel_image.shape == (96, 96)
    assert result.illumination_image.shape == (96, 96)
    assert result.denoised_image.shape == (96, 96)
    _assert_valid_binary_mask(result.raw_mask, (96, 96))
    _assert_valid_binary_mask(result.mask, (96, 96))
    assert np.array_equal(result.mask, dict_mask)


# ---------------------------------------------------------------------------
# 7. Input & config validation
# ---------------------------------------------------------------------------


def test_supported_numeric_image_dtypes_convert_cleanly() -> None:
    gray_u8, gt = _make_synthetic_defect_scene(height=64, width=64, uneven_lighting=False)
    gray_u16 = (gray_u8.astype(np.uint16)) * 257
    gray_f01 = gray_u8.astype(np.float32) / 255.0
    gray_f255 = gray_u8.astype(np.float64)

    m_u8 = run_ablation_pipeline(gray_u8, "baseline_flatfield_zscore")
    m_u16 = run_ablation_pipeline(gray_u16, "baseline_flatfield_zscore")
    m_f01 = run_ablation_pipeline(gray_f01, "baseline_flatfield_zscore")
    m_f255 = run_ablation_pipeline(gray_f255, "baseline_flatfield_zscore")

    assert np.array_equal(m_u8, m_u16)
    assert np.array_equal(m_u8, m_f01)
    assert np.array_equal(m_u8, m_f255)
    assert _compute_iou(m_u8, gt) > 0.75


@pytest.mark.parametrize(
    "bad_input, exc_type",
    [
        (None, TypeError),
        ([[1, 2, 3], [4, 5, 6]], TypeError),
        (np.array([], dtype=np.uint8), ValueError),
        (np.zeros((16,), dtype=np.uint8), ValueError),
        (np.zeros((1, 16, 16, 3), dtype=np.uint8), ValueError),
        (np.zeros((16, 16, 1), dtype=np.uint8), ValueError),
        (np.zeros((16, 16, 4), dtype=np.uint8), ValueError),
        (np.zeros((2, 10), dtype=np.uint8), ValueError),
        (np.zeros((10, 2, 3), dtype=np.uint8), ValueError),
        (np.zeros((16, 16), dtype=bool), ValueError),
        (np.zeros((16, 16), dtype=np.int32), ValueError),
        (np.zeros((16, 16), dtype=np.complex64), ValueError),
        (np.full((16, 16), np.nan, dtype=np.float32), ValueError),
        (np.full((16, 16), np.inf, dtype=np.float32), ValueError),
        (np.full((16, 16), -0.1, dtype=np.float32), ValueError),
        (np.full((16, 16), 255.1, dtype=np.float32), ValueError),
    ],
)
def test_invalid_image_inputs_raise_explicit_errors(
    bad_input: object, exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        run_ablation_pipeline(bad_input)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"color_channel": "rgb"},
        {"illumination": "retinex"},
        {"denoise": "nlm"},
        {"segmentation": "kmeans"},
        {"morph_shape": "diamond"},
        {"polarity": "auto"},
        {"grayscale_color_policy": "ignore"},
        {"open_ksize": 2},
        {"open_ksize": -1},
        {"open_ksize": True},
        {"close_ksize": 4},
        {"close_ksize": False},
        {"min_area": -1},
        {"min_area": True},
        {"denoise_ksize": 0},
        {"denoise_ksize": 4},
        {"block_size": 1},
        {"block_size": 10},
        {"zscore_ksize": 1},
        {"zscore_ksize": 8},
        {"tophat_ksize": 1},
        {"tophat_ksize": 6},
        {"canny_close_ksize": 1},
        {"canny_close_ksize": 4},
        {"clahe_clip_limit": 0.0},
        {"clahe_clip_limit": float("nan")},
        {"clahe_tile_grid_size": (0, 8)},
        {"clahe_tile_grid_size": (8,)},
        {"flatfield_sigma_ratio": -1.0},
        {"homomorphic_gamma_low": -0.1},
        {"homomorphic_gamma_high": 0.2, "homomorphic_gamma_low": 0.5},
        {"zscore_thresh": 0.0},
        {"zscore_min_std": float("inf")},
        {"adaptive_offset": float("nan")},
        {"canny_low": -5.0},
        {"canny_low": 100.0, "canny_high": 80.0},
        {"canny_fill_contours": 1},
        {"canny_max_fill_ratio": 0.0},
        {"canny_max_fill_ratio": 1.2},
        {"clamp_kernels": "yes"},
    ],
)
def test_invalid_config_parameters_raise_value_error(bad_kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AblationConfig(**bad_kwargs)  # type: ignore[arg-type]


def test_invalid_preset_or_config_type_raises() -> None:
    gray, _ = _make_synthetic_defect_scene(height=32, width=32, uneven_lighting=False)
    with pytest.raises(ValueError, match="unknown preset"):
        get_preset_config("missing_preset")
    with pytest.raises(ValueError, match="unknown preset"):
        run_ablation_pipeline(gray, "missing_preset")
    with pytest.raises(TypeError, match="config must be"):
        run_ablation_pipeline(gray, 123)  # type: ignore[arg-type]


def test_backward_compatible_dinameo_ablation_shim() -> None:
    import dinameo.ablation as legacy_ablation

    assert legacy_ablation.AblationConfig is AblationConfig
    assert legacy_ablation.PRESET_ABLATION_CONFIGS == PRESET_ABLATION_CONFIGS
    assert legacy_ablation.run_ablation_pipeline is run_ablation_pipeline
