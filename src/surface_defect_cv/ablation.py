"""Modular 6-chapter classical image processing pipeline and ablation presets.

This module decomposes classical surface-defect segmentation into five
independently configurable stages mapped across six digital image processing
chapters (color spaces, spatial/intensity illumination transforms, frequency-
domain filtering, spatial denoising, segmentation/edges, and mathematical
morphology with connected-component filtering). No AI/ML models are used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import math
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np


COLOR_CHANNELS: tuple[str, ...] = ("gray", "hsv_v", "hsv_s", "lab_l")
ILLUMINATION_METHODS: tuple[str, ...] = (
    "none",
    "hist_eq",
    "clahe",
    "division_flatfield",
    "tophat_blackhat",
    "homomorphic_fft",
)
DENOISE_METHODS: tuple[str, ...] = ("none", "gaussian", "median", "bilateral")
SEGMENTATION_METHODS: tuple[str, ...] = (
    "otsu",
    "adaptive_mean",
    "adaptive_gaussian",
    "zscore_local",
    "canny_closed",
)
MORPH_SHAPES: tuple[str, ...] = ("ellipse", "rect", "cross")
POLARITY_MODES: tuple[str, ...] = ("dark", "bright", "both")
GRAYSCALE_COLOR_POLICIES: tuple[str, ...] = ("fallback", "strict")

CHAPTER_STAGE_MAP: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "chapter_1_color_spaces": MappingProxyType(
            {
                "stage": "color_channel",
                "methods": COLOR_CHANNELS,
                "description": "Grayscale and perceptual/chromatic channels (HSV, CIELAB).",
            }
        ),
        "chapter_2_intensity_and_shading": MappingProxyType(
            {
                "stage": "illumination",
                "methods": (
                    "none",
                    "hist_eq",
                    "clahe",
                    "division_flatfield",
                    "tophat_blackhat",
                ),
                "description": "Histogram equalization, CLAHE, flat-field division, morphological shading removal.",
            }
        ),
        "chapter_3_frequency_domain": MappingProxyType(
            {
                "stage": "illumination",
                "methods": ("homomorphic_fft",),
                "description": "Log-domain radial Gaussian high-frequency emphasis via 2D FFT.",
            }
        ),
        "chapter_4_spatial_denoising": MappingProxyType(
            {
                "stage": "denoise",
                "methods": DENOISE_METHODS,
                "description": "Linear Gaussian smoothing, impulse-robust median, edge-preserving bilateral filtering.",
            }
        ),
        "chapter_5_segmentation_and_edges": MappingProxyType(
            {
                "stage": "segmentation",
                "methods": SEGMENTATION_METHODS,
                "description": "Global Otsu, adaptive mean/Gaussian, local MAD Z-score, closed Canny contours.",
            }
        ),
        "chapter_6_morphology_and_components": MappingProxyType(
            {
                "stage": "morphology",
                "methods": MORPH_SHAPES,
                "description": "Opening, closing, and 8-connected-component area filtering.",
            }
        ),
    }
)

_MORPH_SHAPE_MAP: dict[str, int] = {
    "ellipse": cv2.MORPH_ELLIPSE,
    "rect": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
}


def _require_choice(value: str, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(allowed)
        raise ValueError(f"{name} must be one of ({choices}); got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {parsed}")
    return parsed


def _require_odd_int(
    value: Any,
    name: str,
    *,
    minimum: int = 1,
    allow_zero: bool = False,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer; got {value!r}")
    parsed = int(value)
    if allow_zero and parsed == 0:
        return 0
    if parsed < minimum or parsed % 2 == 0:
        qualifier = "0 or an odd integer" if allow_zero else "an odd integer"
        raise ValueError(f"{name} must be {qualifier} >= {minimum}; got {parsed}")
    return parsed


def _require_finite_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite real number; got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {parsed}")
    if exclusive_minimum is not None and parsed <= exclusive_minimum:
        raise ValueError(f"{name} must be > {exclusive_minimum}; got {parsed}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be <= {maximum}; got {parsed}")
    return parsed


def _normalize_tile_grid(value: Any, name: str = "clahe_tile_grid_size") -> tuple[int, int]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element sequence of integers >= 1; got {value!r}")
    tx = _require_int(value[0], f"{name}[0]", minimum=1)
    ty = _require_int(value[1], f"{name}[1]", minimum=1)
    return (tx, ty)


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for one classical defect-segmentation ablation run."""

    # Stage 1: Color space (Chapter 1)
    color_channel: str = "gray"

    # Stage 2: Illumination normalization & contrast (Chapters 2 & 3)
    illumination: str = "division_flatfield"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    flatfield_sigma_ratio: float = 8.0
    tophat_ksize: int = 21
    tophat_gain: float = 1.2
    homomorphic_gamma_low: float = 0.2
    homomorphic_gamma_high: float = 1.2
    homomorphic_cutoff_ratio: float = 0.012
    homomorphic_sharpness: float = 1.0

    # Stage 3: Spatial denoising (Chapter 4)
    denoise: str = "gaussian"
    denoise_ksize: int = 5
    gaussian_sigma: float = 0.0
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0

    # Stage 4: Segmentation & edges (Chapter 5)
    segmentation: str = "zscore_local"
    polarity: str = "dark"
    block_size: int = 31
    adaptive_offset: float = 7.0
    zscore_ksize: int = 31
    zscore_thresh: float = 3.2
    zscore_min_std: float = 5.0
    canny_low: float = 40.0
    canny_high: float = 110.0
    canny_close_ksize: int = 7
    canny_fill_contours: bool = True
    canny_max_fill_ratio: float = 0.5

    # Stage 5: Morphology & connected components (Chapter 6)
    morph_shape: str = "ellipse"
    open_ksize: int = 3
    close_ksize: int = 5
    min_area: int = 16

    # Input & size safeguard policies
    grayscale_color_policy: str = "fallback"
    clamp_kernels: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "color_channel", _require_choice(self.color_channel, COLOR_CHANNELS, "color_channel")
        )
        object.__setattr__(
            self, "illumination", _require_choice(self.illumination, ILLUMINATION_METHODS, "illumination")
        )
        object.__setattr__(
            self, "denoise", _require_choice(self.denoise, DENOISE_METHODS, "denoise")
        )
        object.__setattr__(
            self, "segmentation", _require_choice(self.segmentation, SEGMENTATION_METHODS, "segmentation")
        )
        object.__setattr__(
            self, "morph_shape", _require_choice(self.morph_shape, MORPH_SHAPES, "morph_shape")
        )
        object.__setattr__(
            self, "polarity", _require_choice(self.polarity, POLARITY_MODES, "polarity")
        )
        object.__setattr__(
            self,
            "grayscale_color_policy",
            _require_choice(
                self.grayscale_color_policy,
                GRAYSCALE_COLOR_POLICIES,
                "grayscale_color_policy",
            ),
        )

        object.__setattr__(
            self, "clahe_clip_limit", _require_finite_float(self.clahe_clip_limit, "clahe_clip_limit", exclusive_minimum=0.0)
        )
        object.__setattr__(
            self, "clahe_tile_grid_size", _normalize_tile_grid(self.clahe_tile_grid_size)
        )
        object.__setattr__(
            self,
            "flatfield_sigma_ratio",
            _require_finite_float(self.flatfield_sigma_ratio, "flatfield_sigma_ratio", exclusive_minimum=0.0),
        )
        object.__setattr__(
            self, "tophat_ksize", _require_odd_int(self.tophat_ksize, "tophat_ksize", minimum=3)
        )
        object.__setattr__(
            self, "tophat_gain", _require_finite_float(self.tophat_gain, "tophat_gain", exclusive_minimum=0.0)
        )
        gamma_low = _require_finite_float(self.homomorphic_gamma_low, "homomorphic_gamma_low", minimum=0.0)
        gamma_high = _require_finite_float(self.homomorphic_gamma_high, "homomorphic_gamma_high", exclusive_minimum=0.0)
        if gamma_high <= gamma_low:
            raise ValueError(
                f"homomorphic_gamma_high ({gamma_high}) must exceed homomorphic_gamma_low ({gamma_low})"
            )
        object.__setattr__(self, "homomorphic_gamma_low", gamma_low)
        object.__setattr__(self, "homomorphic_gamma_high", gamma_high)
        object.__setattr__(
            self,
            "homomorphic_cutoff_ratio",
            _require_finite_float(self.homomorphic_cutoff_ratio, "homomorphic_cutoff_ratio", exclusive_minimum=0.0),
        )
        object.__setattr__(
            self,
            "homomorphic_sharpness",
            _require_finite_float(self.homomorphic_sharpness, "homomorphic_sharpness", exclusive_minimum=0.0),
        )

        object.__setattr__(
            self, "denoise_ksize", _require_odd_int(self.denoise_ksize, "denoise_ksize", minimum=1)
        )
        object.__setattr__(
            self, "gaussian_sigma", _require_finite_float(self.gaussian_sigma, "gaussian_sigma", minimum=0.0)
        )
        object.__setattr__(
            self,
            "bilateral_sigma_color",
            _require_finite_float(self.bilateral_sigma_color, "bilateral_sigma_color", exclusive_minimum=0.0),
        )
        object.__setattr__(
            self,
            "bilateral_sigma_space",
            _require_finite_float(self.bilateral_sigma_space, "bilateral_sigma_space", exclusive_minimum=0.0),
        )

        object.__setattr__(
            self, "block_size", _require_odd_int(self.block_size, "block_size", minimum=3)
        )
        object.__setattr__(
            self, "adaptive_offset", _require_finite_float(self.adaptive_offset, "adaptive_offset")
        )
        object.__setattr__(
            self, "zscore_ksize", _require_odd_int(self.zscore_ksize, "zscore_ksize", minimum=3)
        )
        object.__setattr__(
            self, "zscore_thresh", _require_finite_float(self.zscore_thresh, "zscore_thresh", exclusive_minimum=0.0)
        )
        object.__setattr__(
            self, "zscore_min_std", _require_finite_float(self.zscore_min_std, "zscore_min_std", exclusive_minimum=0.0)
        )

        canny_low = _require_finite_float(self.canny_low, "canny_low", minimum=0.0)
        canny_high = _require_finite_float(self.canny_high, "canny_high", exclusive_minimum=0.0)
        if canny_high <= canny_low:
            raise ValueError(f"canny_high ({canny_high}) must exceed canny_low ({canny_low})")
        object.__setattr__(self, "canny_low", canny_low)
        object.__setattr__(self, "canny_high", canny_high)
        object.__setattr__(
            self, "canny_close_ksize", _require_odd_int(self.canny_close_ksize, "canny_close_ksize", minimum=3)
        )
        object.__setattr__(
            self, "canny_fill_contours", _require_bool(self.canny_fill_contours, "canny_fill_contours")
        )
        object.__setattr__(
            self,
            "canny_max_fill_ratio",
            _require_finite_float(
                self.canny_max_fill_ratio,
                "canny_max_fill_ratio",
                exclusive_minimum=0.0,
                maximum=1.0,
            ),
        )

        object.__setattr__(
            self, "open_ksize", _require_odd_int(self.open_ksize, "open_ksize", minimum=1, allow_zero=True)
        )
        object.__setattr__(
            self, "close_ksize", _require_odd_int(self.close_ksize, "close_ksize", minimum=1, allow_zero=True)
        )
        object.__setattr__(self, "min_area", _require_int(self.min_area, "min_area", minimum=0))
        object.__setattr__(self, "clamp_kernels", _require_bool(self.clamp_kernels, "clamp_kernels"))

    def with_overrides(self, **changes: Any) -> AblationConfig:
        """Return a validated copy of this configuration with selected fields replaced."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this configuration to a plain Python dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AblationResult:
    """Final binary mask plus intermediate stage outputs for inspection and reporting."""

    mask: np.ndarray
    channel_image: np.ndarray
    illumination_image: np.ndarray
    denoised_image: np.ndarray
    raw_mask: np.ndarray
    config: AblationConfig


def _validate_and_prepare_image(image: np.ndarray) -> np.ndarray:
    """Validate an image array (2D gray or 3D BGR) and normalize it to uint8."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray; got {type(image).__name__}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D (H, W) or 3D (H, W, 3); got ndim={image.ndim}")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(f"3D image must have 3 BGR channels; got shape={image.shape}")

    height, width = image.shape[:2]
    if min(height, width) < 3:
        raise ValueError(f"image dimensions must be at least 3x3; got shape={image.shape[:2]}")

    dtype = image.dtype
    if dtype == np.uint8:
        return np.ascontiguousarray(image)
    if dtype == np.uint16:
        scaled = np.rint(image.astype(np.float32) / 257.0)
        return np.ascontiguousarray(np.clip(scaled, 0, 255).astype(np.uint8))
    if np.issubdtype(dtype, np.floating):
        if not bool(np.all(np.isfinite(image))):
            raise ValueError("floating-point image must contain only finite values")
        min_val = float(np.min(image))
        max_val = float(np.max(image))
        if min_val < 0.0 or max_val > 255.0:
            raise ValueError(
                f"floating-point image values must lie in [0, 1] or [0, 255]; got [{min_val}, {max_val}]"
            )
        scaled = image * 255.0 if max_val <= 1.0 else image
        return np.ascontiguousarray(np.clip(np.rint(scaled), 0, 255).astype(np.uint8))

    raise ValueError(f"unsupported image dtype {dtype}; expected uint8, uint16, or float in [0, 1]/[0, 255]")


def _validate_2d_channel(channel: np.ndarray, *, name: str = "channel") -> np.ndarray:
    """Validate a single-channel 2D image or binary mask passed to an individual stage."""
    if not isinstance(channel, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray; got {type(channel).__name__}")
    if channel.size == 0 or channel.ndim != 2:
        raise ValueError(f"{name} must be a non-empty 2D array; got shape={channel.shape}")
    if min(channel.shape) < 3:
        raise ValueError(f"{name} dimensions must be at least 3x3; got shape={channel.shape}")
    if channel.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8; got {channel.dtype}")
    return np.ascontiguousarray(channel)


def _resolve_odd_ksize(
    ksize: int,
    shorter_side: int,
    *,
    name: str,
    min_ksize: int,
    clamp_kernels: bool,
) -> int:
    """Enforce or clamp an active odd kernel size against the image's shorter side."""
    if ksize <= shorter_side:
        return ksize
    if not clamp_kernels:
        raise ValueError(
            f"{name} ({ksize}) cannot exceed the image's shorter side ({shorter_side})"
        )
    clamped = shorter_side if shorter_side % 2 == 1 else shorter_side - 1
    if clamped < min_ksize:
        raise ValueError(
            f"image shorter side ({shorter_side}) is too small for {name} >= {min_ksize}"
        )
    return clamped


def extract_color_channel(
    image: np.ndarray,
    color_channel: str = "gray",
    *,
    grayscale_policy: str = "fallback",
) -> np.ndarray:
    """Stage 1 (Chapter 1): extract a single uint8 channel from 2D gray or 3D BGR input."""
    prepared = _validate_and_prepare_image(image)
    channel_mode = _require_choice(color_channel, COLOR_CHANNELS, "color_channel")
    policy = _require_choice(grayscale_policy, GRAYSCALE_COLOR_POLICIES, "grayscale_color_policy")

    if prepared.ndim == 2:
        if policy == "strict" and channel_mode != "gray":
            raise ValueError(
                f"color_channel={channel_mode!r} requires a 3-channel BGR image when grayscale_color_policy='strict'"
            )
        if channel_mode == "lab_l":
            bgr = cv2.cvtColor(prepared, cv2.COLOR_GRAY2BGR)
            return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0])
        return prepared.copy()

    if channel_mode == "gray":
        return np.ascontiguousarray(cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY))
    if channel_mode == "hsv_v":
        return np.ascontiguousarray(cv2.cvtColor(prepared, cv2.COLOR_BGR2HSV)[:, :, 2])
    if channel_mode == "hsv_s":
        return np.ascontiguousarray(cv2.cvtColor(prepared, cv2.COLOR_BGR2HSV)[:, :, 1])
    return np.ascontiguousarray(cv2.cvtColor(prepared, cv2.COLOR_BGR2LAB)[:, :, 0])


def normalize_illumination(channel: np.ndarray, config: AblationConfig) -> np.ndarray:
    """Stage 2 (Chapters 2 & 3): normalize uneven lighting and enhance local defect contrast."""
    src = _validate_2d_channel(channel, name="channel")
    height, width = src.shape
    shorter_side = min(height, width)
    method = config.illumination

    is_constant = int(src.max()) == int(src.min())
    if method == "none":
        return src.copy()

    if is_constant:
        if method == "division_flatfield":
            fill_val = 0 if int(src.max()) == 0 else 127
            return np.full(src.shape, fill_val, dtype=np.uint8)
        if method == "tophat_blackhat":
            return np.full(src.shape, 127, dtype=np.uint8)
        return src.copy()

    if method == "hist_eq":
        return np.ascontiguousarray(cv2.equalizeHist(src))

    if method == "clahe":
        tx, ty = config.clahe_tile_grid_size
        tile_grid = (max(1, min(tx, width)), max(1, min(ty, height)))
        clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=tile_grid)
        return np.ascontiguousarray(clahe.apply(src))

    if method == "division_flatfield":
        sigma = max(3.0, shorter_side / config.flatfield_sigma_ratio)
        background = cv2.GaussianBlur(src.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
        safe_background = np.maximum(background, 1.0)
        normalized = src.astype(np.float32) / safe_background * 127.0
        return np.clip(np.rint(normalized), 0, 255).astype(np.uint8)

    if method == "tophat_blackhat":
        ksize = _resolve_odd_ksize(
            config.tophat_ksize,
            shorter_side,
            name="tophat_ksize",
            min_ksize=3,
            clamp_kernels=config.clamp_kernels,
        )
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        tophat = cv2.morphologyEx(
            src, cv2.MORPH_TOPHAT, se, borderType=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
        blackhat = cv2.morphologyEx(
            src, cv2.MORPH_BLACKHAT, se, borderType=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
        balanced = 127.0 + config.tophat_gain * (tophat - blackhat)
        return np.clip(np.rint(balanced), 0, 255).astype(np.uint8)

    # homomorphic_fft: reflection padding avoids periodic boundary wrap-around on shading ramps.
    pad_y = height // 2
    pad_x = width // 2
    padded = cv2.copyMakeBorder(src, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REFLECT_101)
    padded_h, padded_w = padded.shape

    fy = np.fft.fftfreq(padded_h) * float(padded_h)
    fx = np.fft.rfftfreq(padded_w) * float(padded_w)
    dist_sq = fy[:, None] ** 2 + fx[None, :] ** 2
    d0 = max(1.2, config.homomorphic_cutoff_ratio * float(min(padded_h, padded_w)))
    high_pass = 1.0 - np.exp(-config.homomorphic_sharpness * dist_sq / (d0 * d0))
    transfer = (config.homomorphic_gamma_high - config.homomorphic_gamma_low) * high_pass + config.homomorphic_gamma_low

    log_padded = np.log1p(padded.astype(np.float32))
    spectrum = np.fft.rfft2(log_padded)
    filtered = np.fft.irfft2(spectrum * transfer, s=padded.shape)
    cropped = filtered[pad_y : pad_y + height, pad_x : pad_x + width]
    recentered = cropped - float(np.mean(cropped)) + float(np.log1p(127.0))
    restored = np.expm1(np.clip(recentered, 0.0, 8.0))
    return np.clip(np.rint(restored), 0, 255).astype(np.uint8)


def apply_denoise(channel: np.ndarray, config: AblationConfig) -> np.ndarray:
    """Stage 3 (Chapter 4): suppress spatial noise with linear, median, or bilateral filters."""
    src = _validate_2d_channel(channel, name="channel")
    method = config.denoise
    if method == "none":
        return src.copy()

    shorter_side = min(src.shape)
    ksize = _resolve_odd_ksize(
        config.denoise_ksize,
        shorter_side,
        name="denoise_ksize",
        min_ksize=1,
        clamp_kernels=config.clamp_kernels,
    )
    if ksize == 1:
        return src.copy()

    if method == "gaussian":
        return np.ascontiguousarray(
            cv2.GaussianBlur(src, (ksize, ksize), sigmaX=config.gaussian_sigma, sigmaY=config.gaussian_sigma)
        )
    if method == "median":
        return np.ascontiguousarray(cv2.medianBlur(src, ksize))
    return np.ascontiguousarray(
        cv2.bilateralFilter(
            src,
            d=ksize,
            sigmaColor=config.bilateral_sigma_color,
            sigmaSpace=config.bilateral_sigma_space,
        )
    )


def segment_defects(channel: np.ndarray, config: AblationConfig) -> np.ndarray:
    """Stage 4 (Chapter 5): produce a raw uint8 {0, 255} mask via thresholding or edges."""
    src = _validate_2d_channel(channel, name="channel")
    height, width = src.shape
    shorter_side = min(height, width)

    # Guard against OpenCV Otsu filling constant images with 255 at threshold 0.0.
    if int(src.max()) == int(src.min()):
        return np.zeros(src.shape, dtype=np.uint8)

    method = config.segmentation
    polarity = config.polarity

    if method == "otsu":
        if polarity == "dark":
            _, mask = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            return np.ascontiguousarray(mask)
        if polarity == "bright":
            _, mask = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            return np.ascontiguousarray(mask)
        deviation = np.clip(
            np.rint(np.abs(src.astype(np.float32) - float(np.median(src)))), 0, 255
        ).astype(np.uint8)
        if int(deviation.max()) < 10:
            return np.zeros(src.shape, dtype=np.uint8)
        _, mask = cv2.threshold(deviation, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return np.ascontiguousarray(mask)

    if method in ("adaptive_mean", "adaptive_gaussian"):
        block_size = _resolve_odd_ksize(
            config.block_size,
            shorter_side,
            name="block_size",
            min_ksize=3,
            clamp_kernels=config.clamp_kernels,
        )
        adaptive_flag = (
            cv2.ADAPTIVE_THRESH_MEAN_C
            if method == "adaptive_mean"
            else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        )
        if polarity == "dark":
            return np.ascontiguousarray(
                cv2.adaptiveThreshold(
                    src, 255, adaptive_flag, cv2.THRESH_BINARY_INV, block_size, config.adaptive_offset
                )
            )
        if polarity == "bright":
            return np.ascontiguousarray(
                cv2.adaptiveThreshold(
                    src, 255, adaptive_flag, cv2.THRESH_BINARY, block_size, -config.adaptive_offset
                )
            )
        dark_mask = cv2.adaptiveThreshold(
            src, 255, adaptive_flag, cv2.THRESH_BINARY_INV, block_size, config.adaptive_offset
        )
        bright_mask = cv2.adaptiveThreshold(
            src, 255, adaptive_flag, cv2.THRESH_BINARY, block_size, -config.adaptive_offset
        )
        return np.ascontiguousarray(cv2.bitwise_or(dark_mask, bright_mask))

    if method == "zscore_local":
        ksize = _resolve_odd_ksize(
            config.zscore_ksize,
            shorter_side,
            name="zscore_ksize",
            min_ksize=3,
            clamp_kernels=config.clamp_kernels,
        )
        # Robust local median center + global MAD scale prevents outer halo overshoot around defects.
        local_bg = cv2.medianBlur(src, ksize).astype(np.float32)
        residual = src.astype(np.float32) - local_bg
        mad_std = 1.4826 * float(np.median(np.abs(residual)))
        scale = max(mad_std, config.zscore_min_std)
        if polarity == "dark":
            selected = (-residual / scale) > config.zscore_thresh
        elif polarity == "bright":
            selected = (residual / scale) > config.zscore_thresh
        else:
            selected = (np.abs(residual) / scale) > config.zscore_thresh
        return np.where(selected, np.uint8(255), np.uint8(0))

    # canny_closed
    close_k = _resolve_odd_ksize(
        config.canny_close_ksize,
        shorter_side,
        name="canny_close_ksize",
        min_ksize=3,
        clamp_kernels=config.clamp_kernels,
    )
    edges = cv2.Canny(src, threshold1=config.canny_low, threshold2=config.canny_high)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, se)
    if not config.canny_fill_contours or np.count_nonzero(closed) == 0:
        return np.ascontiguousarray(closed)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_fill_area = config.canny_max_fill_ratio * float(height * width)
    eligible = [cnt for cnt in contours if cv2.contourArea(cnt) <= max_fill_area]
    if not eligible:
        return np.ascontiguousarray(closed)
    filled = closed.copy()
    cv2.drawContours(filled, eligible, -1, 255, thickness=cv2.FILLED)
    return np.ascontiguousarray(filled)


def refine_mask_morphology(mask: np.ndarray, config: AblationConfig) -> np.ndarray:
    """Stage 5 (Chapter 6): apply morphological open/close and connected-component area filtering."""
    src = _validate_2d_channel(mask, name="mask")
    out = np.where(src > 0, np.uint8(255), np.uint8(0))
    shorter_side = min(out.shape)
    shape_code = _MORPH_SHAPE_MAP[config.morph_shape]

    if config.open_ksize > 0:
        open_k = _resolve_odd_ksize(
            config.open_ksize,
            shorter_side,
            name="open_ksize",
            min_ksize=1,
            clamp_kernels=config.clamp_kernels,
        )
        if open_k > 1:
            open_se = cv2.getStructuringElement(shape_code, (open_k, open_k))
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, open_se)

    if config.close_ksize > 0:
        close_k = _resolve_odd_ksize(
            config.close_ksize,
            shorter_side,
            name="close_ksize",
            min_ksize=1,
            clamp_kernels=config.clamp_kernels,
        )
        if close_k > 1:
            close_se = cv2.getStructuringElement(shape_code, (close_k, close_k))
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, close_se)

    if config.min_area > 1 and np.count_nonzero(out) > 0:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= config.min_area
        keep[0] = False
        out = np.where(keep[labels], np.uint8(255), np.uint8(0))

    return np.ascontiguousarray(out)


PRESET_ABLATION_CONFIGS: dict[str, AblationConfig] = {
    "raw_otsu": AblationConfig(
        color_channel="gray",
        illumination="none",
        denoise="none",
        segmentation="otsu",
        polarity="dark",
        morph_shape="ellipse",
        open_ksize=0,
        close_ksize=0,
        min_area=0,
        clamp_kernels=True,
    ),
    "hist_eq_otsu": AblationConfig(
        color_channel="gray",
        illumination="hist_eq",
        denoise="none",
        segmentation="otsu",
        polarity="dark",
        morph_shape="ellipse",
        open_ksize=0,
        close_ksize=0,
        min_area=0,
        clamp_kernels=True,
    ),
    "clahe_adaptive_gaussian": AblationConfig(
        color_channel="gray",
        illumination="clahe",
        denoise="gaussian",
        denoise_ksize=5,
        segmentation="adaptive_gaussian",
        block_size=31,
        adaptive_offset=7.0,
        polarity="dark",
        morph_shape="ellipse",
        open_ksize=3,
        close_ksize=5,
        min_area=16,
        clamp_kernels=True,
    ),
    "baseline_flatfield_zscore": AblationConfig(
        color_channel="gray",
        illumination="division_flatfield",
        denoise="gaussian",
        denoise_ksize=3,
        segmentation="zscore_local",
        zscore_ksize=31,
        zscore_thresh=3.2,
        zscore_min_std=5.0,
        polarity="both",
        morph_shape="ellipse",
        open_ksize=3,
        close_ksize=5,
        min_area=16,
        clamp_kernels=True,
    ),
    "homomorphic_fft_zscore": AblationConfig(
        color_channel="gray",
        illumination="homomorphic_fft",
        homomorphic_gamma_low=0.2,
        homomorphic_gamma_high=1.2,
        homomorphic_cutoff_ratio=0.012,
        denoise="gaussian",
        denoise_ksize=3,
        segmentation="zscore_local",
        zscore_ksize=31,
        zscore_thresh=3.2,
        zscore_min_std=5.0,
        polarity="both",
        morph_shape="ellipse",
        open_ksize=3,
        close_ksize=5,
        min_area=16,
        clamp_kernels=True,
    ),
    "lab_bilateral_tophat": AblationConfig(
        color_channel="lab_l",
        illumination="tophat_blackhat",
        tophat_ksize=21,
        tophat_gain=1.2,
        denoise="bilateral",
        denoise_ksize=5,
        segmentation="adaptive_gaussian",
        block_size=31,
        adaptive_offset=8.0,
        polarity="dark",
        morph_shape="ellipse",
        open_ksize=3,
        close_ksize=5,
        min_area=16,
        clamp_kernels=True,
    ),
    "canny_morphology": AblationConfig(
        color_channel="gray",
        illumination="clahe",
        denoise="median",
        denoise_ksize=5,
        segmentation="canny_closed",
        canny_low=40.0,
        canny_high=110.0,
        canny_close_ksize=7,
        morph_shape="ellipse",
        open_ksize=3,
        close_ksize=5,
        min_area=16,
        clamp_kernels=True,
    ),
}


def get_preset_config(name: str) -> AblationConfig:
    """Return a named preset AblationConfig from PRESET_ABLATION_CONFIGS."""
    if not isinstance(name, str) or name not in PRESET_ABLATION_CONFIGS:
        available = ", ".join(PRESET_ABLATION_CONFIGS)
        raise ValueError(f"unknown preset {name!r}; expected one of: {available}")
    return PRESET_ABLATION_CONFIGS[name]


def _resolve_config(
    config: AblationConfig | str | Mapping[str, Any] | None,
    polarity: str | None,
) -> AblationConfig:
    if config is None:
        resolved = AblationConfig()
    elif isinstance(config, AblationConfig):
        resolved = config
    elif isinstance(config, str):
        resolved = get_preset_config(config)
    elif isinstance(config, Mapping):
        resolved = AblationConfig(**config)
    else:
        raise TypeError(
            "config must be an AblationConfig, preset name str, mapping, or None; "
            f"got {type(config).__name__}"
        )

    if polarity is not None:
        resolved = resolved.with_overrides(polarity=polarity)
    return resolved


def run_ablation_pipeline(
    image: np.ndarray,
    config: AblationConfig | str | Mapping[str, Any] | None = None,
    *,
    polarity: str | None = None,
    return_intermediates: bool = False,
) -> np.ndarray | AblationResult:
    """Run the 5-stage classical defect-segmentation pipeline on a 2D or 3D BGR image.

    Returns a uint8 {0, 255} binary mask with shape (H, W), or an AblationResult
    containing intermediate stage outputs when return_intermediates=True.
    """
    cfg = _resolve_config(config, polarity)
    prepared = _validate_and_prepare_image(image)
    channel_image = extract_color_channel(
        prepared,
        cfg.color_channel,
        grayscale_policy=cfg.grayscale_color_policy,
    )
    illumination_image = normalize_illumination(channel_image, cfg)
    denoised_image = apply_denoise(illumination_image, cfg)
    raw_mask = segment_defects(denoised_image, cfg)
    mask = refine_mask_morphology(raw_mask, cfg)

    if return_intermediates:
        return AblationResult(
            mask=mask,
            channel_image=channel_image,
            illumination_image=illumination_image,
            denoised_image=denoised_image,
            raw_mask=raw_mask,
            config=cfg,
        )
    return mask


def run_ablation_with_intermediates(
    image: np.ndarray,
    config: AblationConfig | str | Mapping[str, Any] | None = None,
    *,
    polarity: str | None = None,
) -> AblationResult:
    """Run the ablation pipeline and always return full intermediate outputs."""
    result = run_ablation_pipeline(
        image, config=config, polarity=polarity, return_intermediates=True
    )
    assert isinstance(result, AblationResult)
    return result


__all__ = [
    "CHAPTER_STAGE_MAP",
    "COLOR_CHANNELS",
    "DENOISE_METHODS",
    "GRAYSCALE_COLOR_POLICIES",
    "ILLUMINATION_METHODS",
    "MORPH_SHAPES",
    "POLARITY_MODES",
    "PRESET_ABLATION_CONFIGS",
    "SEGMENTATION_METHODS",
    "AblationConfig",
    "AblationResult",
    "apply_denoise",
    "extract_color_channel",
    "get_preset_config",
    "normalize_illumination",
    "refine_mask_morphology",
    "run_ablation_pipeline",
    "run_ablation_with_intermediates",
    "segment_defects",
]
