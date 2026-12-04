"""Quantitative evaluation harness, illumination stress tests, and visual reporting."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import importlib
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

from surface_defect_cv import cli

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

ILLUMINATION_TRANSFORMS: tuple[str, ...] = (
    "uniform",
    "gradient",
    "shadow",
    "vignette",
    "gamma",
    "glare",
)

ALL_ILLUMINATION_MODES: tuple[str, ...] = ("none", *ILLUMINATION_TRANSFORMS)

PROTOCOL_ILLUMINATION_SCENARIOS: tuple[str, ...] = (
    "uniform",
    "linear_gradient",
    "vignette_shadow",
    "low_high_gamma",
    "specular_glare",
)

SUPPORTED_ILLUMINATION_MODES: tuple[str, ...] = (
    "none",
    "uniform",
    "gradient",
    "linear_gradient",
    "shadow",
    "vignette",
    "vignette_shadow",
    "gamma",
    "low_gamma",
    "high_gamma",
    "low_high_gamma",
    "glare",
    "specular_glare",
)

# OpenCV BGR color constants for error visualization.
TP_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)      # True Positive: Green
FP_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)      # False Positive: Red
FN_COLOR_BGR: tuple[int, int, int] = (0, 255, 255)    # False Negative: Yellow

# Frozen KolektorSDD val-calibrated configuration (selected strictly on val, Section 3.5.4).
KSDD_VAL_CALIBRATED_PARAMS: dict[str, Any] = {
    "color_channel": "gray",
    "illumination": "division_flatfield",
    "denoise": "gaussian",
    "denoise_ksize": 3,
    "segmentation": "zscore_local",
    "polarity": "dark",
    "zscore_ksize": 31,
    "zscore_thresh": 3.8,
    "zscore_min_std": 5.0,
    "morph_shape": "ellipse",
    "open_ksize": 3,
    "close_ksize": 9,
    "min_area": 180,
    "clamp_kernels": True,
}


@dataclass(frozen=True)
class DatasetSample:
    """One labeled evaluation image (either defective with GT mask or defect-free good)."""

    sample_id: str
    split: str  # "defective" or "good"
    image_path: Path
    mask_path: Path | None = None
    category: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.split not in ("defective", "good"):
            raise ValueError(f"invalid sample split {self.split!r}; expected 'defective' or 'good'")
        if self.split == "defective" and self.mask_path is None:
            raise ValueError(f"defective sample {self.sample_id!r} requires a ground-truth mask")


@dataclass
class EvaluationDataset:
    """Validated collection of defective and good evaluation samples."""

    samples: list[DatasetSample]
    source: Path

    @property
    def defective_samples(self) -> list[DatasetSample]:
        return [sample for sample in self.samples if sample.split == "defective"]

    @property
    def good_samples(self) -> list[DatasetSample]:
        return [sample for sample in self.samples if sample.split == "good"]


@dataclass(frozen=True)
class SegmenterSpec:
    """Named segmentation callable and optional configuration metadata."""

    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageEvalRecord:
    """Per-image quantitative evaluation metrics and timing."""

    scenario: str
    config_name: str
    illumination: str
    sample_id: str
    split: str
    category: str
    image_path: str
    mask_path: str
    height: int
    width: int
    total_pixels: int
    gt_positive_pixels: int
    pred_positive_pixels: int
    tp: int
    fp: int
    fn: int
    tn: int
    iou: float | None
    dice: float | None
    f1: float | None
    precision: float | None
    recall: float | None
    fpr: float
    is_false_alarm: bool | None
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "config_name": self.config_name,
            "illumination": self.illumination,
            "sample_id": self.sample_id,
            "split": self.split,
            "category": self.category,
            "image_path": self.image_path,
            "mask_path": self.mask_path,
            "height": self.height,
            "width": self.width,
            "total_pixels": self.total_pixels,
            "gt_positive_pixels": self.gt_positive_pixels,
            "pred_positive_pixels": self.pred_positive_pixels,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "iou": self.iou,
            "dice": self.dice,
            "f1": self.f1,
            "precision": self.precision,
            "recall": self.recall,
            "fpr": self.fpr,
            "is_false_alarm": self.is_false_alarm,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class ScenarioSummary:
    """Aggregated evaluation summary for one (config, illumination) scenario."""

    scenario: str
    config_name: str
    illumination: str
    params: dict[str, Any]
    num_images: int
    num_defective: int
    num_good: int
    defective_metrics: dict[str, Any]
    good_metrics: dict[str, Any]
    timing_ms: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        micro = self.defective_metrics.get("micro", {})
        per_image = self.defective_metrics.get("per_image", {})
        return {
            "scenario": self.scenario,
            "config_name": self.config_name,
            "illumination": self.illumination,
            "params": dict(self.params),
            "num_images": self.num_images,
            "num_defective": self.num_defective,
            "num_good": self.num_good,
            "pixel_iou": micro.get("iou"),
            "dice": micro.get("dice"),
            "f1": micro.get("f1"),
            "precision": micro.get("precision"),
            "recall": micro.get("recall"),
            "macro_iou": (per_image.get("iou") or {}).get("mean"),
            "macro_dice": (per_image.get("dice") or {}).get("mean"),
            "macro_f1": (per_image.get("f1") or {}).get("mean"),
            "macro_precision": (per_image.get("precision") or {}).get("mean"),
            "macro_recall": (per_image.get("recall") or {}).get("mean"),
            "good_fpr": self.good_metrics.get("fpr_micro"),
            "good_fpr_mean": self.good_metrics.get("fpr_mean"),
            "false_alarm_rate": self.good_metrics.get("false_alarm_rate"),
            "mean_ms": self.timing_ms.get("mean"),
            "p95_ms": self.timing_ms.get("p95"),
            "defective": self.defective_metrics,
            "good": self.good_metrics,
            "timing_ms": self.timing_ms,
        }


@dataclass
class EvaluationResult:
    """Complete result returned by evaluate_dataset."""

    dataset_source: str
    num_images: int
    num_defective: int
    num_good: int
    scenarios: list[ScenarioSummary]
    per_image: list[ImageEvalRecord]
    output_files: dict[str, Path] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "dataset_source": self.dataset_source,
            "num_images": self.num_images,
            "num_defective": self.num_defective,
            "num_good": self.num_good,
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "by_scenario": {
                scenario.scenario: scenario.to_dict() for scenario in self.scenarios
            },
        }


# ---------------------------------------------------------------------------
# Image & Mask I/O and Validation
# ---------------------------------------------------------------------------


def _read_color_image(image_path: Path) -> np.ndarray:
    """Read an image from disk as 3-channel BGR uint8, supporting Unicode paths."""
    if not image_path.is_file():
        raise FileNotFoundError(f"image file does not exist: {image_path}")
    raw = np.fromfile(image_path, dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"cannot read empty image file: {image_path}")
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot decode image: {image_path}")
    return image


def _encode_write_png(image: np.ndarray, destination: Path) -> None:
    """Encode a numpy array as PNG and write to destination (Unicode-safe)."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"could not encode PNG output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(encoded.tobytes())


def validate_binary_mask(
    mask: np.ndarray,
    expected_shape: tuple[int, int] | None = None,
    *,
    mode: str = "nonzero",
    source_name: str = "mask",
) -> np.ndarray:
    """Validate a binary mask and normalize it to 2D uint8 with values in {0, 255}.

    Parameters
    ----------
    mask:
        Input mask array. Multi-channel arrays are accepted only if all color
        channels are identical (e.g., grayscale saved as RGB/RGBA).
    expected_shape:
        Optional ``(height, width)`` that the mask must match.
    mode:
        ``"strict"`` (or ``"0_255"``) requires raw values to be strictly within
        ``{0, 255}`` (or boolean). ``"nonzero"`` (or ``">0"``) treats any finite
        positive value ``> 0`` as ``255`` and ``0`` as ``0``.
    source_name:
        Identifier included in error messages.
    """
    if mode not in ("nonzero", ">0", "strict", "0_255"):
        raise ValueError(
            f"invalid mask validation mode {mode!r}; expected 'nonzero' ('>0') or 'strict' ('0_255')"
        )
    if not isinstance(mask, np.ndarray):
        raise ValueError(f"{source_name}: mask must be a numpy ndarray")
    if mask.size == 0:
        raise ValueError(f"{source_name}: mask cannot be empty")

    arr = mask
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        elif arr.shape[2] == 3:
            b_chan, g_chan, r_chan = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            if not (np.array_equal(b_chan, g_chan) and np.array_equal(b_chan, r_chan)):
                raise ValueError(
                    f"{source_name}: multi-channel mask has differing color channels; "
                    "expected a single-channel binary mask"
                )
            arr = b_chan
        elif arr.shape[2] == 4:
            b_chan, g_chan, r_chan, a_chan = (
                arr[:, :, 0],
                arr[:, :, 1],
                arr[:, :, 2],
                arr[:, :, 3],
            )
            if not np.all(a_chan == 255):
                raise ValueError(
                    f"{source_name}: 4-channel mask has non-opaque alpha values; "
                    "expected a single-channel binary mask"
                )
            if not (np.array_equal(b_chan, g_chan) and np.array_equal(b_chan, r_chan)):
                raise ValueError(
                    f"{source_name}: multi-channel mask has differing color channels; "
                    "expected a single-channel binary mask"
                )
            arr = b_chan
        else:
            raise ValueError(f"{source_name}: unsupported channel count {arr.shape[2]}")
    elif arr.ndim != 2:
        raise ValueError(f"{source_name}: mask must be 2D, got shape {arr.shape}")

    if expected_shape is not None and arr.shape != expected_shape:
        raise ValueError(
            f"{source_name}: mask shape {arr.shape} does not match image shape {expected_shape}"
        )

    if arr.dtype == np.bool_:
        return np.where(arr, np.uint8(255), np.uint8(0))

    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{source_name}: mask contains non-finite values")
    if np.any(arr < 0):
        raise ValueError(f"{source_name}: mask contains negative pixel values")

    if mode in ("strict", "0_255"):
        invalid = (arr != 0) & (arr != 255)
        if np.any(invalid):
            unique_vals = np.unique(arr[invalid])[:5].tolist()
            raise ValueError(
                f"{source_name}: strict binary mask must contain only 0 or 255, "
                f"found invalid values {unique_vals}"
            )
        return arr.astype(np.uint8, copy=True)

    return np.where(arr > 0, np.uint8(255), np.uint8(0))


def load_and_validate_mask(
    mask_path: Path,
    expected_shape: tuple[int, int] | None = None,
    *,
    mode: str = "nonzero",
) -> np.ndarray:
    """Read a mask file from disk and validate it as a binary {0, 255} uint8 mask."""
    if not mask_path.is_file():
        raise FileNotFoundError(f"mask file does not exist: {mask_path}")
    raw = np.fromfile(mask_path, dtype=np.uint8)
    if raw.size == 0:
        raise ValueError(f"cannot read empty mask file: {mask_path}")
    decoded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"cannot decode mask file: {mask_path}")
    return validate_binary_mask(
        decoded,
        expected_shape=expected_shape,
        mode=mode,
        source_name=str(mask_path),
    )


def _list_image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )


def _match_mask_for_image(image_path: Path, mask_files: list[Path]) -> Path:
    """Resolve the unique matching ground-truth mask file for a defective image."""
    exact = [m for m in mask_files if m.name.lower() == image_path.name.lower()]
    if len(exact) == 1:
        return exact[0]

    stem_lower = image_path.stem.lower()
    accepted_stems = {
        stem_lower,
        f"{stem_lower}_mask",
        f"{stem_lower}_gt",
        f"{stem_lower}_groundtruth",
    }
    candidates = [m for m in mask_files if m.stem.lower() in accepted_stems]
    if not candidates:
        raise FileNotFoundError(
            f"missing ground-truth mask for defective image {image_path.name!r} "
            f"(searched stem {image_path.stem!r})"
        )
    if len(candidates) > 1:
        names = ", ".join(m.name for m in candidates)
        raise ValueError(
            f"ambiguous ground-truth masks for defective image {image_path.name!r}: {names}"
        )
    return candidates[0]


def load_dataset_from_dir(
    dataset_dir: Path | str,
    *,
    mask_mode: str = "nonzero",
    validate_files: bool = True,
) -> EvaluationDataset:
    """Load an evaluation dataset from ``defective/{images,masks}`` and ``good/images``."""
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")

    defective_dir = root / "defective"
    defective_images_dir = defective_dir / "images"
    defective_masks_dir = defective_dir / "masks"

    good_dir = root / "good"
    good_images_dir = good_dir / "images"
    if not good_images_dir.is_dir() and good_dir.is_dir():
        good_images_dir = good_dir

    samples: list[DatasetSample] = []

    if defective_images_dir.is_dir():
        def_images = _list_image_files(defective_images_dir)
        if def_images and not defective_masks_dir.is_dir():
            raise FileNotFoundError(
                f"defective masks directory is missing: {defective_masks_dir}"
            )
        mask_files = _list_image_files(defective_masks_dir)
        used_masks: set[Path] = set()
        for img_path in def_images:
            mask_path = _match_mask_for_image(img_path, mask_files)
            used_masks.add(mask_path)
            if validate_files:
                img = _read_color_image(img_path)
                load_and_validate_mask(
                    mask_path, expected_shape=img.shape[:2], mode=mask_mode
                )
            samples.append(
                DatasetSample(
                    sample_id=f"defective/{img_path.stem}",
                    split="defective",
                    image_path=img_path,
                    mask_path=mask_path,
                )
            )
        orphan_masks = [m for m in mask_files if m not in used_masks]
        if orphan_masks:
            orphan_names = ", ".join(m.name for m in orphan_masks)
            raise ValueError(
                f"unmatched mask files in {defective_masks_dir}: {orphan_names}"
            )
    elif defective_masks_dir.is_dir() and _list_image_files(defective_masks_dir):
        raise FileNotFoundError(
            f"defective images directory is missing while masks exist: {defective_images_dir}"
        )

    if good_images_dir.is_dir():
        for img_path in _list_image_files(good_images_dir):
            if validate_files:
                _read_color_image(img_path)
            samples.append(
                DatasetSample(
                    sample_id=f"good/{img_path.stem}",
                    split="good",
                    image_path=img_path,
                    mask_path=None,
                )
            )

    if not samples:
        raise ValueError(
            f"no evaluation images found in {root} "
            "(expected 'defective/images' + 'defective/masks' and/or 'good/images')"
        )
    return EvaluationDataset(samples=samples, source=root)


def _normalize_manifest_split(entry: Mapping[str, Any], default_split: str | None) -> str:
    raw = entry.get("split", entry.get("label", entry.get("kind", default_split)))
    if raw is None and "is_defective" in entry:
        return "defective" if bool(entry["is_defective"]) else "good"
    if isinstance(raw, bool):
        return "defective" if raw else "good"
    if isinstance(raw, int):
        if raw == 1:
            return "defective"
        if raw == 0:
            return "good"
        raise ValueError(f"unsupported integer split/label {raw!r} in manifest entry")
    if isinstance(raw, str):
        token = raw.strip().lower()
        if token in ("defective", "defect", "anomaly", "anomalous", "bad", "positive"):
            return "defective"
        if token in ("good", "normal", "ok", "defect_free", "defect-free", "clean", "negative"):
            return "good"
        raise ValueError(f"unsupported split/label {raw!r} in manifest entry")
    if raw is not None:
        raise ValueError(f"unsupported split/label {raw!r} in manifest entry")
    mask_val = next(
        (
            entry[k]
            for k in ("mask", "mask_path", "mask_relpath", "gt_mask", "gt_mask_path", "gt_path")
            if entry.get(k) is not None
        ),
        None,
    )
    return "defective" if mask_val else "good"


def _resolve_manifest_path(raw_path: str | Path, base_dir: Path) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def load_dataset_from_manifest(
    manifest_path: Path | str,
    *,
    split: str | None = None,
    mask_mode: str = "nonzero",
    validate_files: bool = True,
) -> EvaluationDataset:
    """Load an evaluation dataset from a ``manifest.json`` file (e.g. ``data/real_subset``)."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"manifest file does not exist: {manifest_file}")

    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in manifest {manifest_file}: {exc}") from exc

    base_dir = manifest_file.parent
    raw_entries: list[tuple[dict[str, Any], str | None]] = []

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError("manifest list entries must be JSON objects")
            raw_entries.append((item, None))
    elif isinstance(payload, dict):
        root_override = payload.get("root", payload.get("base_dir"))
        if isinstance(root_override, str) and root_override.strip():
            base_dir = _resolve_manifest_path(root_override, manifest_file.parent)

        list_key = next(
            (
                k
                for k in ("samples", "items", "images", "entries", "records", "files", "data")
                if isinstance(payload.get(k), list)
            ),
            None,
        )
        if list_key is not None:
            for item in payload[list_key]:
                if not isinstance(item, dict):
                    raise ValueError(f"manifest '{list_key}' entries must be JSON objects")
                if split is not None:
                    entry_subset = item.get("subset", item.get("partition", item.get("dataset_split")))
                    if entry_subset is not None and str(entry_subset) != split:
                        continue
                raw_entries.append((item, None))
        elif isinstance(payload.get("splits"), dict):
            splits_obj = payload["splits"]
            if split is not None:
                if split not in splits_obj:
                    available_splits = ", ".join(sorted(str(k) for k in splits_obj.keys()))
                    raise ValueError(
                        f"split {split!r} not found in manifest {manifest_file}; "
                        f"available splits: {available_splits}"
                    )
                selected_splits = [(split, splits_obj[split])]
            else:
                selected_splits = list(splits_obj.items())

            for subset_name, subset_payload in selected_splits:
                if not isinstance(subset_payload, dict):
                    raise ValueError(f"manifest split {subset_name!r} must be a JSON object")
                for class_name in ("defective", "good"):
                    group = subset_payload.get(class_name, [])
                    if not isinstance(group, list):
                        raise ValueError(
                            f"manifest split {subset_name!r}.{class_name} must be a list"
                        )
                    for item in group:
                        if isinstance(item, str):
                            raw_entries.append(
                                ({"image": item, "dataset_split": str(subset_name)}, class_name)
                            )
                        elif isinstance(item, dict):
                            enriched = {"dataset_split": str(subset_name), **item}
                            raw_entries.append((enriched, class_name))
                        else:
                            raise ValueError(
                                f"manifest split {subset_name!r}.{class_name} items must be "
                                "objects or path strings"
                            )
        elif "defective" in payload or "good" in payload:
            for split_name in ("defective", "good"):
                group = payload.get(split_name, [])
                if not isinstance(group, list):
                    raise ValueError(f"manifest '{split_name}' field must be a list")
                for item in group:
                    if isinstance(item, str):
                        raw_entries.append(({"image": item}, split_name))
                    elif isinstance(item, dict):
                        raw_entries.append((item, split_name))
                    else:
                        raise ValueError(
                            f"manifest '{split_name}' items must be objects or path strings"
                        )
        else:
            raise ValueError(
                f"unrecognized manifest schema in {manifest_file}; expected 'samples'/'items' "
                "list or 'defective'/'good' groups"
            )
    else:
        raise ValueError(f"manifest root must be a JSON object or array: {manifest_file}")

    samples: list[DatasetSample] = []
    seen_ids: set[str] = set()

    for index, (entry, default_split) in enumerate(raw_entries):
        raw_image = (
            entry.get("image")
            or entry.get("image_path")
            or entry.get("image_relpath")
            or entry.get("filepath")
            or entry.get("rel_path")
            or entry.get("path")
            or entry.get("file")
        )
        if not raw_image or not isinstance(raw_image, str):
            raise ValueError(f"manifest entry #{index} is missing a valid 'image' path")

        split = _normalize_manifest_split(entry, default_split)
        image_path = _resolve_manifest_path(raw_image, base_dir)

        raw_mask = next(
            (
                entry[k]
                for k in (
                    "mask",
                    "mask_path",
                    "mask_relpath",
                    "gt_mask",
                    "gt_mask_path",
                    "gt_path",
                )
                if entry.get(k) is not None
            ),
            None,
        )
        mask_path: Path | None = None
        if split == "defective":
            if not raw_mask or not isinstance(raw_mask, str):
                raise ValueError(
                    f"defective manifest entry for {raw_image!r} is missing a 'mask' path"
                )
            mask_path = _resolve_manifest_path(raw_mask, base_dir)
        elif isinstance(raw_mask, str) and raw_mask.strip():
            mask_path = _resolve_manifest_path(raw_mask, base_dir)

        if validate_files:
            img = _read_color_image(image_path)
            if split == "defective":
                assert mask_path is not None
                load_and_validate_mask(
                    mask_path, expected_shape=img.shape[:2], mode=mask_mode
                )
            elif mask_path is not None:
                good_mask = load_and_validate_mask(
                    mask_path, expected_shape=img.shape[:2], mode=mask_mode
                )
                if np.any(good_mask > 0):
                    raise ValueError(
                        f"good manifest entry {raw_image!r} has non-zero pixels in mask {mask_path}"
                    )

        raw_id = entry.get("id", entry.get("sample_id", entry.get("name")))
        sample_id = str(raw_id).strip() if raw_id is not None else f"{split}/{image_path.stem}"
        if sample_id in seen_ids:
            sample_id = f"{sample_id}_{index}"
        seen_ids.add(sample_id)

        category = str(entry.get("category", entry.get("defect_type", "")) or "")
        extra_meta = {
            k: v
            for k, v in entry.items()
            if k
            not in {
                "id",
                "sample_id",
                "name",
                "image",
                "image_path",
                "path",
                "file",
                "mask",
                "mask_path",
                "gt_mask",
                "split",
                "label",
                "kind",
                "is_defective",
                "category",
                "defect_type",
            }
        }
        samples.append(
            DatasetSample(
                sample_id=sample_id,
                split=split,
                image_path=image_path,
                mask_path=mask_path,
                category=category,
                metadata=extra_meta,
            )
        )

    if not samples:
        raise ValueError(f"manifest contains no samples: {manifest_file}")
    return EvaluationDataset(samples=samples, source=manifest_file)


def load_dataset(
    source: Path | str,
    *,
    manifest_path: Path | str | None = None,
    split: str | None = None,
    mask_mode: str = "nonzero",
    validate_files: bool = True,
) -> EvaluationDataset:
    """Load an evaluation dataset from a directory, ``manifest.json``, or dataset root."""
    if manifest_path is not None:
        return load_dataset_from_manifest(
            manifest_path,
            split=split,
            mask_mode=mask_mode,
            validate_files=validate_files,
        )

    resolved = Path(source).expanduser().resolve()
    if resolved.is_file():
        return load_dataset_from_manifest(
            resolved,
            split=split,
            mask_mode=mask_mode,
            validate_files=validate_files,
        )
    if resolved.is_dir():
        candidate_manifest = resolved / "manifest.json"
        if candidate_manifest.is_file():
            return load_dataset_from_manifest(
                candidate_manifest,
                split=split,
                mask_mode=mask_mode,
                validate_files=validate_files,
            )
        parent_manifest = resolved.parent / "manifest.json"
        if parent_manifest.is_file() and split is None:
            try:
                parent_payload = json.loads(parent_manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                parent_payload = None
            if (
                isinstance(parent_payload, dict)
                and isinstance(parent_payload.get("splits"), dict)
                and resolved.name in parent_payload["splits"]
            ):
                ds = load_dataset_from_manifest(
                    parent_manifest,
                    split=resolved.name,
                    mask_mode=mask_mode,
                    validate_files=validate_files,
                )
                return EvaluationDataset(samples=ds.samples, source=resolved)
        return load_dataset_from_dir(
            resolved, mask_mode=mask_mode, validate_files=validate_files
        )
    raise FileNotFoundError(f"dataset source does not exist: {resolved}")


# ---------------------------------------------------------------------------
# Baseline Pipeline Connection & Optional Ablation Discovery
# ---------------------------------------------------------------------------


def segment_defects(
    image: np.ndarray,
    *,
    block_size: int = 31,
    offset: float = 5.0,
    kernel_size: int = 3,
    polarity: str = "dark",
) -> np.ndarray:
    """Run baseline defect segmentation on an in-memory BGR or grayscale image.

    Delegates to ``surface_defect_cv.cli.segment_defects`` when available on the branch, and
    otherwise executes the exact classical pipeline implemented in ``surface_defect_cv.cli``.
    """
    cli_segment = getattr(cli, "segment_defects", None)
    if callable(cli_segment):
        sig = inspect.signature(cli_segment)
        params = list(sig.parameters.values())
        target_input = image
        if params and params[0].name in ("gray", "grayscale", "gray_image") and image.ndim == 3:
            target_input = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        desired_kwargs = {
            "block_size": block_size,
            "offset": offset,
            "kernel_size": kernel_size,
            "polarity": polarity,
        }
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        accepted_names = {p.name for p in params[1:]}
        call_kwargs = (
            desired_kwargs
            if has_var_kw
            else {k: v for k, v in desired_kwargs.items() if k in accepted_names}
        )
        raw_mask = cli_segment(target_input, **call_kwargs)
        return validate_binary_mask(
            raw_mask, expected_shape=image.shape[:2], mode="nonzero", source_name="cli.segment_defects"
        )

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy array")
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image.astype(np.uint8, copy=False)
    else:
        raise ValueError(f"unsupported image shape {image.shape}; expected 2D or 3D array")

    shorter_side = min(gray.shape)
    if block_size < 3 or block_size % 2 == 0 or block_size > shorter_side:
        raise ValueError(
            "--block-size must be odd, at least 3, and no larger than the image's shorter side"
        )
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("--kernel-size must be a positive odd integer")
    if kernel_size > shorter_side:
        raise ValueError(
            f"--kernel-size cannot exceed the image's shorter side ({shorter_side})"
        )
    if not np.isfinite(offset):
        raise ValueError("--offset must be finite")
    if polarity not in ("dark", "bright"):
        raise ValueError("--polarity must be dark or bright")

    normalized = cli._normalize_illumination(gray)
    threshold_type = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
    threshold_offset = offset if polarity == "dark" else -offset
    mask = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        threshold_type,
        block_size,
        threshold_offset,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def make_baseline_segmenter(
    name: str = "baseline",
    *,
    block_size: int = 31,
    offset: float = 5.0,
    kernel_size: int = 3,
    polarity: str = "dark",
) -> SegmenterSpec:
    """Create a named SegmenterSpec bound to baseline segmentation hyperparameters."""
    params = {
        "block_size": block_size,
        "offset": offset,
        "kernel_size": kernel_size,
        "polarity": polarity,
    }

    def _run(image: np.ndarray) -> np.ndarray:
        return segment_defects(
            image,
            block_size=block_size,
            offset=offset,
            kernel_size=kernel_size,
            polarity=polarity,
        )

    return SegmenterSpec(name=name, fn=_run, params=params)


def _coerce_single_segmenter(name: str, item: Any) -> SegmenterSpec:
    if isinstance(item, SegmenterSpec):
        return SegmenterSpec(name=name or item.name, fn=item.fn, params=dict(item.params))
    if callable(item):
        return SegmenterSpec(name=name, fn=item, params={})
    if hasattr(item, "illumination") and hasattr(item, "segmentation") and hasattr(item, "to_dict"):
        ablation_mod = importlib.import_module("surface_defect_cv.ablation")
        return SegmenterSpec(
            name=name,
            fn=lambda img, _mod=ablation_mod, _cfg=item: _extract_mask_output(
                _mod.run_ablation_pipeline(img, _cfg)
            ),
            params=dict(item.to_dict()),
        )
    if isinstance(item, Mapping):
        if "fn" in item and callable(item["fn"]):
            raw_fn = item["fn"]
            params = dict(item.get("params", {}))
            if params:
                return SegmenterSpec(
                    name=name,
                    fn=lambda img, _fn=raw_fn, _kw=params: _fn(img, **_kw),
                    params=params,
                )
            return SegmenterSpec(name=name, fn=raw_fn, params={})
        # Treat mapping of baseline parameters as a baseline configuration.
        allowed = {"block_size", "offset", "kernel_size", "polarity"}
        cfg = {k: v for k, v in item.items() if k in allowed}
        unknown = set(item.keys()) - allowed - {"name"}
        if unknown:
            raise ValueError(
                f"segmenter config {name!r} has unsupported keys: {sorted(unknown)}"
            )
        return make_baseline_segmenter(name=name, **cfg)
    for attr_name in ("segment", "run", "__call__"):
        method = getattr(item, attr_name, None)
        if callable(method):
            return SegmenterSpec(name=name, fn=method, params={})
    raise TypeError(f"cannot convert {item!r} into a SegmenterSpec")


def normalize_segmenters(
    segmenters: (
        Mapping[str, Any]
        | Sequence[Any]
        | SegmenterSpec
        | Callable[[np.ndarray], np.ndarray]
        | None
    ) = None,
) -> list[SegmenterSpec]:
    """Normalize diverse caller representations into an ordered list of SegmenterSpec."""
    if segmenters is None:
        return [make_baseline_segmenter()]
    if isinstance(segmenters, SegmenterSpec):
        return [segmenters]
    if callable(segmenters):
        fn_name = getattr(segmenters, "__name__", "custom")
        return [SegmenterSpec(name=fn_name, fn=segmenters)]
    if isinstance(segmenters, Mapping):
        specs = [_coerce_single_segmenter(str(name), val) for name, val in segmenters.items()]
        if not specs:
            raise ValueError("segmenters mapping cannot be empty")
        return specs
    if isinstance(segmenters, Sequence) and not isinstance(segmenters, (str, bytes)):
        specs = []
        for idx, item in enumerate(segmenters):
            if isinstance(item, SegmenterSpec):
                specs.append(item)
            elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                specs.append(_coerce_single_segmenter(item[0], item[1]))
            elif isinstance(item, Mapping) and "name" in item:
                specs.append(_coerce_single_segmenter(str(item["name"]), item))
            elif callable(item):
                fn_name = getattr(item, "__name__", f"segmenter_{idx}")
                specs.append(SegmenterSpec(name=fn_name, fn=item))
            elif hasattr(item, "name"):
                specs.append(_coerce_single_segmenter(str(getattr(item, "name")), item))
            else:
                raise TypeError(f"unsupported segmenter sequence item at index {idx}: {item!r}")
        if not specs:
            raise ValueError("segmenters sequence cannot be empty")
        return specs
    raise TypeError(f"unsupported segmenters specification: {type(segmenters)!r}")


def discover_ablation_segmenters() -> list[SegmenterSpec]:
    """Optionally load segmentation configurations from ``surface_defect_cv.ablation`` if installed.

    Returns an empty list when ``surface_defect_cv.ablation`` is absent on the current branch.
    """
    try:
        ablation_mod = importlib.import_module("surface_defect_cv.ablation")
    except ImportError:
        return []

    for factory_name in (
        "build_ablation_segmenters",
        "get_ablation_segmenters",
        "get_ablation_pipelines",
        "get_ablation_configs",
        "list_ablation_configs",
        "get_default_configs",
        "get_presets",
        "build_presets",
    ):
        factory = getattr(ablation_mod, factory_name, None)
        if callable(factory):
            produced = factory()
            return _adapt_ablation_collection(ablation_mod, produced)

    for attr_name in (
        "PRESET_ABLATION_CONFIGS",
        "ABLATION_SEGMENTERS",
        "ABLATION_PIPELINES",
        "ABLATION_CONFIGS",
        "ABLATION_PRESETS",
        "DEFAULT_CONFIGS",
        "DEFAULT_PRESETS",
        "PIPELINES",
        "CONFIGS",
        "PRESETS",
    ):
        collection = getattr(ablation_mod, attr_name, None)
        if collection is not None:
            return _adapt_ablation_collection(ablation_mod, collection)

    return []


def _invoke_ablation_runner(runner: Callable[..., Any], image: np.ndarray, cfg: Any) -> np.ndarray:
    sig = inspect.signature(runner)
    params = list(sig.parameters.values())
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    if len(positional) >= 2 or has_var_pos:
        return _extract_mask_output(runner(image, cfg))
    if "config" in sig.parameters:
        return _extract_mask_output(runner(image, config=cfg))
    if isinstance(cfg, Mapping) and (has_var_kw or set(cfg.keys()).issubset(sig.parameters.keys())):
        return _extract_mask_output(runner(image, **cfg))
    return _extract_mask_output(runner(image, cfg))


def _adapt_ablation_collection(ablation_mod: Any, collection: Any) -> list[SegmenterSpec]:
    runner = None
    for runner_name in (
        "run_ablation_pipeline",
        "run_ablation",
        "run_pipeline",
        "segment_ablation",
        "segment_with_config",
        "apply_pipeline",
        "segment_defects",
    ):
        candidate = getattr(ablation_mod, runner_name, None)
        if callable(candidate):
            runner = candidate
            break

    if isinstance(collection, Mapping):
        specs: list[SegmenterSpec] = []
        for name, entry in collection.items():
            str_name = str(name)
            if callable(entry) or isinstance(entry, SegmenterSpec):
                specs.append(_coerce_single_segmenter(str_name, entry))
            elif runner is not None:
                cfg_params = (
                    dict(entry.to_dict())
                    if hasattr(entry, "to_dict") and callable(entry.to_dict)
                    else (dict(entry) if isinstance(entry, Mapping) else {})
                )
                specs.append(
                    SegmenterSpec(
                        name=str_name,
                        fn=lambda img, _r=runner, _cfg=entry: _invoke_ablation_runner(
                            _r, img, _cfg
                        ),
                        params=cfg_params,
                    )
                )
            else:
                specs.append(_coerce_single_segmenter(str_name, entry))
        if not specs:
            raise ValueError("ablation configs mapping cannot be empty")
        return specs

    if isinstance(collection, Sequence) and not isinstance(collection, (str, bytes)):
        specs: list[SegmenterSpec] = []
        for idx, entry in enumerate(collection):
            if isinstance(entry, SegmenterSpec) or callable(entry):
                specs.extend(normalize_segmenters([entry]))
            else:
                entry_name = str(
                    getattr(entry, "name", None)
                    or (entry.get("name") if isinstance(entry, Mapping) else None)
                    or f"ablation_{idx}"
                )
                if hasattr(entry, "segment") or hasattr(entry, "run"):
                    specs.append(_coerce_single_segmenter(entry_name, entry))
                elif runner is not None:
                    specs.append(
                        SegmenterSpec(
                            name=entry_name,
                            fn=lambda img, _r=runner, _cfg=entry: _invoke_ablation_runner(
                                _r, img, _cfg
                            ),
                        )
                    )
                else:
                    specs.append(_coerce_single_segmenter(entry_name, entry))
        return specs

    return []


def _extract_mask_output(result: Any) -> np.ndarray:
    """Extract a binary mask array if an ablation callable returns a dict/tuple/dataclass."""
    if isinstance(result, np.ndarray):
        return result
    if isinstance(result, Mapping) and "mask" in result:
        return result["mask"]
    if hasattr(result, "mask"):
        return getattr(result, "mask")
    if isinstance(result, tuple) and result and isinstance(result[0], np.ndarray):
        return result[0]
    raise TypeError(f"ablation runner returned unsupported output type: {type(result)!r}")


# ---------------------------------------------------------------------------
# Controlled Illumination Stress Transforms
# ---------------------------------------------------------------------------


def apply_illumination_transform(
    image: np.ndarray,
    kind: str,
    **params: Any,
) -> np.ndarray:
    """Apply a deterministic controlled illumination stress transform to an image.

    Supports both full protocol scenario names and concise aliases:
    - ``"none"`` / ``"identity"`` / ``"clean"``: unchanged copy
    - ``"uniform"``: nominal acquisition (``scale=1.0, delta=0.0`` default; configurable gain/offset)
    - ``"linear_gradient"`` / ``"gradient"``: linear directional illumination ramp
    - ``"vignette_shadow"``: combined radial peripheral vignette + soft localized cast shadow
    - ``"shadow"``: soft directional cast shadow
    - ``"vignette"``: radial peripheral illumination falloff
    - ``"low_gamma"``: overexposure gamma stretch (``gamma=0.50`` default)
    - ``"high_gamma"``: underexposure gamma compression (``gamma=2.00`` default)
    - ``"low_high_gamma"`` / ``"gamma"``: nonlinear gamma exposure curve (``gamma=1.80`` single-image default)
    - ``"specular_glare"`` / ``"glare"``: localized specular Gaussian hotspot
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy ndarray")
    if image.ndim not in (2, 3):
        raise ValueError(f"image must be 2D or 3D, got shape {image.shape}")

    mode = kind.strip().lower()
    if mode in ("none", "identity", "clean"):
        return image.astype(np.uint8, copy=True)

    height, width = image.shape[:2]
    img_f = image.astype(np.float32)

    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    if mode == "uniform":
        scale = float(params.get("scale", 1.0))
        delta = float(params.get("delta", 0.0))
        if not (np.isfinite(scale) and np.isfinite(delta)) or scale <= 0:
            raise ValueError("uniform transform requires positive finite scale and finite delta")
        if scale == 1.0 and delta == 0.0:
            return image.astype(np.uint8, copy=True)
        out = img_f * scale + delta

    elif mode in ("gradient", "linear_gradient"):
        strength = float(params.get("strength", 0.45))
        angle_deg = float(params.get("angle_deg", 30.0))
        if not (np.isfinite(strength) and np.isfinite(angle_deg)):
            raise ValueError("gradient transform parameters must be finite")
        theta = np.deg2rad(angle_deg)
        ramp = xs * float(np.cos(theta)) + ys * float(np.sin(theta))
        max_abs = float(np.max(np.abs(ramp))) or 1.0
        field = np.clip(1.0 + strength * (ramp / max_abs), 0.05, 3.0).astype(np.float32)
        if image.ndim == 3:
            field = field[:, :, None]
        out = img_f * field

    elif mode == "vignette_shadow":
        kappa_v = float(params.get("kappa_v", 0.40))
        tau_min = float(params.get("tau_min", 0.25))
        shadow_depth = float(params.get("shadow_depth", 0.45))
        shadow_center = params.get("shadow_center", (0.35, 0.40))
        sigma_ratio = float(params.get("sigma_ratio", 0.15))
        if not (0.0 <= kappa_v < 1.0) or not (0.0 < tau_min <= 1.0) or not (0.0 <= shadow_depth < 1.0):
            raise ValueError("invalid vignette_shadow attenuation parameters")
        if sigma_ratio <= 0:
            raise ValueError("vignette_shadow sigma_ratio must be > 0")

        radius_sq = xs**2 + ys**2
        max_r_sq = float(np.max(radius_sq)) or 1.0
        l_vig = np.maximum(1.0 - kappa_v * (radius_sq / max_r_sq), tau_min)

        py = np.arange(height, dtype=np.float32)[:, None]
        px = np.arange(width, dtype=np.float32)[None, :]
        xs_px = float(shadow_center[0]) * float(width)
        ys_px = float(shadow_center[1]) * float(height)
        sigma_s = max(1.0, sigma_ratio * float(min(height, width)))
        l_shadow = 1.0 - shadow_depth * np.exp(
            -((px - xs_px) ** 2 + (py - ys_px) ** 2) / (2.0 * sigma_s**2)
        )
        combined = (l_vig * l_shadow).astype(np.float32)
        if image.ndim == 3:
            combined = combined[:, :, None]
        out = img_f * combined

    elif mode == "shadow":
        strength = float(params.get("strength", 0.52))
        angle_deg = float(params.get("angle_deg", -35.0))
        boundary = float(params.get("boundary", 0.05))
        sharpness = float(params.get("sharpness", 7.0))
        if not (0.0 <= strength < 1.0):
            raise ValueError("shadow strength must be in [0.0, 1.0)")
        theta = np.deg2rad(angle_deg)
        coord = xs * float(np.cos(theta)) + ys * float(np.sin(theta))
        shadow_weight = 1.0 / (1.0 + np.exp(-sharpness * (coord - boundary)))
        attenuation = (1.0 - strength * shadow_weight).astype(np.float32)
        if image.ndim == 3:
            attenuation = attenuation[:, :, None]
        out = img_f * attenuation

    elif mode == "vignette":
        strength = float(params.get("strength", 0.55))
        power = float(params.get("power", 2.0))
        center_x, center_y = params.get("center", (0.0, 0.0))
        if not (0.0 <= strength < 1.0) or power <= 0:
            raise ValueError("vignette requires strength in [0.0, 1.0) and positive power")
        radius_sq = (xs - float(center_x)) ** 2 + (ys - float(center_y)) ** 2
        max_r = float(np.sqrt(np.max(radius_sq))) or 1.0
        norm_r = np.sqrt(radius_sq) / max_r
        gain = np.clip(1.0 - strength * (norm_r**power), 0.05, 1.0).astype(np.float32)
        if image.ndim == 3:
            gain = gain[:, :, None]
        out = img_f * gain

    elif mode in ("gamma", "low_gamma", "high_gamma", "low_high_gamma"):
        default_gamma = (
            0.50 if mode == "low_gamma" else (2.00 if mode == "high_gamma" else 1.80)
        )
        gamma = float(params.get("gamma", default_gamma))
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be a positive finite number")
        normalized = np.clip(img_f / 255.0, 0.0, 1.0)
        out = (np.power(normalized, gamma) * 255.0).astype(np.float32)

    elif mode == "specular_glare":
        amplitude = float(params.get("amplitude", 180.0))
        cx_frac, cy_frac = params.get("center", (0.55, 0.45))
        sigma_gx_ratio = float(params.get("sigma_gx_ratio", 0.06))
        sigma_gy_ratio = float(params.get("sigma_gy_ratio", 0.035))
        angle_deg = float(params.get("angle_deg", 25.0))
        if amplitude < 0 or sigma_gx_ratio <= 0 or sigma_gy_ratio <= 0:
            raise ValueError("specular_glare requires non-negative amplitude and positive sigmas")
        py = np.arange(height, dtype=np.float32)[:, None]
        px = np.arange(width, dtype=np.float32)[None, :]
        dx = px - float(cx_frac) * float(width)
        dy = py - float(cy_frac) * float(height)
        phi = np.deg2rad(angle_deg)
        u_rot = dx * float(np.cos(phi)) + dy * float(np.sin(phi))
        v_rot = -dx * float(np.sin(phi)) + dy * float(np.cos(phi))
        shorter = float(min(height, width))
        sig_x = max(1.0, sigma_gx_ratio * shorter)
        sig_y = max(1.0, sigma_gy_ratio * shorter)
        spot = amplitude * np.exp(
            -(u_rot**2) / (2.0 * sig_x**2) - (v_rot**2) / (2.0 * sig_y**2)
        )
        spot = spot.astype(np.float32)
        if image.ndim == 3:
            spot = spot[:, :, None]
        out = img_f + spot

    elif mode == "glare":
        amplitude = float(params.get("amplitude", 145.0))
        sigma_ratio = float(params.get("sigma_ratio", 0.22))
        cx, cy = params.get("center", (0.2, -0.2))
        if amplitude < 0 or sigma_ratio <= 0:
            raise ValueError("glare requires non-negative amplitude and positive sigma_ratio")
        dist_sq = (xs - float(cx)) ** 2 + (ys - float(cy)) ** 2
        spot = amplitude * np.exp(-dist_sq / (2.0 * (sigma_ratio * 2.0) ** 2))
        spot = spot.astype(np.float32)
        if image.ndim == 3:
            spot = spot[:, :, None]
        out = img_f + spot

    else:
        supported = ", ".join(SUPPORTED_ILLUMINATION_MODES)
        raise ValueError(f"unknown illumination transform {kind!r}; supported: {supported}")

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Quantitative Metrics Computation
# ---------------------------------------------------------------------------


def compute_confusion_counts(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> dict[str, int]:
    """Compute pixel-level TP, FP, FN, TN counts between two binary masks."""
    gt_bin = validate_binary_mask(gt_mask, mode="nonzero", source_name="gt_mask") > 0
    pred_bin = (
        validate_binary_mask(
            pred_mask, expected_shape=gt_bin.shape, mode="nonzero", source_name="pred_mask"
        )
        > 0
    )

    tp = int(np.count_nonzero(gt_bin & pred_bin))
    fp = int(np.count_nonzero((~gt_bin) & pred_bin))
    fn = int(np.count_nonzero(gt_bin & (~pred_bin)))
    tn = int(gt_bin.size - tp - fp - fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_segmentation_metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    tn: int = 0,
) -> dict[str, float]:
    """Compute IoU, Dice/F1, Precision, Recall, and FPR from confusion counts."""
    if tp < 0 or fp < 0 or fn < 0 or tn < 0:
        raise ValueError("confusion counts must be non-negative")

    union = tp + fp + fn
    iou = 1.0 if union == 0 else tp / union

    denom_dice = 2 * tp + fp + fn
    dice = 1.0 if denom_dice == 0 else (2.0 * tp) / denom_dice

    pred_pos = tp + fp
    if pred_pos == 0:
        precision = 1.0 if fn == 0 else 0.0
    else:
        precision = tp / pred_pos

    gt_pos = tp + fn
    if gt_pos == 0:
        recall = 1.0 if fp == 0 else 0.0
    else:
        recall = tp / gt_pos

    neg_total = fp + tn
    fpr = 0.0 if neg_total == 0 else fp / neg_total

    return {
        "iou": float(iou),
        "dice": float(dice),
        "f1": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
    }


def compute_timing_stats(times_ms: Sequence[float]) -> dict[str, float | None]:
    """Compute mean, p95, median, min, max, and total latency in milliseconds."""
    if not times_ms:
        return {
            "mean": None,
            "p95": None,
            "median": None,
            "min": None,
            "max": None,
            "total": 0.0,
        }
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p95": float(np.percentile(arr, 95)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "total": float(np.sum(arr)),
    }


def _summarize_metric_series(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# Visualization & Contact Sheet Generation
# ---------------------------------------------------------------------------


def render_error_overlay(
    image_bgr: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    *,
    alpha: float = 0.75,
) -> np.ndarray:
    """Render an error overlay with TP=Green, FP=Red, and FN=Yellow in BGR space."""
    if image_bgr.ndim == 2:
        base = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
        base = image_bgr.astype(np.uint8, copy=True)
    else:
        raise ValueError(f"image_bgr must have shape (H, W, 3) or (H, W), got {image_bgr.shape}")

    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0.0, 1.0]")

    shape_hw = base.shape[:2]
    gt_bin = validate_binary_mask(gt_mask, expected_shape=shape_hw, mode="nonzero") > 0
    pred_bin = validate_binary_mask(pred_mask, expected_shape=shape_hw, mode="nonzero") > 0

    tp_mask = gt_bin & pred_bin
    fp_mask = (~gt_bin) & pred_bin
    fn_mask = gt_bin & (~pred_bin)
    active = tp_mask | fp_mask | fn_mask

    color_layer = np.zeros_like(base)
    color_layer[tp_mask] = TP_COLOR_BGR
    color_layer[fp_mask] = FP_COLOR_BGR
    color_layer[fn_mask] = FN_COLOR_BGR

    if alpha == 1.0:
        out = base.copy()
        out[active] = color_layer[active]
        return out

    blended = np.clip(
        np.rint(base.astype(np.float32) * (1.0 - alpha) + color_layer.astype(np.float32) * alpha),
        0,
        255,
    ).astype(np.uint8)
    return np.where(active[:, :, None], blended, base)


def _letterbox_tile(
    tile: np.ndarray,
    tile_width: int,
    tile_height: int,
    *,
    nearest: bool = False,
) -> np.ndarray:
    if tile.ndim == 2:
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
    src_h, src_w = tile.shape[:2]
    scale = min(tile_width / max(src_w, 1), tile_height / max(src_h, 1))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    resized = cv2.resize(tile, (new_w, new_h), interpolation=interp)

    canvas = np.full((tile_height, tile_width, 3), 28, dtype=np.uint8)
    top = (tile_height - new_h) // 2
    left = (tile_width - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def build_contact_sheet(
    visual_rows: Sequence[dict[str, Any]],
    *,
    tile_width: int = 240,
    tile_height: int = 180,
) -> np.ndarray:
    """Build a 4-column visual grid: Input | GT Mask | Pred Mask | Error Overlay."""
    pad = 10
    header_h = 54
    caption_h = 24
    num_cols = 4
    sheet_w = pad + num_cols * (tile_width + pad)

    if not visual_rows:
        empty = np.full((header_h + 60, sheet_w, 3), 245, dtype=np.uint8)
        cv2.putText(
            empty,
            "No samples rendered",
            (pad, header_h + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )
        return empty

    row_block_h = caption_h + tile_height + pad
    sheet_h = header_h + len(visual_rows) * row_block_h + pad
    sheet = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)

    # Header bar
    sheet[:header_h, :] = (36, 41, 46)
    col_titles = ("Input", "GT Mask", "Pred Mask", "Error Overlay")
    for col_idx, title in enumerate(col_titles):
        x0 = pad + col_idx * (tile_width + pad)
        cv2.putText(
            sheet,
            title,
            (x0 + 6, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Legend under column headers
    legend_x = pad + 6
    legend_items = (
        ("TP: Green", TP_COLOR_BGR),
        ("FP: Red", FP_COLOR_BGR),
        ("FN: Yellow", FN_COLOR_BGR),
    )
    for label, bgr in legend_items:
        cv2.rectangle(sheet, (legend_x, 34), (legend_x + 12, 46), bgr, thickness=-1)
        cv2.putText(
            sheet,
            label,
            (legend_x + 17, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        legend_x += 125

    for row_idx, item in enumerate(visual_rows):
        y_caption = header_h + pad // 2 + row_idx * row_block_h
        y_tile = y_caption + caption_h

        caption = str(item.get("caption", f"row_{row_idx}"))
        cv2.putText(
            sheet,
            caption[:115],
            (pad + 2, y_caption + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

        tiles = (
            _letterbox_tile(item["input"], tile_width, tile_height, nearest=False),
            _letterbox_tile(item["gt_mask"], tile_width, tile_height, nearest=True),
            _letterbox_tile(item["pred_mask"], tile_width, tile_height, nearest=True),
            _letterbox_tile(item["overlay"], tile_width, tile_height, nearest=False),
        )
        for col_idx, tile in enumerate(tiles):
            x0 = pad + col_idx * (tile_width + pad)
            sheet[y_tile : y_tile + tile_height, x0 : x0 + tile_width] = tile
            cv2.rectangle(
                sheet,
                (x0, y_tile),
                (x0 + tile_width - 1, y_tile + tile_height - 1),
                (190, 195, 200),
                1,
            )

    return sheet


# ---------------------------------------------------------------------------
# End-to-End Evaluation Engine & Report Writers
# ---------------------------------------------------------------------------


def _scenario_label(config_name: str, illumination: str, multi_illum: bool) -> str:
    if illumination == "none" and not multi_illum:
        return config_name
    return f"{config_name}__{illumination}"


def _format_metric(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def write_evaluation_outputs(
    result: EvaluationResult,
    output_dir: Path | str,
    visual_rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    """Write ``eval_summary.json``, ``eval_per_image.csv``, ``eval_report.md``, and ``contact_sheet.png``."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "eval_summary.json"
    csv_path = out_dir / "eval_per_image.csv"
    report_path = out_dir / "eval_report.md"
    sheet_path = out_dir / "contact_sheet.png"

    summary_path.write_text(
        json.dumps(result.to_summary_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    fieldnames = [
        "scenario",
        "config_name",
        "illumination",
        "sample_id",
        "split",
        "category",
        "image_path",
        "mask_path",
        "height",
        "width",
        "total_pixels",
        "gt_positive_pixels",
        "pred_positive_pixels",
        "tp",
        "fp",
        "fn",
        "tn",
        "iou",
        "dice",
        "f1",
        "precision",
        "recall",
        "fpr",
        "is_false_alarm",
        "elapsed_ms",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in result.per_image:
            writer.writerow(record.to_dict())

    report_md = render_markdown_report(result)
    report_path.write_text(report_md, encoding="utf-8")

    contact_sheet = build_contact_sheet(visual_rows)
    _encode_write_png(contact_sheet, sheet_path)

    files = {
        "summary_json": summary_path,
        "per_image_csv": csv_path,
        "report_md": report_path,
        "contact_sheet_png": sheet_path,
    }
    result.output_files = files
    return files


def render_markdown_report(result: EvaluationResult) -> str:
    """Render a concise Markdown table comparing all evaluated scenarios."""
    lines = [
        "# surface-defect-cv Quantitative Evaluation Report",
        "",
        f"- **Dataset source:** `{result.dataset_source}`",
        f"- **Total images:** {result.num_images} "
        f"(Defective: {result.num_defective}, Good: {result.num_good})",
        f"- **Evaluated scenarios:** {len(result.scenarios)}",
        "",
        "## Scenario Comparison",
        "",
        "| Scenario | Config | Illumination | Pixel IoU | Dice / F1 | Precision | Recall | "
        "Macro IoU | Good FPR | False Alarm Rate | Mean (ms) | P95 (ms) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for sc in result.scenarios:
        micro = sc.defective_metrics.get("micro", {})
        per_img = sc.defective_metrics.get("per_image", {})
        macro_iou = (per_img.get("iou") or {}).get("mean")
        lines.append(
            f"| `{sc.scenario}` | `{sc.config_name}` | `{sc.illumination}` | "
            f"{_format_metric(micro.get('iou'))} | "
            f"{_format_metric(micro.get('dice'))} | "
            f"{_format_metric(micro.get('precision'))} | "
            f"{_format_metric(micro.get('recall'))} | "
            f"{_format_metric(macro_iou)} | "
            f"{_format_metric(sc.good_metrics.get('fpr_micro'), 6)} | "
            f"{_format_metric(sc.good_metrics.get('false_alarm_rate'))} | "
            f"{_format_metric(sc.timing_ms.get('mean'), 2)} | "
            f"{_format_metric(sc.timing_ms.get('p95'), 2)} |"
        )

    lines.extend(
        [
            "",
            "## Per-Image Macro Statistics (Defective Split)",
            "",
            "| Scenario | Mean IoU ± Std | Mean Dice/F1 ± Std | Mean Precision ± Std | Mean Recall ± Std |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for sc in result.scenarios:
        per_img = sc.defective_metrics.get("per_image", {})

        def _fmt_pair(stat_dict: Mapping[str, Any] | None) -> str:
            if not stat_dict or stat_dict.get("mean") is None:
                return "N/A"
            return f"{stat_dict['mean']:.4f} ± {stat_dict['std']:.4f}"

        lines.append(
            f"| `{sc.scenario}` | "
            f"{_fmt_pair(per_img.get('iou'))} | "
            f"{_fmt_pair(per_img.get('dice'))} | "
            f"{_fmt_pair(per_img.get('precision'))} | "
            f"{_fmt_pair(per_img.get('recall'))} |"
        )

    lines.extend(
        [
            "",
            "## Error Overlay Legend",
            "",
            "- **Green:** True Positive (TP)",
            "- **Red:** False Positive (FP)",
            "- **Yellow:** False Negative (FN)",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_dataset(
    dataset: EvaluationDataset | Path | str,
    *,
    segmenters: (
        Mapping[str, Any]
        | Sequence[Any]
        | SegmenterSpec
        | Callable[[np.ndarray], np.ndarray]
        | None
    ) = None,
    illuminations: Sequence[str] = ("none",),
    illumination_params: Mapping[str, Mapping[str, Any]] | None = None,
    mask_mode: str = "nonzero",
    false_alarm_pixel_threshold: int = 0,
    false_alarm_fpr_threshold: float | None = None,
    output_dir: Path | str | None = None,
    max_contact_rows: int = 24,
) -> EvaluationResult:
    """Evaluate one or more segmentation pipelines across dataset samples and lighting conditions."""
    if false_alarm_pixel_threshold < 0:
        raise ValueError("false_alarm_pixel_threshold must be >= 0")
    if false_alarm_fpr_threshold is not None and not (0.0 <= false_alarm_fpr_threshold <= 1.0):
        raise ValueError("false_alarm_fpr_threshold must be within [0.0, 1.0]")
    if not illuminations:
        raise ValueError("illuminations sequence cannot be empty")

    loaded = (
        dataset
        if isinstance(dataset, EvaluationDataset)
        else load_dataset(dataset, mask_mode=mask_mode)
    )
    specs = normalize_segmenters(segmenters)
    illum_list = [mode.strip().lower() for mode in illuminations]
    multi_illum = len(illum_list) > 1 or illum_list[0] not in ("none", "identity", "clean")
    illum_kw_map = dict(illumination_params or {})

    # Pre-load images and validated ground-truth masks once so illumination and model runs are fair.
    prepared: list[tuple[DatasetSample, np.ndarray, np.ndarray]] = []
    for sample in loaded.samples:
        image_bgr = _read_color_image(sample.image_path)
        if sample.split == "defective":
            assert sample.mask_path is not None
            gt_mask = load_and_validate_mask(
                sample.mask_path, expected_shape=image_bgr.shape[:2], mode=mask_mode
            )
        else:
            gt_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
        prepared.append((sample, image_bgr, gt_mask))

    scenarios: list[ScenarioSummary] = []
    all_records: list[ImageEvalRecord] = []
    scenario_visual_buckets: list[list[dict[str, Any]]] = []

    for spec in specs:
        if prepared:
            # One untimed warm-up pass to exclude first-call FFT/OpenCV buffer allocation overhead.
            _ = _extract_mask_output(spec.fn(prepared[0][1]))

        for illum in illum_list:
            scenario_name = _scenario_label(spec.name, illum, multi_illum)
            extra_illum_kw = dict(illum_kw_map.get(illum, {}))

            if illum == "low_high_gamma" and "gamma" not in extra_illum_kw:
                gamma_pair = tuple(
                    float(g) for g in extra_illum_kw.pop("gamma_pair", (0.50, 2.00))
                )
                sub_passes: list[tuple[str, dict[str, Any]]] = [
                    (f"@gamma={g:g}", {**extra_illum_kw, "gamma": g}) for g in gamma_pair
                ]
                scenario_params = {
                    **dict(spec.params),
                    "illumination_params": {"gamma_pair": list(gamma_pair)},
                }
            else:
                sub_passes = [("", extra_illum_kw)]
                scenario_params = (
                    {**dict(spec.params), "illumination_params": dict(extra_illum_kw)}
                    if extra_illum_kw
                    else dict(spec.params)
                )

            def_tp = def_fp = def_fn = def_tn = 0
            def_ious: list[float] = []
            def_dices: list[float] = []
            def_precs: list[float] = []
            def_recs: list[float] = []

            good_fp = good_tn = 0
            good_fprs: list[float] = []
            good_alarms = 0

            times_ms: list[float] = []
            current_visuals: list[dict[str, Any]] = []

            for suffix, pass_kw in sub_passes:
                for sample, raw_bgr, gt_mask in prepared:
                    eval_sample_id = f"{sample.sample_id}{suffix}"
                    stressed_bgr = apply_illumination_transform(raw_bgr, illum, **pass_kw)

                    t0 = time.perf_counter()
                    raw_pred = _extract_mask_output(spec.fn(stressed_bgr))
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    times_ms.append(elapsed_ms)

                    pred_mask = validate_binary_mask(
                        raw_pred,
                        expected_shape=stressed_bgr.shape[:2],
                        mode="nonzero",
                        source_name=f"{spec.name}({eval_sample_id})",
                    )

                    counts = compute_confusion_counts(gt_mask, pred_mask)
                    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
                    metrics = compute_segmentation_metrics_from_counts(tp, fp, fn, tn)

                    h, w = stressed_bgr.shape[:2]
                    gt_pos = int(np.count_nonzero(gt_mask))
                    pred_pos = int(np.count_nonzero(pred_mask))

                    if sample.split == "defective":
                        def_tp += tp
                        def_fp += fp
                        def_fn += fn
                        def_tn += tn
                        def_ious.append(metrics["iou"])
                        def_dices.append(metrics["dice"])
                        def_precs.append(metrics["precision"])
                        def_recs.append(metrics["recall"])
                        rec_iou: float | None = metrics["iou"]
                        rec_dice: float | None = metrics["dice"]
                        rec_prec: float | None = metrics["precision"]
                        rec_rec: float | None = metrics["recall"]
                        is_alarm: bool | None = None
                        caption_metric = f"IoU={metrics['iou']:.3f} F1={metrics['dice']:.3f}"
                    else:
                        good_fp += fp
                        good_tn += tn
                        good_fprs.append(metrics["fpr"])
                        exceeds_pixels = fp > false_alarm_pixel_threshold
                        exceeds_rate = (
                            True
                            if false_alarm_fpr_threshold is None
                            else (metrics["fpr"] > false_alarm_fpr_threshold)
                        )
                        is_alarm = bool(exceeds_pixels and exceeds_rate)
                        if is_alarm:
                            good_alarms += 1
                        rec_iou = None
                        rec_dice = None
                        rec_prec = None
                        rec_rec = None
                        caption_metric = f"FPR={metrics['fpr']:.5f} alarm={is_alarm}"

                    all_records.append(
                        ImageEvalRecord(
                            scenario=scenario_name,
                            config_name=spec.name,
                            illumination=illum,
                            sample_id=eval_sample_id,
                            split=sample.split,
                            category=sample.category,
                            image_path=str(sample.image_path),
                            mask_path=str(sample.mask_path) if sample.mask_path else "",
                            height=h,
                            width=w,
                            total_pixels=h * w,
                            gt_positive_pixels=gt_pos,
                            pred_positive_pixels=pred_pos,
                            tp=tp,
                            fp=fp,
                            fn=fn,
                            tn=tn,
                            iou=rec_iou,
                            dice=rec_dice,
                            f1=rec_dice,
                            precision=rec_prec,
                            recall=rec_rec,
                            fpr=metrics["fpr"],
                            is_false_alarm=is_alarm,
                            elapsed_ms=elapsed_ms,
                        )
                    )

                    if max_contact_rows <= 0 or len(current_visuals) < max_contact_rows:
                        overlay = render_error_overlay(stressed_bgr, gt_mask, pred_mask)
                        current_visuals.append(
                            {
                                "caption": (
                                    f"{scenario_name} | {eval_sample_id} ({sample.split}) | "
                                    f"{caption_metric}"
                                ),
                                "input": stressed_bgr,
                                "gt_mask": gt_mask,
                                "pred_mask": pred_mask,
                                "overlay": overlay,
                            }
                        )

            num_def = len(def_ious)
            if num_def > 0:
                micro_def = compute_segmentation_metrics_from_counts(
                    def_tp, def_fp, def_fn, def_tn
                )
                defective_summary: dict[str, Any] = {
                    "count": num_def,
                    "tp": def_tp,
                    "fp": def_fp,
                    "fn": def_fn,
                    "tn": def_tn,
                    "micro": {
                        "iou": micro_def["iou"],
                        "dice": micro_def["dice"],
                        "f1": micro_def["f1"],
                        "precision": micro_def["precision"],
                        "recall": micro_def["recall"],
                    },
                    "per_image": {
                        "iou": _summarize_metric_series(def_ious),
                        "dice": _summarize_metric_series(def_dices),
                        "f1": _summarize_metric_series(def_dices),
                        "precision": _summarize_metric_series(def_precs),
                        "recall": _summarize_metric_series(def_recs),
                    },
                }
            else:
                defective_summary = {
                    "count": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "tn": 0,
                    "micro": {
                        "iou": None,
                        "dice": None,
                        "f1": None,
                        "precision": None,
                        "recall": None,
                    },
                    "per_image": {
                        "iou": _summarize_metric_series([]),
                        "dice": _summarize_metric_series([]),
                        "f1": _summarize_metric_series([]),
                        "precision": _summarize_metric_series([]),
                        "recall": _summarize_metric_series([]),
                    },
                }

            num_good = len(good_fprs)
            if num_good > 0:
                good_total_px = good_fp + good_tn
                fpr_stats = _summarize_metric_series(good_fprs)
                good_summary: dict[str, Any] = {
                    "count": num_good,
                    "fp_pixels": good_fp,
                    "tn_pixels": good_tn,
                    "total_pixels": good_total_px,
                    "fpr_micro": float(good_fp / good_total_px) if good_total_px > 0 else 0.0,
                    "fpr_mean": fpr_stats["mean"],
                    "fpr_max": fpr_stats["max"],
                    "false_alarm_count": good_alarms,
                    "false_alarm_rate": float(good_alarms / num_good),
                    "false_alarm_pixel_threshold": false_alarm_pixel_threshold,
                    "false_alarm_fpr_threshold": false_alarm_fpr_threshold,
                }
            else:
                good_summary = {
                    "count": 0,
                    "fp_pixels": 0,
                    "tn_pixels": 0,
                    "total_pixels": 0,
                    "fpr_micro": None,
                    "fpr_mean": None,
                    "fpr_max": None,
                    "false_alarm_count": 0,
                    "false_alarm_rate": None,
                    "false_alarm_pixel_threshold": false_alarm_pixel_threshold,
                    "false_alarm_fpr_threshold": false_alarm_fpr_threshold,
                }

            scenario_visual_buckets.append(current_visuals)
            scenarios.append(
                ScenarioSummary(
                    scenario=scenario_name,
                    config_name=spec.name,
                    illumination=illum,
                    params=scenario_params,
                    num_images=len(times_ms),
                    num_defective=num_def,
                    num_good=num_good,
                    defective_metrics=defective_summary,
                    good_metrics=good_summary,
                    timing_ms=compute_timing_stats(times_ms),
                )
            )

    result = EvaluationResult(
        dataset_source=str(loaded.source),
        num_images=len(loaded.samples),
        num_defective=len(loaded.defective_samples),
        num_good=len(loaded.good_samples),
        scenarios=scenarios,
        per_image=all_records,
    )

    visual_rows = _select_contact_rows(scenario_visual_buckets, max_contact_rows)
    if output_dir is not None:
        write_evaluation_outputs(result, output_dir=output_dir, visual_rows=visual_rows)

    return result


def _select_contact_rows(
    buckets: Sequence[Sequence[dict[str, Any]]],
    max_rows: int,
) -> list[dict[str, Any]]:
    total = sum(len(b) for b in buckets)
    if max_rows <= 0 or total <= max_rows:
        return [row for bucket in buckets for row in bucket]
    selected: list[dict[str, Any]] = []
    max_bucket_len = max((len(b) for b in buckets), default=0)
    for item_idx in range(max_bucket_len):
        for bucket in buckets:
            if item_idx < len(bucket):
                selected.append(bucket[item_idx])
                if len(selected) >= max_rows:
                    return selected
    return selected


# ---------------------------------------------------------------------------
# Command-Line Interface (`python -m surface_defect_cv.eval`)
# ---------------------------------------------------------------------------


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m surface_defect_cv.eval",
        description=(
            "Evaluate surface-defect-cv defect segmentation quantitatively on defective/good datasets "
            "and controlled illumination stress conditions."
        ),
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=None,
        help="dataset directory or manifest.json path",
    )
    parser.add_argument(
        "--dataset",
        dest="dataset_flag",
        type=Path,
        default=None,
        help="dataset directory or manifest.json path (alternative to positional argument)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="explicit manifest.json path",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="optional dataset split name when loading from manifest.json (e.g. 'val' or 'test')",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eval"),
        help="directory where summary JSON, CSV, Markdown report, and contact sheet are saved",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("nonzero", "strict"),
        default="nonzero",
        help="ground-truth mask validation mode: 'nonzero' (>0) or 'strict' (0/255 only)",
    )
    parser.add_argument(
        "--block-size",
        type=cli._odd_integer,
        default=31,
        help="baseline adaptive-threshold odd block size (default: 31)",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=5.0,
        help="baseline local-threshold offset (default: 5.0)",
    )
    parser.add_argument(
        "--kernel-size",
        type=cli._odd_integer,
        default=3,
        help="baseline odd morphology kernel size (default: 3)",
    )
    parser.add_argument(
        "--polarity",
        choices=("dark", "bright"),
        default="dark",
        help="baseline defect contrast polarity (default: dark)",
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default=None,
        help="display name for the cli.py baseline segmenter (default: 'cli_baseline' with --include-ablation, else 'baseline')",
    )
    parser.add_argument(
        "--include-ablation",
        action="store_true",
        help="also evaluate configurations discovered in surface_defect_cv.ablation if available",
    )
    parser.add_argument(
        "--include-ksdd-calibrated",
        action="store_true",
        help="also evaluate the frozen val-calibrated KolektorSDD configuration ('ksdd_val_calibrated')",
    )
    parser.add_argument(
        "--illumination",
        nargs="+",
        choices=SUPPORTED_ILLUMINATION_MODES,
        default=["none"],
        help="illumination conditions to evaluate (default: none)",
    )
    parser.add_argument(
        "--all-illuminations",
        action="store_true",
        help="evaluate clean ('none') plus all controlled illumination stress transforms",
    )
    parser.add_argument(
        "--protocol-illuminations",
        action="store_true",
        help="evaluate the 5 standard protocol scenarios (uniform, linear_gradient, vignette_shadow, low_high_gamma, specular_glare)",
    )
    parser.add_argument(
        "--false-alarm-threshold",
        type=_non_negative_int,
        default=0,
        help="predicted defect pixel count above which a 'good' image triggers a false alarm",
    )
    parser.add_argument(
        "--false-alarm-fpr-threshold",
        type=float,
        default=None,
        help="optional FPR ratio above which a 'good' image triggers a false alarm",
    )
    parser.add_argument(
        "--max-contact-rows",
        type=_non_negative_int,
        default=24,
        help="maximum rows rendered into contact_sheet.png (0 = unlimited, default: 24)",
    )

    args = parser.parse_args(argv)
    if not np.isfinite(args.offset):
        parser.error("--offset must be finite")
    if args.dataset is not None and args.dataset_flag is not None:
        parser.error("pass dataset either positionally or via --dataset, not both")

    chosen_dataset = args.dataset_flag if args.dataset_flag is not None else args.dataset
    if chosen_dataset is None and args.manifest is None:
        parser.error("either a dataset path or --manifest is required")
    args.resolved_dataset = chosen_dataset
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        source = args.resolved_dataset if args.resolved_dataset is not None else args.manifest
        dataset = load_dataset(
            source,
            manifest_path=args.manifest,
            split=args.split,
            mask_mode=args.mask_mode,
        )

        base_name = args.baseline_name or ("cli_baseline" if args.include_ablation else "baseline")
        specs = [
            make_baseline_segmenter(
                name=base_name,
                block_size=args.block_size,
                offset=args.offset,
                kernel_size=args.kernel_size,
                polarity=args.polarity,
            )
        ]
        if args.include_ablation:
            ablation_specs = discover_ablation_segmenters()
            existing_names = {s.name for s in specs}
            for ab_spec in ablation_specs:
                if ab_spec.name not in existing_names:
                    specs.append(ab_spec)
                    existing_names.add(ab_spec.name)

        if args.include_ksdd_calibrated:
            ablation_mod = importlib.import_module("surface_defect_cv.ablation")
            cal_cfg = ablation_mod.AblationConfig(**KSDD_VAL_CALIBRATED_PARAMS)
            existing_names = {s.name for s in specs}
            if "ksdd_val_calibrated" not in existing_names:
                specs.extend(normalize_segmenters({"ksdd_val_calibrated": cal_cfg}))

        if args.protocol_illuminations:
            illuminations = list(PROTOCOL_ILLUMINATION_SCENARIOS)
        elif args.all_illuminations:
            illuminations = list(ALL_ILLUMINATION_MODES)
        else:
            illuminations = list(args.illumination)

        result = evaluate_dataset(
            dataset,
            segmenters=specs,
            illuminations=illuminations,
            mask_mode=args.mask_mode,
            false_alarm_pixel_threshold=args.false_alarm_threshold,
            false_alarm_fpr_threshold=args.false_alarm_fpr_threshold,
            output_dir=args.output_dir,
            max_contact_rows=args.max_contact_rows,
        )
    except (FileNotFoundError, ValueError, OSError, TypeError) as exc:
        print(f"surface-defect-cv.eval: error: {exc}", file=sys.stderr)
        return 2

    print(f"Summary JSON: {result.output_files['summary_json']}")
    print(f"Per-image CSV: {result.output_files['per_image_csv']}")
    print(f"Markdown report: {result.output_files['report_md']}")
    print(f"Contact sheet: {result.output_files['contact_sheet_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
