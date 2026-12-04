"""Single-image illumination normalization and local-threshold segmentation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np


def _odd_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 1 or number % 2 == 0:
        raise argparse.ArgumentTypeError("must be a positive odd integer")
    return number


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="dinameo",
        description="Normalize illumination and segment local intensity deviations in one image.",
    )
    parser.add_argument("image", type=Path, help="input product image")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--block-size", type=_odd_integer, default=31,
                        help="odd adaptive-threshold neighborhood size (default: 31)")
    parser.add_argument("--offset", type=float, default=5.0,
                        help="local-threshold offset (default: 5)")
    parser.add_argument("--kernel-size", type=_odd_integer, default=3,
                        help="odd morphology kernel size (default: 3)")
    parser.add_argument("--polarity", choices=("dark", "bright"), default="dark",
                        help="which local intensity deviations to include (default: dark)")
    args = parser.parse_args(argv)
    if not np.isfinite(args.offset):
        parser.error("--offset must be finite")
    return args


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    # Estimate broad illumination variation using a smooth background field.
    sigma = max(3.0, min(height, width) / 8.0)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    safe_background = np.maximum(background, 1.0)
    normalized = gray.astype(np.float32) / safe_background * 127.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def _write_and_publish(mask: np.ndarray, overlay: np.ndarray,
                       mask_path: Path, overlay_path: Path) -> None:
    """Stage PNGs, then publish without replacing existing paths."""
    staged: list[tuple[Path, Path]] = []
    published: list[tuple[Path, tuple[int, int]]] = []
    try:
        for image, destination in ((mask, mask_path), (overlay, overlay_path)):
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise OSError(f"could not encode output: {destination}")
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.stem}.", suffix=".tmp.png", dir=destination.parent
            )
            temporary = Path(temporary_name)
            staged.append((temporary, destination))
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded.tobytes())

        for temporary, destination in staged:
            temp_stat = temporary.stat()
            os.link(temporary, destination)
            published.append((destination, (temp_stat.st_dev, temp_stat.st_ino)))
    except BaseException as publication_error:
        rollback_errors: list[str] = []
        for destination, identity in reversed(published):
            try:
                current = destination.stat()
                if (current.st_dev, current.st_ino) == identity:
                    destination.unlink()
            except FileNotFoundError:
                pass
            except OSError as rollback_error:
                rollback_errors.append(f"{destination}: {rollback_error}")
        if rollback_errors:
            details = "; ".join(rollback_errors)
            raise OSError(
                f"publication failed ({publication_error}); rollback also failed: {details}"
            ) from publication_error
        raise
    finally:
        for temporary, _ in staged:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def process_image(image_path: Path, output_dir: Path, block_size: int = 31,
                  offset: float = 5.0, kernel_size: int = 3,
                  polarity: str = "dark") -> tuple[Path, Path]:
    source = image_path.expanduser().resolve()
    output = output_dir.expanduser().resolve()
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {source}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if block_size < 3 or block_size % 2 == 0 or block_size > min(gray.shape):
        raise ValueError("--block-size must be odd, at least 3, and no larger than the image's shorter side")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("--kernel-size must be a positive odd integer")
    if kernel_size > min(gray.shape):
        raise ValueError(
            f"--kernel-size cannot exceed the image's shorter side ({min(gray.shape)})"
        )
    if not np.isfinite(offset):
        raise ValueError("--offset must be finite")
    if polarity not in ("dark", "bright"):
        raise ValueError("--polarity must be dark or bright")

    normalized = _normalize_illumination(gray)
    threshold_type = cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
    threshold_offset = offset if polarity == "dark" else -offset
    mask = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, threshold_type,
        block_size, threshold_offset,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    output.mkdir(parents=True, exist_ok=True)
    mask_path = output / f"{source.stem}_mask.png"
    overlay_path = output / f"{source.stem}_overlay.png"
    resolved_targets = {mask_path.resolve(), overlay_path.resolve()}
    if source in resolved_targets:
        raise ValueError("output path would overwrite the source image")
    existing = [path for path in (mask_path, overlay_path) if path.exists()]
    if existing:
        raise FileExistsError("output already exists: " + ", ".join(str(path) for path in existing))

    color = np.zeros_like(image)
    color[:, :] = (0, 220, 0)
    blended = cv2.addWeighted(image, 0.68, color, 0.32, 0)
    overlay = np.where(mask[:, :, None] > 0, blended, image)
    _write_and_publish(mask, overlay, mask_path, overlay_path)
    return mask_path, overlay_path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        mask, overlay = process_image(
            args.image, args.output_dir, args.block_size, args.offset,
            args.kernel_size, args.polarity,
        )
    except (ValueError, FileExistsError, OSError) as exc:
        print(f"dinameo: error: {exc}", file=sys.stderr)
        return 2
    print(f"Mask: {mask}")
    print(f"Overlay: {overlay}")
    return 0
