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
        prog="surface-defect-cv",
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
    operation_error: BaseException | None = None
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

        try:
            for temporary, destination in staged:
                os.link(temporary, destination)
        except OSError as publication_error:
            raise OSError(
                "output publication failed; one or more outputs may already have "
                f"been published: {publication_error}"
            ) from publication_error
    except BaseException as exc:
        operation_error = exc

    cleanup_errors: list[str] = []
    for temporary, _ in staged:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            cleanup_errors.append(f"{temporary}: {exc}")

    if operation_error is not None:
        if cleanup_errors:
            raise OSError(
                f"{operation_error}; staged temporary-file cleanup also failed: "
                + "; ".join(cleanup_errors)
            ) from operation_error
        raise operation_error
    if cleanup_errors:
        raise OSError("staged temporary-file cleanup failed: " + "; ".join(cleanup_errors))


def segment_defects(image: np.ndarray, block_size: int = 31,
                    offset: float = 5.0, kernel_size: int = 3,
                    polarity: str = "dark") -> np.ndarray:
    """Segment local intensity deviations in a 2D grayscale or 3D BGR uint8 image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy array")
    if image.dtype != np.uint8:
        raise ValueError("Input image must have dtype uint8.")
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("image must be 2D grayscale or 3D BGR")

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
    return mask


def process_image(image_path: Path, output_dir: Path, block_size: int = 31,
                  offset: float = 5.0, kernel_size: int = 3,
                  polarity: str = "dark") -> tuple[Path, Path]:
    source = image_path.expanduser().resolve()
    output = output_dir.expanduser().resolve()
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {source}")
    mask = segment_defects(
        image,
        block_size=block_size,
        offset=offset,
        kernel_size=kernel_size,
        polarity=polarity,
    )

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
        print(f"surface-defect-cv: error: {exc}", file=sys.stderr)
        return 2
    print(f"Mask: {mask}")
    print(f"Overlay: {overlay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
