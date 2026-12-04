"""Backward-compatibility shim for :mod:`surface_defect_cv.cli`."""

from __future__ import annotations

from surface_defect_cv import cli as _impl
from surface_defect_cv.cli import main, process_image, segment_defects

__all__ = ["main", "process_image", "segment_defects"]


def __getattr__(name: str):
    return getattr(_impl, name)


if __name__ == "__main__":
    raise SystemExit(main())
