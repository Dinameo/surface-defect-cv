"""Backward-compatibility shim for :mod:`surface_defect_cv.eval`."""

from __future__ import annotations

from surface_defect_cv import eval as _impl
from surface_defect_cv.eval import *  # noqa: F401,F403

__all__ = [name for name in dir(_impl) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_impl, name)


if __name__ == "__main__":
    raise SystemExit(_impl.main())
