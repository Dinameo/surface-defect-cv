"""Backward-compatibility shim for :mod:`surface_defect_cv.ablation`."""

from __future__ import annotations

from surface_defect_cv import ablation as _impl
from surface_defect_cv.ablation import *  # noqa: F401,F403

__all__ = list(_impl.__all__)


def __getattr__(name: str):
    return getattr(_impl, name)
