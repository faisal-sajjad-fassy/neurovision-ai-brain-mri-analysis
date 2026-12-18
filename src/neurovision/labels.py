"""Conversion between dataset label maps and overlapping tumor regions.

All functions are pure NumPy so they can be unit-tested without PyTorch.
"""
from __future__ import annotations

import numpy as np

from .constants import LABEL_SCHEMES


def _scheme(name: str) -> dict:
    if name not in LABEL_SCHEMES:
        raise ValueError(f"Unknown label scheme '{name}'. Options: {list(LABEL_SCHEMES)}")
    return LABEL_SCHEMES[name]


def label_to_regions(label: np.ndarray, scheme: str) -> np.ndarray:
    """Integer label map (...,) -> boolean regions (3, ...) ordered [TC, WT, ET]."""
    s = _scheme(scheme)
    label = np.asarray(label)
    ncr, ed, et = label == s["ncr"], label == s["ed"], label == s["et"]
    tc = ncr | et
    wt = tc | ed
    return np.stack([tc, wt, et], axis=0)


def enforce_hierarchy(regions: np.ndarray) -> np.ndarray:
    """Make regions anatomically consistent: ET subset of TC subset of WT."""
    tc, wt, et = (regions[i].astype(bool) for i in range(3))
    tc = tc | et
    wt = wt | tc
    return np.stack([tc, wt, et], axis=0)


def regions_to_subregions(regions: np.ndarray) -> dict[str, np.ndarray]:
    """[TC, WT, ET] -> exclusive masks {'NCR', 'ED', 'ET'}."""
    tc, wt, et = (regions[i].astype(bool) for i in range(3))
    return {"NCR": tc & ~et, "ED": wt & ~tc, "ET": et}


def regions_to_label(regions: np.ndarray, scheme: str) -> np.ndarray:
    """[TC, WT, ET] -> integer label map using the dataset's label convention."""
    s = _scheme(scheme)
    sub = regions_to_subregions(enforce_hierarchy(regions))
    out = np.zeros(regions.shape[1:], dtype=np.uint8)
    out[sub["ED"]] = s["ed"]
    out[sub["NCR"]] = s["ncr"]
    out[sub["ET"]] = s["et"]
    return out
