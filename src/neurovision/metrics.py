"""Segmentation metrics: Dice, IoU, precision, recall, Hausdorff (HD, HD95).

Pure NumPy/SciPy; distances are in millimetres when `spacing` is given.

Empty-mask conventions (documented because they affect aggregate scores):
  * prediction and ground truth both empty -> Dice = IoU = precision = recall = 1,
    HD = HD95 = 0
  * exactly one is empty -> Dice = IoU = 0; precision/recall follow their formulas
    (0 where defined); HD/HD95 = `hd_empty` (NaN by default, so the case is
    excluded from nan-aware averages; count such cases separately).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import ndimage as ndi

from .constants import REGIONS


def _bbox(mask: np.ndarray, margin: int = 1):
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def _surface(mask: np.ndarray) -> np.ndarray:
    eroded = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(mask.ndim, 1))
    return mask & ~eroded


def surface_distances(pred: np.ndarray, gt: np.ndarray, spacing=(1.0, 1.0, 1.0)):
    """Return (distances pred-surface -> gt-surface, distances gt-surface -> pred-surface)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    sl = _bbox(pred | gt)               # distances only need the joint bounding box
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndi.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~sp, sampling=spacing)
    return dt_g[sp], dt_p[sg]


def hausdorff(pred, gt, spacing=(1.0, 1.0, 1.0), percentile: float = 100.0,
              empty_value: float = np.nan) -> float:
    """Symmetric Hausdorff distance (percentile=100) or HD95 (percentile=95), in mm."""
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float(empty_value)
    d_pg, d_gp = surface_distances(pred, gt, spacing)
    return float(np.percentile(np.concatenate([d_pg, d_gp]), percentile))


def binary_metrics(pred, gt, spacing=(1.0, 1.0, 1.0), hd_empty: float = np.nan) -> dict:
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    both_empty = (tp + fp + fn) == 0
    dice = 1.0 if both_empty else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if both_empty else tp / (tp + fp + fn)
    if tp + fp > 0:
        precision = tp / (tp + fp)
    else:
        precision = 1.0 if (tp + fn) == 0 else 0.0
    if tp + fn > 0:
        recall = tp / (tp + fn)
    else:
        recall = 1.0 if (tp + fp) == 0 else 0.0
    return {
        "dice": dice, "iou": iou, "precision": precision, "recall": recall,
        "hd": hausdorff(pred, gt, spacing, 100.0, hd_empty),
        "hd95": hausdorff(pred, gt, spacing, 95.0, hd_empty),
        "pred_voxels": tp + fp, "gt_voxels": tp + fn,
    }


def evaluate_regions(pred_regions: np.ndarray, gt_regions: np.ndarray,
                     spacing=(1.0, 1.0, 1.0), names: Iterable[str] = REGIONS) -> dict:
    """Per-region metrics for arrays shaped (3, H, W, D) ordered [TC, WT, ET]."""
    return {n: binary_metrics(pred_regions[i], gt_regions[i], spacing)
            for i, n in enumerate(names)}


def summarize(df):
    """Aggregate a per-case DataFrame (columns: case, region, <metrics>) with nan-aware stats."""
    cols = ["dice", "iou", "precision", "recall", "hd", "hd95"]
    g = df.groupby("region")[cols]
    out = g.agg(["mean", "std", "median"])
    out[("hd95", "n_undefined")] = df.groupby("region")["hd95"].apply(lambda s: int(s.isna().sum()))
    return out
