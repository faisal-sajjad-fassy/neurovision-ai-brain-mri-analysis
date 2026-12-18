"""Volumetric analysis and lesion-level region composition.

Everything here is *descriptive*: it measures what a segmentation contains. It
makes no statement about tumor type, grade, or prognosis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .labels import enforce_hierarchy, regions_to_subregions

_STRUCT26 = np.ones((3, 3, 3), dtype=bool)


def _voxel_volume_mm3(spacing) -> float:
    return float(np.prod(spacing))


def _centroid_mm(mask, spacing, affine=None):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    c = idx.mean(0)
    if affine is not None:
        return [float(v) for v in (np.asarray(affine) @ np.append(c, 1.0))[:3]]
    return [float(v) for v in c * np.asarray(spacing)]


def _extent_mm(mask, spacing):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    return [float(v) for v in (idx.max(0) - idx.min(0) + 1) * np.asarray(spacing)]


def _region_stats(mask, spacing, affine=None):
    vv = _voxel_volume_mm3(spacing)
    n = int(mask.sum())
    lab, ncomp = ndi.label(mask, structure=_STRUCT26)
    largest = int(np.bincount(lab.ravel())[1:].max()) if ncomp else 0
    return {
        "voxels": n,
        "volume_ml": n * vv / 1000.0,
        "n_components": int(ncomp),
        "largest_component_ml": largest * vv / 1000.0,
        "extent_mm_xyz": _extent_mm(mask, spacing),
        "centroid_mm": _centroid_mm(mask, spacing, affine),
    }


def estimate_laterality(wt_mask: np.ndarray, brain_mask: np.ndarray | None = None) -> dict:
    """Approximate left/right split of the whole tumor around the brain's x-midline.

    Assumes array axis 0 runs left->right (RAS orientation, guaranteed by this
    project's preprocessing). Heuristic only: the midline is the centre of the
    brain bounding box, not an anatomical midsagittal plane.
    """
    if not wt_mask.any():
        return {"left_fraction": None, "right_fraction": None}
    ref = brain_mask if brain_mask is not None and brain_mask.any() else np.ones_like(wt_mask)
    xs = np.argwhere(ref)[:, 0]
    mid = (xs.min() + xs.max()) / 2.0
    tx = np.argwhere(wt_mask)[:, 0]
    right = float((tx > mid).mean())
    return {"left_fraction": 1.0 - right, "right_fraction": right}


def compute_volumetrics(regions: np.ndarray, spacing, affine=None,
                        brain_mask: np.ndarray | None = None,
                        max_lesions: int = 10) -> dict:
    """Volumetric report from [TC, WT, ET] boolean regions (3, H, W, D)."""
    regions = enforce_hierarchy(regions)
    tc, wt, et = regions
    sub = regions_to_subregions(regions)
    vv = _voxel_volume_mm3(spacing)

    report = {
        "voxel_spacing_mm": [float(s) for s in spacing],
        "voxel_volume_mm3": vv,
        "regions": {
            "WT": _region_stats(wt, spacing, affine),
            "TC": _region_stats(tc, spacing, affine),
            "ET": _region_stats(et, spacing, affine),
            "NCR": _region_stats(sub["NCR"], spacing, affine),
            "ED": _region_stats(sub["ED"], spacing, affine),
        },
    }
    wt_v, tc_v = float(wt.sum()), float(tc.sum())
    report["composition"] = {
        "ET_fraction_of_TC": float(et.sum() / tc_v) if tc_v else None,
        "NCR_fraction_of_TC": float(sub["NCR"].sum() / tc_v) if tc_v else None,
        "TC_fraction_of_WT": float(tc_v / wt_v) if wt_v else None,
        "ED_fraction_of_WT": float(sub["ED"].sum() / wt_v) if wt_v else None,
    }
    if wt_v:
        vols = {k: float(sub[k].sum()) for k in ("NCR", "ED", "ET")}
        report["dominant_subregion"] = max(vols, key=vols.get)
    else:
        report["dominant_subregion"] = None
    report["laterality_approx"] = estimate_laterality(wt, brain_mask)
    report["lesions"] = lesion_table(regions, spacing, affine, max_lesions)
    return report


def lesion_table(regions: np.ndarray, spacing, affine=None, max_lesions: int = 10) -> list[dict]:
    """Per connected whole-tumor component: size, location and sub-region composition."""
    tc, wt, et = enforce_hierarchy(regions)
    sub = regions_to_subregions(np.stack([tc, wt, et]))
    lab, n = ndi.label(wt, structure=_STRUCT26)
    vv = _voxel_volume_mm3(spacing)
    rows = []
    for i in range(1, n + 1):
        comp = lab == i
        tot = int(comp.sum())
        rows.append({
            "lesion_id": i,
            "volume_ml": tot * vv / 1000.0,
            "centroid_mm": _centroid_mm(comp, spacing, affine),
            "extent_mm_xyz": _extent_mm(comp, spacing),
            "NCR_fraction": float((comp & sub["NCR"]).sum() / tot),
            "ED_fraction": float((comp & sub["ED"]).sum() / tot),
            "ET_fraction": float((comp & sub["ET"]).sum() / tot),
        })
    rows.sort(key=lambda r: r["volume_ml"], reverse=True)
    for rank, r in enumerate(rows, 1):
        r["lesion_id"] = rank
    return rows[:max_lesions]


def volumetrics_dataframe(report: dict) -> pd.DataFrame:
    rows = []
    wt_v = report["regions"]["WT"]["volume_ml"]
    for name in ("WT", "TC", "NCR", "ED", "ET"):
        r = report["regions"][name]
        rows.append({
            "region": name,
            "volume_mL": round(r["volume_ml"], 3),
            "voxels": r["voxels"],
            "% of WT": round(100 * r["volume_ml"] / wt_v, 1) if wt_v else None,
            "components": r["n_components"],
            "largest_component_mL": round(r["largest_component_ml"], 3),
        })
    return pd.DataFrame(rows)
