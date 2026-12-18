"""Post-processing of binary region predictions."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .labels import enforce_hierarchy


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    if min_voxels <= 1 or not mask.any():
        return mask
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[lab]


def postprocess_regions(regions: np.ndarray, min_wt_voxels: int = 0) -> np.ndarray:
    """Enforce ET<=TC<=WT and drop whole-tumor components smaller than `min_wt_voxels`.

    Sub-regions are clipped to the surviving whole-tumor mask.
    """
    tc, wt, et = enforce_hierarchy(regions)
    wt = remove_small_components(wt, min_wt_voxels)
    tc &= wt
    et &= tc
    return np.stack([tc, wt, et], axis=0)
