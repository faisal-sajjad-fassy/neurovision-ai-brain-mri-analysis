import numpy as np
import pytest
from neurovision.postprocess import postprocess_regions
from neurovision.volumetrics import compute_volumetrics, volumetrics_dataframe


def make_regions():
    shape = (40, 40, 40)
    wt = np.zeros(shape, bool); tc = wt.copy(); et = wt.copy()
    wt[10:20, 10:20, 10:20] = True          # 1000 voxels
    tc[12:18, 12:18, 12:18] = True          # 216
    et[14:16, 14:16, 14:16] = True          # 8
    return np.stack([tc, wt, et])


def test_volumes_and_composition():
    rep = compute_volumetrics(make_regions(), spacing=(1.0, 1.0, 2.0))
    assert rep["voxel_volume_mm3"] == 2.0
    assert rep["regions"]["WT"]["volume_ml"] == pytest.approx(1000 * 2 / 1000)
    assert rep["regions"]["ET"]["voxels"] == 8
    assert rep["regions"]["NCR"]["voxels"] == 216 - 8
    assert rep["regions"]["ED"]["voxels"] == 1000 - 216
    assert rep["composition"]["ED_fraction_of_WT"] == pytest.approx(0.784)
    assert rep["dominant_subregion"] == "ED"
    assert len(rep["lesions"]) == 1
    assert volumetrics_dataframe(rep).shape[0] == 5


def test_empty_case():
    rep = compute_volumetrics(np.zeros((3, 10, 10, 10), bool), (1, 1, 1))
    assert rep["regions"]["WT"]["voxels"] == 0 and rep["dominant_subregion"] is None


def test_laterality():
    r = make_regions()
    brain = np.zeros(r.shape[1:], bool); brain[5:25, 5:35, 5:35] = True   # midline x = 14.5 -> tumor (x 10..19) splits 50/50
    rep = compute_volumetrics(r, (1, 1, 1), brain_mask=brain)
    assert rep["laterality_approx"]["left_fraction"] == pytest.approx(0.5)


def test_postprocess_removes_small_islands():
    r = make_regions().copy()
    r[1, 30, 30, 30] = True                  # isolated single voxel
    out = postprocess_regions(r, min_wt_voxels=10)
    assert not out[1, 30, 30, 30] and out[1].sum() == 1000
