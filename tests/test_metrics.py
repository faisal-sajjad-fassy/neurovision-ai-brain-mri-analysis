import numpy as np
import pytest
from neurovision.metrics import binary_metrics, evaluate_regions, hausdorff


def cube(shape=(40, 40, 40), lo=10, hi=20, shift=0):
    m = np.zeros(shape, bool)
    m[lo + shift:hi + shift, lo:hi, lo:hi] = True
    return m


def test_identical():
    m = binary_metrics(cube(), cube())
    assert m["dice"] == m["iou"] == m["precision"] == m["recall"] == 1.0
    assert m["hd"] == 0.0 and m["hd95"] == 0.0


def test_known_overlap():
    a, b = cube(), cube(shift=5)            # half overlap along x
    m = binary_metrics(a, b)
    assert m["dice"] == pytest.approx(0.5)
    assert m["iou"] == pytest.approx(1 / 3)
    assert m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)


def test_hausdorff_shift_and_spacing():
    a, b = cube(), cube(shift=3)
    assert hausdorff(a, b) == pytest.approx(3.0)
    assert hausdorff(a, b, spacing=(2.0, 2.0, 2.0)) == pytest.approx(6.0)
    assert hausdorff(a, b, spacing=(1.0, 1.0, 1.0), percentile=95) <= 3.0


def test_empty_conventions():
    e = np.zeros((10, 10, 10), bool)
    both = binary_metrics(e, e)
    assert both["dice"] == 1.0 and both["hd"] == 0.0
    one = binary_metrics(e, cube((30, 30, 30), 5, 10))
    assert one["dice"] == 0.0 and np.isnan(one["hd95"])


def test_evaluate_regions_keys():
    r = np.stack([cube(), cube(), cube()])
    out = evaluate_regions(r, r)
    assert set(out) == {"TC", "WT", "ET"} and out["WT"]["dice"] == 1.0


def test_against_simpleitk():
    sitk = pytest.importorskip("SimpleITK")
    a, b = cube(), cube(shift=4)
    f = sitk.HausdorffDistanceImageFilter()
    f.Execute(sitk.GetImageFromArray(a.astype(np.uint8)), sitk.GetImageFromArray(b.astype(np.uint8)))
    assert hausdorff(a, b) == pytest.approx(f.GetHausdorffDistance(), abs=1e-3)
