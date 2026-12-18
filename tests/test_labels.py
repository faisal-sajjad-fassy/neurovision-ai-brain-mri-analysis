import numpy as np
import pytest
from neurovision.labels import enforce_hierarchy, label_to_regions, regions_to_label, regions_to_subregions


@pytest.mark.parametrize("scheme,ncr,ed,et", [("brats2021", 1, 2, 4), ("brats2023", 1, 2, 3), ("msd", 2, 1, 3)])
def test_roundtrip(scheme, ncr, ed, et):
    lab = np.zeros((6, 6, 6), np.uint8)
    lab[0:2], lab[2:4], lab[4:6] = ncr, ed, et
    reg = label_to_regions(lab, scheme)
    tc, wt, et_m = reg
    assert (tc == ((lab == ncr) | (lab == et))).all()
    assert (wt == (lab > 0)).all()
    assert (et_m == (lab == et)).all()
    assert (regions_to_label(reg, scheme) == lab).all()


def test_hierarchy_and_subregions():
    r = np.zeros((3, 4, 4, 4), bool)
    r[2, 1, 1, 1] = True                    # ET only -> must pull TC and WT along
    h = enforce_hierarchy(r)
    assert h[0, 1, 1, 1] and h[1, 1, 1, 1]
    sub = regions_to_subregions(h)
    assert sub["ET"].sum() == 1 and sub["NCR"].sum() == 0 and sub["ED"].sum() == 0


def test_unknown_scheme():
    with pytest.raises(ValueError):
        label_to_regions(np.zeros((2, 2, 2)), "nope")
