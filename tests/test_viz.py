import numpy as np
import pytest
from neurovision.viz3d import export_obj, mask_to_mesh


def sphere(n=40, r=10):
    z, y, x = np.ogrid[:n, :n, :n]
    return (x - n / 2) ** 2 + (y - n / 2) ** 2 + (z - n / 2) ** 2 <= r ** 2


def test_mesh_extent_matches_sphere_in_mm():
    v, f = mask_to_mesh(sphere(), spacing=(1.0, 1.0, 2.0), smooth_sigma=0.5)
    assert len(v) > 100 and f.shape[1] == 3
    ext = v.max(0) - v.min(0)
    assert ext[0] == pytest.approx(20, abs=2) and ext[2] == pytest.approx(40, abs=3)  # z spacing 2 mm


def test_empty_mask_gives_none():
    assert mask_to_mesh(np.zeros((10, 10, 10), bool)) is None


def test_obj_export(tmp_path):
    m = mask_to_mesh(sphere())
    p = export_obj({"ET": m}, tmp_path / "x.obj")
    txt = p.read_text()
    assert txt.startswith("o ET") and "\nv " in txt and "\nf " in txt
