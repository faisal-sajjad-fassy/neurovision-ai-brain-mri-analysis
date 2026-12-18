"""Requires torch + monai (+ nibabel). Skipped automatically when unavailable."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")

from neurovision.losses import DiceBCELoss, compute_loss
from neurovision.models import build_model
from neurovision.transforms import get_infer_transforms, get_val_transforms

CFG = {"data": {"modalities": ["t1", "t1ce", "t2", "flair"], "label_scheme": "brats2021",
                "roi_size": [32, 32, 32], "pixdim": None},
       "model": {"arch": "segresnet", "dropout": 0.0, "init_filters": 8}, "train": {"modality_dropout": 0.0}}


def _write_case(tmp_path):
    rng = np.random.default_rng(0)
    paths = {}
    for m in CFG["data"]["modalities"]:
        a = np.zeros((40, 40, 40), np.float32); a[8:32, 8:32, 8:32] = rng.normal(100, 10, (24, 24, 24))
        p = tmp_path / f"{m}.nii.gz"; nib.save(nib.Nifti1Image(a, np.eye(4)), str(p)); paths[m] = str(p)
    lab = np.zeros((40, 40, 40), np.uint8); lab[15:25, 15:25, 15:25] = 2; lab[18:22, 18:22, 18:22] = 4
    p = tmp_path / "seg.nii.gz"; nib.save(nib.Nifti1Image(lab, np.eye(4)), str(p))
    return paths, str(p)


def test_pipeline_shapes_and_label_regions(tmp_path):
    paths, seg = _write_case(tmp_path)
    out = get_val_transforms(CFG)({**paths, "label": seg})
    assert out["image"].shape[0] == 4 and out["label"].shape[0] == 3
    assert out["label"][1].sum() > out["label"][0].sum() > out["label"][2].sum() > 0


def test_missing_modality_is_zero_filled(tmp_path):
    paths, _ = _write_case(tmp_path)
    out = get_infer_transforms(CFG, ["t1ce", "flair"])({k: paths[k] for k in ("t1ce", "flair")})
    img = torch.as_tensor(out["image"])
    assert img.shape[0] == 4 and img[0].abs().sum() == 0 and img[2].abs().sum() == 0


@pytest.mark.parametrize("arch", ["segresnet", "unet3d"])
def test_forward_and_loss(arch):
    cfg = {**CFG, "model": {**CFG["model"], "arch": arch}}
    net = build_model(cfg)
    x = torch.randn(1, 4, 32, 32, 32)
    y = (torch.rand(1, 3, 32, 32, 32) > 0.9).float()
    out = net(x)
    assert out.shape == (1, 3, 32, 32, 32)
    assert torch.isfinite(compute_loss(DiceBCELoss(), out, y))
