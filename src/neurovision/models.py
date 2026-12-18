"""Model factory and checkpoint helpers."""
from __future__ import annotations

import inspect
from pathlib import Path

import torch
import torch.nn as nn

from .constants import REGIONS

ARCHITECTURES = ("segresnet", "unet3d", "dynunet", "swinunetr")


def build_model(cfg: dict, in_channels: int | None = None, out_channels: int = len(REGIONS)) -> nn.Module:
    """Build a 3D segmentation network with `out_channels` sigmoid outputs [TC, WT, ET]."""
    m, d = cfg["model"], cfg["data"]
    in_channels = in_channels or len(d["modalities"])
    arch = m["arch"].lower()
    roi = tuple(d["roi_size"])

    if arch == "segresnet":
        from monai.networks.nets import SegResNet
        return SegResNet(spatial_dims=3, init_filters=m.get("init_filters", 16),
                         in_channels=in_channels, out_channels=out_channels,
                         dropout_prob=m.get("dropout", 0.2),
                         blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1))

    if arch == "unet3d":
        from monai.networks.nets import UNet
        from monai.networks.layers import Norm
        return UNet(spatial_dims=3, in_channels=in_channels, out_channels=out_channels,
                    channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
                    num_res_units=2, norm=Norm.INSTANCE, dropout=m.get("dropout", 0.0))

    if arch == "dynunet":
        # nnU-Net-style network: residual blocks, instance norm, deep supervision.
        from monai.networks.nets import DynUNet
        if any(s % 16 for s in roi):
            raise ValueError(f"roi_size {roi} must be divisible by 16 for dynunet.")
        strides = [[1, 1, 1]] + [[2, 2, 2]] * 4
        kernels = [[3, 3, 3]] * 5
        return DynUNet(spatial_dims=3, in_channels=in_channels, out_channels=out_channels,
                       kernel_size=kernels, strides=strides, upsample_kernel_size=strides[1:],
                       norm_name=("INSTANCE", {"affine": True}), dropout=m.get("dropout") or None,
                       deep_supervision=True, deep_supr_num=2, res_block=True)

    if arch == "swinunetr":
        from monai.networks.nets import SwinUNETR
        kwargs = dict(in_channels=in_channels, out_channels=out_channels,
                      feature_size=m.get("feature_size", 48), use_checkpoint=True)
        if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:
            kwargs["img_size"] = roi
        return SwinUNETR(**kwargs)

    raise ValueError(f"Unknown architecture '{arch}'. Options: {ARCHITECTURES}")


def save_checkpoint(path: str | Path, model, optimizer=None, scheduler=None, scaler=None,
                    epoch: int = 0, best_metric: float = -1.0, cfg: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "cfg": cfg,
    }, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            f"Could not load '{path}' with weights_only=True ({e}). Only load checkpoints "
            "produced by this project or that you trust."
        ) from e
