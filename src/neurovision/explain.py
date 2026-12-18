"""Explainability for 3D segmentation networks.

1. Seg-Grad-CAM (Vinogradova et al., 2020): Grad-CAM where the scalar objective is the sum of the
   region's logits over the voxels of interest (by default the predicted region mask). Shows which
   feature-map activations in a decoder layer drive the segmentation of that region.
2. Modality ablation: zero one input channel at a time and measure how much the predicted region
   changes (Dice against the full-input prediction). Indicates reliance on each MRI sequence.

Both are *model-behaviour* diagnostics. They are not evidence of biological or clinical causality,
and CAM maps are coarse (decoder feature resolution upsampled to the input grid).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import REGIONS
from .metrics import binary_metrics


def resolve_target_layer(model: nn.Module, name: str | None = None) -> nn.Module:
    """Pick a decoder layer near the output. Pass `name` (from model.named_modules()) to override."""
    if name:
        return dict(model.named_modules())[name]
    cls = type(model).__name__
    if cls == "SegResNet":
        return model.up_layers[-1]
    if cls == "DynUNet":
        return model.upsamples[-1]
    if cls == "SwinUNETR":
        return model.decoder1
    convs = [m for m in model.modules() if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d))]
    if len(convs) < 2:
        raise ValueError("Cannot infer a target layer; pass target_layer explicitly.")
    return convs[-2]                       # last feature-producing conv before the output conv


def crop_around(mask: np.ndarray, shape: tuple[int, ...], roi: tuple[int, int, int]):
    """Slices of size `roi` centred on `mask` centroid, clipped to the volume. Returns (slices, pad)."""
    c = np.argwhere(mask).mean(0) if mask.any() else np.array(shape) / 2
    sl, pad = [], []
    for ax in range(3):
        size = min(roi[ax], shape[ax])
        start = int(np.clip(round(c[ax] - size / 2), 0, shape[ax] - size))
        sl.append(slice(start, start + size))
        pad.append(roi[ax] - size)
    return tuple(sl), pad


def _prepare_patch(image: np.ndarray, sl, pad, device):
    patch = torch.as_tensor(image[(slice(None),) + sl]).float().unsqueeze(0)
    if any(pad):
        patch = F.pad(patch, (0, pad[2], 0, pad[1], 0, pad[0]))
    return patch.to(device)


class SegGradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model, self._acts = model, None
        self._h = target_layer.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        self._acts = out[0] if isinstance(out, (tuple, list)) else out

    def close(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, region_idx: int, target_mask: torch.Tensor | None = None):
        """x: (1,C,H,W,D). Returns CAM (H,W,D) in [0,1] as a NumPy array."""
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            if logits.ndim == 6:                       # deep-supervision stack safety net
                logits = logits[:, 0]
            sel = logits[:, region_idx]
            mask = (sel > 0).float() if target_mask is None else target_mask.float()
            if mask.sum() == 0:
                return np.zeros(x.shape[2:], dtype=np.float32)
            objective = (sel * mask).sum() / mask.sum()
            grads = torch.autograd.grad(objective, self._acts)[0]
        w = grads.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((w * self._acts).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max().clamp(min=1e-8)
        return cam.cpu().numpy().astype(np.float32)


def explain_region(model: nn.Module, image: np.ndarray, regions: np.ndarray, region: str,
                   roi: tuple[int, int, int], device, target_layer: str | None = None) -> np.ndarray:
    """Seg-Grad-CAM for one region ('TC'|'WT'|'ET') over a ROI centred on that region.

    Returns a full-size (H,W,D) CAM, zero outside the ROI. Runs in float32 without AMP.
    """
    r = REGIONS.index(region)
    shape = image.shape[1:]
    sl, pad = crop_around(regions[r], shape, roi)
    x = _prepare_patch(image, sl, pad, device)
    layer = resolve_target_layer(model, target_layer)
    cam_engine = SegGradCAM(model, layer)
    try:
        cam = cam_engine(x, r)
    finally:
        cam_engine.close()
    cam = cam[tuple(slice(0, s.stop - s.start) for s in sl)]
    full = np.zeros(shape, dtype=np.float32)
    full[sl] = cam
    return full


@torch.no_grad()
def modality_ablation(model: nn.Module, image: np.ndarray, regions: np.ndarray, modalities: list[str],
                      roi: tuple[int, int, int], device, spacing=(1.0, 1.0, 1.0),
                      threshold: float = 0.5) -> pd.DataFrame:
    """Dice between prediction with all inputs and with one modality zeroed (on a tumor-centred ROI)."""
    model.eval()
    sl, pad = crop_around(regions[1], image.shape[1:], roi)
    x = _prepare_patch(image, sl, pad, device)

    def run(inp):
        out = model(inp)
        if out.ndim == 6:
            out = out[:, 0]
        return (torch.sigmoid(out.float())[0] > threshold).cpu().numpy()

    base = run(x)
    rows = []
    for c, mod in enumerate(modalities):
        xa = x.clone()
        xa[:, c] = 0
        pred = run(xa)
        for i, r in enumerate(REGIONS):
            m = binary_metrics(pred[i], base[i], spacing)
            rows.append({"ablated_modality": mod, "region": r,
                         "dice_vs_full_input": m["dice"], "dice_drop": 1.0 - m["dice"]})
    return pd.DataFrame(rows)
