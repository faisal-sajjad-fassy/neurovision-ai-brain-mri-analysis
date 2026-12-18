"""MONAI transform pipelines shared by training, validation and inference."""
from __future__ import annotations

import numpy as np
import torch
from monai import transforms as T
from monai.transforms import MapTransform, RandomizableTransform

from .constants import MODALITIES
from .labels import label_to_regions


def _nonzero(x):
    """Foreground selector (module-level so it is picklable by DataLoader workers).

    After z-scoring brain voxels can be negative, so `x > 0` would be wrong.
    """
    return x != 0


class LabelToRegionsd(MapTransform):
    """Integer label (1,H,W,D) -> float32 multi-channel regions (3,H,W,D) [TC, WT, ET]."""

    def __init__(self, keys, scheme: str, allow_missing_keys: bool = False):
        super().__init__(keys, allow_missing_keys)
        self.scheme = scheme

    def __call__(self, data):
        d = dict(data)
        for k in self.key_iterator(d):
            lab = d[k]
            arr = lab.detach().cpu().numpy() if isinstance(lab, torch.Tensor) else np.asarray(lab)
            arr = np.rint(arr[0]).astype(np.int16)
            d[k] = torch.from_numpy(label_to_regions(arr, self.scheme).astype(np.float32))
        return d


class ConcatModalitiesd(MapTransform):
    """Stack per-modality (1,H,W,D) tensors into one (C,H,W,D) 'image' in canonical order.

    Modalities absent from the sample are filled with zeros (the network was trained on
    all modalities unless `modality_dropout` was used; expect degraded behaviour).
    """

    def __init__(self, modalities, out_key: str = "image"):
        super().__init__(list(modalities), allow_missing_keys=True)
        self.modalities, self.out_key = list(modalities), out_key

    def __call__(self, data):
        d = dict(data)
        present = [m for m in self.modalities if m in d]
        if not present:
            raise ValueError("No MRI modality available in sample.")
        ref = d[present[0]]
        chans = []
        for m in self.modalities:
            if m in d:
                x = d.pop(m)
                if x.shape != ref.shape:
                    raise ValueError(f"Modality '{m}' shape {tuple(x.shape)} differs from "
                                     f"{tuple(ref.shape)}; inputs must be co-registered.")
                chans.append(x)
            else:
                chans.append(torch.zeros_like(ref))
        d[self.out_key] = torch.cat(chans, dim=0)
        return d


class RandModalityDropoutd(RandomizableTransform, MapTransform):
    """With probability `prob`, zero a random subset of channels (never all of them)."""

    def __init__(self, keys=("image",), prob: float = 0.0):
        MapTransform.__init__(self, keys)
        RandomizableTransform.__init__(self, prob)

    def __call__(self, data):
        d = dict(data)
        self.randomize(None)
        if not self._do_transform:
            return d
        for k in self.key_iterator(d):
            img = d[k].clone()
            n = img.shape[0]
            drop = self.R.rand(n) < 0.5
            if drop.all():
                drop[self.R.randint(n)] = False
            img[torch.as_tensor(drop)] = 0
            d[k] = img
        return d


def _head(modalities, with_label, scheme, pixdim):
    img_keys = list(modalities)
    keys = img_keys + (["label"] if with_label else [])
    t = [
        T.LoadImaged(keys=keys, image_only=True, reader="NibabelReader", dtype=np.float32,
                     allow_missing_keys=True),
        T.EnsureChannelFirstd(keys=keys, allow_missing_keys=True),
        T.Orientationd(keys=keys, axcodes="RAS", allow_missing_keys=True),
    ]
    if pixdim:
        mode = ["bilinear"] * len(img_keys) + (["nearest"] if with_label else [])
        t.append(T.Spacingd(keys=keys, pixdim=tuple(pixdim), mode=mode, allow_missing_keys=True))
    if with_label:
        t.append(LabelToRegionsd(keys="label", scheme=scheme))
    t += [
        ConcatModalitiesd(modalities=img_keys),
        T.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    ]
    return t


def get_train_transforms(cfg: dict):
    d, tr = cfg["data"], cfg["train"]
    roi = tuple(d["roi_size"])
    keys = ["image", "label"]
    return T.Compose(
        _head(d["modalities"], True, d["label_scheme"], d.get("pixdim"))
        + [
            T.CropForegroundd(keys=keys, source_key="image", select_fn=_nonzero),
            T.SpatialPadd(keys=keys, spatial_size=roi),
            T.RandSpatialCropd(keys=keys, roi_size=roi, random_size=False),
            T.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            T.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            T.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            T.RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            T.RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
            RandModalityDropoutd(keys=["image"], prob=float(tr.get("modality_dropout", 0.0))),
            T.EnsureTyped(keys=keys, dtype=torch.float32, track_meta=False),
        ]
    )


def get_val_transforms(cfg: dict):
    d = cfg["data"]
    keys = ["image", "label"]
    return T.Compose(
        _head(d["modalities"], True, d["label_scheme"], d.get("pixdim"))
        + [
            T.CropForegroundd(keys=keys, source_key="image", select_fn=_nonzero),
            T.EnsureTyped(keys=keys, dtype=torch.float32, track_meta=False),
        ]
    )


def get_infer_transforms(cfg: dict, present: list[str], with_label: bool = False):
    """Inference pipeline. `present` = modalities actually supplied.

    Output is in RAS orientation (optionally resampled to `pixdim`); `image` keeps its
    MetaTensor so the affine can be used when saving results. No foreground crop is
    applied, so predictions share the grid of the (reoriented) input.
    """
    d = cfg["data"]
    t = _head(d["modalities"], with_label, d["label_scheme"], d.get("pixdim"))
    # `_head` lists every configured modality as a key; absent ones are skipped
    # via allow_missing_keys. Validate user input early:
    unknown = set(present) - set(MODALITIES)
    if unknown:
        raise ValueError(f"Unknown modalities: {unknown}")
    return T.Compose(t)
