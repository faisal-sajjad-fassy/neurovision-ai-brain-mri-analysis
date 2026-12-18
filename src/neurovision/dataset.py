"""Datasets and dataloaders built from the splits file."""
from __future__ import annotations

import json
from pathlib import Path

from monai.data import CacheDataset, DataLoader, Dataset

from .transforms import get_train_transforms, get_val_transforms


def load_splits(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `nv-prepare` first (see README).")
    return json.loads(p.read_text())


def make_datalist(cases: list[dict], modalities: list[str]) -> list[dict]:
    out = []
    for c in cases:
        missing = [m for m in modalities if m not in c["images"]]
        if missing:
            raise KeyError(f"Case {c['id']} lacks modalities {missing}")
        item = {m: c["images"][m] for m in modalities}
        item["label"] = c["label"]
        item["id"] = c["id"]
        out.append(item)
    return out


def _dataset(data, transform, cache_rate, num_workers):
    if cache_rate > 0:
        return CacheDataset(data, transform, cache_rate=cache_rate, num_workers=max(num_workers, 1))
    return Dataset(data, transform)


def get_dataloaders(cfg: dict, splits: dict | None = None):
    d, tr = cfg["data"], cfg["train"]
    splits = splits or load_splits(d["splits_file"])
    mods = d["modalities"]
    train_ds = _dataset(make_datalist(splits["train"], mods), get_train_transforms(cfg),
                        d.get("cache_rate", 0.0), d["num_workers"])
    val_ds = _dataset(make_datalist(splits["val"], mods), get_val_transforms(cfg),
                      d.get("cache_rate", 0.0), d["num_workers"])
    pin = True
    train_loader = DataLoader(train_ds, batch_size=tr["batch_size"], shuffle=True,
                              num_workers=d["num_workers"], pin_memory=pin,
                              persistent_workers=d["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=d["num_workers"], pin_memory=pin)
    return train_loader, val_loader
