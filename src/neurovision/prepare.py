"""Dataset preparation: scan BraTS-style folders, convert MSD, write train/val/test splits."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .constants import MODALITIES, MODALITY_SUFFIXES, MSD_MODALITY_MAP, SEG_SUFFIXES

_EXT = (".nii.gz", ".nii")


def _split_name(fname: str):
    for ext in _EXT:
        if fname.endswith(ext):
            return fname[: -len(ext)], ext
    return None, None


def discover_cases(root: str | Path, require_label: bool = True) -> list[dict]:
    """Find cases laid out as <root>/<case_id>/<case_id>_<suffix>.nii[.gz].

    Works for BraTS 2021 (t1, t1ce, t2, flair, seg) and BraTS 2023 (t1n, t1c, t2w, t2f, seg),
    and for output of `convert_msd`.
    """
    root = Path(root)
    cases = []
    for case_dir in sorted(p for p in root.rglob("*") if p.is_dir()):
        files = {}
        for f in case_dir.iterdir():
            if f.name.startswith("."):
                continue
            stem, ext = _split_name(f.name)
            if stem is None or "_" not in stem:
                continue
            suffix = stem.rsplit("_", 1)[1].lower()
            files[suffix] = f
        images = {}
        for m in MODALITIES:
            for suf in MODALITY_SUFFIXES[m]:
                if suf in files:
                    images[m] = str(files[suf].resolve())
                    break
        label = next((str(files[s].resolve()) for s in SEG_SUFFIXES if s in files), None)
        if len(images) == len(MODALITIES) and (label or not require_label):
            cases.append({"id": case_dir.name, "images": images, "label": label})
    return cases


def convert_msd(msd_root: str | Path, out_dir: str | Path) -> int:
    """Split MSD Task01_BrainTumour 4D volumes into per-modality NIfTI files.

    Modality order is read from dataset.json (FLAIR, T1w, t1gd, T2w) and mapped to the
    canonical names. Labels (1=edema, 2=non-enhancing, 3=enhancing) are copied unchanged;
    use `label_scheme: msd` in the config.
    """
    import nibabel as nib

    msd_root, out_dir = Path(msd_root), Path(out_dir)
    meta = json.loads((msd_root / "dataset.json").read_text())
    order = [MSD_MODALITY_MAP[meta["modality"][str(i)].lower()] for i in range(len(meta["modality"]))]
    n = 0
    for item in meta["training"]:
        img_path = msd_root / item["image"]
        lab_path = msd_root / item["label"]
        case = re.sub(r"\.nii(\.gz)?$", "", img_path.name)
        img = nib.load(str(img_path))
        data = img.get_fdata(dtype="float32")
        case_dir = out_dir / case
        case_dir.mkdir(parents=True, exist_ok=True)
        for c, mod in enumerate(order):
            nib.save(nib.Nifti1Image(data[..., c], img.affine, img.header),
                     str(case_dir / f"{case}_{mod}.nii.gz"))
        lab = nib.load(str(lab_path))
        nib.save(nib.Nifti1Image(lab.get_fdata().astype("uint8"), lab.affine),
                 str(case_dir / f"{case}_seg.nii.gz"))
        n += 1
    return n


def make_splits(cases: list[dict], val_frac: float = 0.1, test_frac: float = 0.1,
                seed: int = 42) -> dict:
    """Case-level random split. For BraTS one case == one patient scan."""
    if not cases:
        raise ValueError("No complete cases found. Check the dataset root and file naming.")
    ids = sorted(c["id"] for c in cases)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val, n_test = int(round(len(ids) * val_frac)), int(round(len(ids) * test_frac))
    test_ids = set(ids[:n_test])
    val_ids = set(ids[n_test:n_test + n_val])
    by_id = {c["id"]: c for c in cases}
    splits = {"train": [], "val": [], "test": []}
    for i in sorted(ids):
        key = "test" if i in test_ids else "val" if i in val_ids else "train"
        splits[key].append(by_id[i])
    splits["meta"] = {"seed": seed, "val_frac": val_frac, "test_frac": test_frac,
                      "counts": {k: len(v) for k, v in splits.items() if k != "meta"}}
    return splits
