"""Command-line entry points: nv-prepare, nv-download-msd, nv-train, nv-evaluate, nv-infer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .constants import DISCLAIMER


def prepare_main(argv=None):
    from .prepare import convert_msd, discover_cases, make_splits
    ap = argparse.ArgumentParser(description="Scan a dataset and write train/val/test splits.")
    ap.add_argument("--root", required=True, help="Folder with one sub-folder per case (BraTS layout).")
    ap.add_argument("--format", choices=["brats", "msd"], default="brats",
                    help="'msd' first converts Task01_BrainTumour 4D files to per-modality NIfTI.")
    ap.add_argument("--converted-dir", default="data/processed/msd_converted")
    ap.add_argument("--out", default="data/splits.json")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    root = Path(a.root)
    if a.format == "msd":
        n = convert_msd(root, a.converted_dir)
        print(f"Converted {n} MSD cases -> {a.converted_dir}")
        root = Path(a.converted_dir)
    cases = discover_cases(root)
    splits = make_splits(cases, a.val_frac, a.test_frac, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(splits, indent=2))
    print(f"Wrote {a.out}: {splits['meta']['counts']}")
    if a.format == "msd":
        print("Remember to set data.label_scheme: msd in your config.")


def download_msd_main(argv=None):
    ap = argparse.ArgumentParser(description="Download MSD Task01_BrainTumour via MONAI (~7 GB).")
    ap.add_argument("--root-dir", default="data/raw/msd")
    a = ap.parse_args(argv)
    from monai.apps import DecathlonDataset
    DecathlonDataset(root_dir=a.root_dir, task="Task01_BrainTumour", section="training",
                     download=True, cache_rate=0.0, transform=None)
    print(f"Downloaded to {a.root_dir}/Task01_BrainTumour. Next: "
          f"nv-prepare --format msd --root {a.root_dir}/Task01_BrainTumour")


def _cfg_from_args(a):
    from .config import apply_overrides, load_config
    return apply_overrides(load_config(a.config), a.set)


def train_main(argv=None):
    ap = argparse.ArgumentParser(description="Train a segmentation model.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", default=None, help="Path to last.pt to resume from.")
    a = ap.parse_args(argv)
    from .training import train
    out = train(_cfg_from_args(a), a.device, a.resume)
    print(f"Done. Checkpoints and logs in {out}")


def infer_main(argv=None):
    ap = argparse.ArgumentParser(description="Run inference on one case and save outputs.")
    ap.add_argument("--checkpoint", required=True)
    for m in ("t1", "t1ce", "t2", "flair"):
        ap.add_argument(f"--{m}")
    ap.add_argument("--out-dir", default="reports/infer")
    ap.add_argument("--case-id", default="case")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-component-voxels", type=int, default=0)
    ap.add_argument("--export-3d", action="store_true", help="Also write an interactive HTML + OBJ mesh.")
    a = ap.parse_args(argv)

    import numpy as np
    from .inference import Predictor
    from .io import save_nifti
    from .volumetrics import compute_volumetrics

    print(DISCLAIMER)
    paths = {m: getattr(a, m) for m in ("t1", "t1ce", "t2", "flair") if getattr(a, m)}
    pred = Predictor(a.checkpoint, a.device)
    res = pred.predict(paths, case_id=a.case_id, threshold=a.threshold,
                       min_component_voxels=a.min_component_voxels)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_nifti(res.label_map, res.affine, out / f"{a.case_id}_pred_seg.nii.gz")
    brain = (res.image != 0).any(0)
    report = compute_volumetrics(res.regions, res.spacing, res.affine, brain)
    report.update({"case_id": a.case_id, "checkpoint": a.checkpoint, "label_scheme": res.label_scheme,
                   "modalities_supplied": res.present, "warnings": res.warnings, "disclaimer": DISCLAIMER})
    (out / f"{a.case_id}_report.json").write_text(json.dumps(report, indent=2))
    if a.export_3d:
        from .viz3d import build_3d_figure, build_meshes, export_obj
        fig = build_3d_figure(res.regions, res.spacing, brain, title=a.case_id)
        fig.write_html(str(out / f"{a.case_id}_3d.html"), include_plotlyjs="cdn")
        export_obj(build_meshes(res.regions, res.spacing), out / f"{a.case_id}_tumor.obj")
    wt = report["regions"]["WT"]["volume_ml"]
    print(f"Saved results to {out}  (whole-tumor volume: {wt:.2f} mL)")


def evaluate_main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on a labelled split.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out-dir", default="reports/eval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--min-component-voxels", type=int, default=0)
    a = ap.parse_args(argv)

    import pandas as pd
    from tqdm import tqdm
    from .dataset import load_splits
    from .inference import Predictor
    from .metrics import evaluate_regions, summarize

    pred = Predictor(a.checkpoint, a.device)
    cases = load_splits(a.splits)[a.split][: a.max_cases]
    rows = []
    for c in tqdm(cases, desc=f"evaluating {a.split}"):
        res = pred.predict(c["images"], label_path=c["label"], case_id=c["id"],
                           overlap=pred.cfg["val"]["overlap"],
                           sw_batch_size=pred.cfg["val"]["sw_batch_size"],
                           threshold=pred.cfg["val"]["threshold"],
                           min_component_voxels=a.min_component_voxels)
        for region, m in evaluate_regions(res.regions, res.gt_regions, res.spacing).items():
            rows.append({"case": c["id"], "region": region, **m})
    df = pd.DataFrame(rows)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"per_case_{a.split}.csv", index=False)
    summ = summarize(df)
    summ.to_csv(out / f"summary_{a.split}.csv")
    print(summ.round(4).to_string())
    print(f"\nWrote {out}/per_case_{a.split}.csv and summary_{a.split}.csv "
          f"(n={len(cases)}, split='{a.split}'). HD95 is NaN when exactly one mask is empty.")
