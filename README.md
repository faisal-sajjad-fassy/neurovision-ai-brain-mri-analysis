# NeuroVision AI — Multimodal Brain MRI Analysis and 3D Tumor Reconstruction

Research toolkit for brain-tumor segmentation on multimodal MRI (T1, T1ce, T2, FLAIR) with
volumetric analysis, 3D surface reconstruction, explainability and an interactive dashboard.
Built on PyTorch, MONAI, NiBabel, SimpleITK and Plotly.

> **Research use only.** This is not a medical device, has not been clinically validated, and
> must not be used for diagnosis, treatment planning or any clinical decision.
> **No trained weights and no performance numbers are shipped.** Every metric you see comes
> from a model *you* train and evaluate on *your* data split (see `docs/RESULTS_TEMPLATE.md`).

## Features

| Area | What is implemented |
|---|---|
| Data | BraTS 2021 / BraTS 2023 folder layouts, Medical Segmentation Decathlon Task01 (converted), seeded case-level splits |
| Modalities | Any subset/order of T1, T1ce, T2, FLAIR via `data.modalities`; zero-fill + optional modality-dropout training for missing sequences |
| Preprocessing | RAS reorientation, optional resampling, per-channel z-score on non-zero voxels, foreground crop; SimpleITK N4 bias correction and resampling helpers for non-BraTS data |
| Models | `segresnet`, `unet3d`, `dynunet` (nnU-Net-style design), `swinunetr` (all MONAI) |
| Outputs | 3 overlapping sigmoid regions: TC, WT, ET → derived exclusive NCR / ED / ET |
| Training | AdamW, warm-up + cosine LR, AMP, grad clipping, sliding-window validation, `best.pt`/`last.pt`, resume, CSV + TensorBoard logs |
| Metrics | Dice, IoU, precision, recall, Hausdorff and HD95 (mm, spacing-aware) with documented empty-mask conventions |
| Region analysis | Per-region volume (mL), voxel counts, extent, centroid, connected lesions with NCR/ED/ET composition, approximate laterality |
| 3D | Marching-cubes meshes per sub-region + brain context surface (Plotly), OBJ export, slice and orthogonal views |
| Explainability | Seg-Grad-CAM and per-modality ablation |
| Dashboard | Streamlit: upload or pick a case, run, inspect slices/3D/volumetrics/metrics/explainability, export NIfTI/JSON/HTML/OBJ |

"Tumor region classification" here means **voxel-wise classification into tumor sub-regions**
(necrotic/non-enhancing core, edema, enhancing tumor) plus a descriptive composition of each
connected lesion. The project does **not** classify tumor type or grade.

## Repository layout

```
configs/    default.yaml (SegResNet), dynunet_nnunet_style.yaml, smoke_test.yaml
src/neurovision/   constants, labels, prepare, transforms, dataset, models, losses, training,
                   inference, postprocess, metrics, volumetrics, viz3d, explain, io, cli
app/dashboard.py   Streamlit dashboard
scripts/           thin wrappers around the CLI
tests/             pytest suite (torch/MONAI tests skip automatically if not installed)
docs/              DESIGN.md, RESULTS_TEMPLATE.md
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
# Install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e .
pytest -q
```

A GPU with ≥12 GB is recommended for 128³ patches (reduce `roi_size`/`batch_size` otherwise).

## Dataset preparation

Use a legitimate, licensed source and respect its data-use terms. **Verify download locations
yourself; they change over time.**

**Option A — BraTS (recommended).** Register and download from the official challenge pages:
BraTS 2021 (RSNA-ASNR-MICCAI, Task 1) via <https://www.synapse.org> / <http://braintumorsegmentation.org/>,
or BraTS 2023 via <https://www.synapse.org/brats2023>. Community mirrors exist on Kaggle; check their
license/terms. Unzip so each case is a folder:

```
data/raw/BraTS2021/BraTS2021_00000/{BraTS2021_00000_t1,_t1ce,_t2,_flair,_seg}.nii.gz
```

BraTS 2023 names (`_t1n,_t1c,_t2w,_t2f`) are detected automatically. Then:

```bash
nv-prepare --root data/raw/BraTS2021 --seed 42          # writes data/splits.json (80/10/10)
```
Set `data.label_scheme` to `brats2021` (labels 1/2/4) or `brats2023` (labels 1/2/3). Only the public
*training* set has labels, so splits are made from it; the challenge validation/test sets cannot be
scored locally.

**Option B — Medical Segmentation Decathlon Task01_BrainTumour** (CC-BY-SA 4.0, ~7 GB, 484 labelled
4D volumes; FLAIR/T1w/T1gd/T2w):
```bash
nv-download-msd --root-dir data/raw/msd        # or download from http://medicaldecathlon.com/
nv-prepare --format msd --root data/raw/msd/Task01_BrainTumour
```
and set `data.label_scheme: msd` in your config. If the automatic download fails, download manually.

## Training

```bash
nv-train --config configs/default.yaml
nv-train --config configs/dynunet_nnunet_style.yaml
nv-train --config configs/default.yaml --set train.epochs=100 train.batch_size=1 data.roi_size=[96,96,96]
nv-train --config configs/default.yaml --resume runs/segresnet_baseline/last.pt
```
Smoke test (verifies the pipeline end to end, results are meaningless): `--config configs/smoke_test.yaml`.
Outputs in `train.output_dir`: `best.pt` (best mean validation Dice), `last.pt`, `metrics.csv`, `config.yaml`, `tb/`.
Checkpoints embed the config, so inference rebuilds the model automatically.

## Evaluation and inference

```bash
nv-evaluate --checkpoint runs/segresnet_baseline/best.pt --split test      # per-case + summary CSVs
nv-infer --checkpoint runs/segresnet_baseline/best.pt \
  --t1 t1.nii.gz --t1ce t1ce.nii.gz --t2 t2.nii.gz --flair flair.nii.gz \
  --case-id patient01 --export-3d
```
`nv-infer` writes the segmentation NIfTI (RAS affine, so it aligns with the input in world space),
a JSON volumetric report, and optionally an interactive 3D HTML and OBJ meshes.
Inputs must be co-registered, skull-stripped and of identical shape (BraTS-style).

## Dashboard

```bash
streamlit run app/dashboard.py
```
Pick a checkpoint, upload 1–4 modalities (optionally a ground-truth mask to get metrics) or choose a
case from `splits.json`, then explore the tabs. The dashboard runs locally; nothing is uploaded elsewhere.

## Metric definitions

Computed per region (TC, WT, ET) on binary masks: Dice = 2TP/(2TP+FP+FN); IoU = TP/(TP+FP+FN);
precision = TP/(TP+FP); recall = TP/(TP+FN); Hausdorff / HD95 = max / 95th percentile of symmetric
surface distances in mm. Both-empty → 1 (HD 0). One-empty → Dice 0 and HD = NaN (excluded from means,
count reported as `hd95_n_undefined`). BraTS challenge scoring uses a fixed penalty instead, so numbers
are not directly comparable with leaderboard values.

## Explainability: what it does and doesn't tell you

* **Seg-Grad-CAM** (decoder layer, tumor-centred ROI) shows which activations drive a region's logits.
  Maps are coarse and architecture-dependent; the target layer can be overridden.
* **Modality ablation** zeros one channel and reports 1 − Dice against the full-input prediction.
* Both describe model behaviour, not tumor biology; do not read them as clinical evidence.

## Known limitations

* Not validated clinically, on other scanners/protocols, post-operative scans, pediatric or non-glioma tumors.
* Missing-modality inference is unreliable unless trained with `train.modality_dropout > 0`.
* The DynUNet option reproduces nnU-Net's *architecture*, not its automatic planning/ensembling pipeline;
  use the official nnU-Net v2 if you need that.
* Volumes are computed in the RAS (optionally resampled) grid; laterality is a bounding-box-midline heuristic.
* Only the NumPy/SciPy parts (labels, metrics, volumetrics, post-processing, mesh extraction, dataset scan)
  were executed by the author's unit tests at release; the PyTorch/MONAI/Streamlit paths are written to the
  documented APIs but require your own run (`pytest`, then the smoke test) to confirm on your versions.

## References

* Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*, IEEE TMI 2015.
* Bakas et al., *Advancing The Cancer Genome Atlas glioma MRI collections…*, Scientific Data 2017.
* Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark…*, arXiv:2107.02314.
* Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 2022.
* Myronenko, *3D MRI brain tumor segmentation using autoencoder regularization*, BrainLes 2018 (SegResNet).
* Isensee et al., *nnU-Net*, Nature Methods 2021.
* Selvaraju et al., *Grad-CAM*, ICCV 2017; Vinogradova et al., *Towards Interpretable Semantic Segmentation via Gradient-weighted Class Activation Mapping*, 2020.
* MONAI: <https://monai.io>

License: MIT (code only; datasets have their own licenses).
