# Design notes

* **Overlapping regions, sigmoid outputs.** TC/WT/ET are nested, so a multi-label formulation (sigmoid + Dice/BCE)
  matches the BraTS evaluation regions; exclusive NCR/ED/ET masks are derived and hierarchy (ET⊆TC⊆WT) is enforced.
* **One preprocessing path.** Training, validation and inference share `transforms._head`
  (load → channel-first → RAS → optional resample → regions → modality concat → z-score on non-zero voxels).
* **Inference grid.** No foreground crop at inference, so predictions share the reoriented input grid; the saved
  NIfTI carries the RAS affine and aligns in world coordinates.
* **Foreground selector.** After z-scoring, brain voxels can be negative, so crops use `x != 0`, not `x > 0`.
* **Deep supervision.** DynUNet returns (B, heads, C, …) only in training mode; `losses.compute_loss` handles it.
* **Label schemes.** BraTS2021 (1/2/4), BraTS2023 (1/2/3) and MSD (1=ED, 2=non-enhancing, 3=ET) differ; mapping is explicit in `constants.py`.
* **Extending.** Add an architecture in `models.build_model`; add a Grad-CAM layer default in `explain.resolve_target_layer`.
