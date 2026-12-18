"""Single-case inference: preprocessing, sliding-window prediction, post-processing."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from .constants import MODALITIES
from .labels import regions_to_label
from .models import build_model, load_checkpoint
from .postprocess import postprocess_regions
from .training import resolve_device
from .transforms import get_infer_transforms


@dataclass
class PredictionResult:
    case_id: str
    modalities: list[str]                  # channel order of `image`
    present: list[str]                     # modalities that were actually supplied
    image: np.ndarray                      # (C,H,W,D) preprocessed (z-scored), RAS
    probs: np.ndarray                      # (3,H,W,D) sigmoid probabilities [TC, WT, ET]
    regions: np.ndarray                    # (3,H,W,D) bool after threshold + post-processing
    label_map: np.ndarray                  # (H,W,D) uint8 in the model's label scheme
    affine: np.ndarray                     # (4,4) voxel -> world (RAS)
    spacing: tuple[float, float, float]
    gt_regions: np.ndarray | None = None
    label_scheme: str = "brats2021"
    warnings: list[str] = field(default_factory=list)


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto", amp: bool = True):
        ck = load_checkpoint(checkpoint)
        if not ck.get("cfg"):
            raise ValueError("Checkpoint has no embedded config; cannot rebuild the model.")
        self.cfg = ck["cfg"]
        self.device = resolve_device(device)
        self.use_amp = amp and self.device.type == "cuda"
        self.model = build_model(self.cfg).to(self.device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.modalities = list(self.cfg["data"]["modalities"])
        self.roi = tuple(self.cfg["data"]["roi_size"])
        self.checkpoint = str(checkpoint)

    @torch.no_grad()
    def predict(self, paths: dict[str, str | Path], label_path: str | Path | None = None,
                case_id: str = "case", threshold: float = 0.5, overlap: float = 0.5,
                sw_batch_size: int = 2, min_component_voxels: int = 0) -> PredictionResult:
        present = [m for m in self.modalities if m in paths and paths[m]]
        if not present:
            raise ValueError(f"Provide at least one of {self.modalities}.")
        warns = []
        missing = [m for m in self.modalities if m not in present]
        if missing:
            warns.append(f"Missing modalities {missing} were replaced by zeros; predictions may be "
                         "unreliable unless the model was trained with modality dropout.")

        data = {m: str(paths[m]) for m in present}
        if label_path:
            data["label"] = str(label_path)
        out = get_infer_transforms(self.cfg, present, with_label=bool(label_path))(data)

        img = out["image"]
        affine = img.affine.detach().cpu().numpy() if hasattr(img, "affine") else np.eye(4)
        spacing = tuple(float(s) for s in np.sqrt((affine[:3, :3] ** 2).sum(0)))
        x = torch.as_tensor(img).float().unsqueeze(0).to(self.device)

        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            logits = sliding_window_inference(x, self.roi, sw_batch_size, self.model,
                                              overlap=overlap, mode="gaussian")
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        regions = postprocess_regions(probs > threshold, min_component_voxels)

        gt = None
        if label_path:
            gt = torch.as_tensor(out["label"]).numpy() > 0.5

        scheme = self.cfg["data"]["label_scheme"]
        return PredictionResult(
            case_id=case_id, modalities=self.modalities, present=present,
            image=torch.as_tensor(img).numpy(), probs=probs.astype(np.float32), regions=regions,
            label_map=regions_to_label(regions, scheme), affine=affine, spacing=spacing,
            gt_regions=gt, label_scheme=scheme, warnings=warns,
        )
