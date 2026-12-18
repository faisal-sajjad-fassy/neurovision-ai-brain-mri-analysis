"""Training and validation loops with AMP, checkpointing, resume and CSV logging."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
import yaml
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.utils import set_determinism
from tqdm import tqdm

from .constants import REGIONS
from .dataset import get_dataloaders
from .losses import DiceBCELoss, compute_loss
from .models import build_model, load_checkpoint, save_checkpoint


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def validate(model, loader, cfg, device, use_amp) -> torch.Tensor:
    """Sliding-window validation; returns per-region mean Dice tensor (3,) [TC, WT, ET]."""
    model.eval()
    v = cfg["val"]
    metric = DiceMetric(include_background=True, reduction="mean_batch")
    for batch in tqdm(loader, desc="val", leave=False):
        x, y = batch["image"].to(device), batch["label"].to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = sliding_window_inference(x, tuple(cfg["data"]["roi_size"]), v["sw_batch_size"],
                                              model, overlap=v["overlap"], mode="gaussian")
        pred = (torch.sigmoid(logits.float()) > v["threshold"]).float()
        metric(y_pred=list(decollate_batch(pred)), y=list(decollate_batch(y)))
    dice = metric.aggregate()
    metric.reset()
    return dice.detach().cpu()


def train(cfg: dict, device_name: str = "auto", resume: str | None = None) -> Path:
    tr = cfg["train"]
    out = Path(tr["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    set_determinism(seed=cfg.get("seed", 42))

    device = resolve_device(device_name)
    use_amp = bool(tr["amp"]) and device.type == "cuda"
    train_loader, val_loader = get_dataloaders(cfg)

    model = build_model(cfg).to(device)
    loss_fn = DiceBCELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    warm = int(tr["warmup_epochs"])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(tr["epochs"] - warm, 1))
    if warm > 0:
        linear = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [linear, cosine], milestones=[warm])
    else:
        sched = cosine
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best = 0, -1.0
    if resume:
        ck = load_checkpoint(resume, map_location=device)
        model.load_state_dict(ck["model"])
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        if ck.get("scheduler"):
            sched.load_state_dict(ck["scheduler"])
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best_metric"]
        print(f"Resumed from {resume} at epoch {start_epoch} (best mean Dice {best:.4f})")

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(out / "tb"))
    except Exception:
        pass

    log_path = out / "metrics.csv"
    new_log = not log_path.exists()
    log_f = open(log_path, "a", newline="")
    writer = csv.writer(log_f)
    if new_log:
        writer.writerow(["epoch", "train_loss", "lr"] + [f"val_dice_{r}" for r in REGIONS]
                        + ["val_dice_mean", "seconds"])

    for epoch in range(start_epoch, tr["epochs"]):
        t0 = time.time()
        model.train()
        running, n = 0.0, 0
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}/{tr['epochs']}", leave=False):
            x, y = batch["image"].to(device, non_blocking=True), batch["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = compute_loss(loss_fn, model(x), y)
            scaler.scale(loss).backward()
            if tr.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach()) * x.shape[0]
            n += x.shape[0]
        sched.step()
        train_loss, lr = running / max(n, 1), opt.param_groups[0]["lr"]

        row = [epoch, f"{train_loss:.5f}", f"{lr:.3e}"]
        if (epoch + 1) % tr["val_interval"] == 0 or epoch + 1 == tr["epochs"]:
            dice = validate(model, val_loader, cfg, device, use_amp)
            mean = float(dice.mean())
            row += [f"{float(d):.4f}" for d in dice] + [f"{mean:.4f}"]
            print(f"epoch {epoch + 1}: loss {train_loss:.4f} | val Dice "
                  + " ".join(f"{r}={float(d):.3f}" for r, d in zip(REGIONS, dice)) + f" | mean {mean:.3f}")
            if mean > best:
                best = mean
                save_checkpoint(out / "best.pt", model, opt, sched, scaler, epoch, best, cfg)
            if tb:
                tb.add_scalar("val/dice_mean", mean, epoch)
                for r, d in zip(REGIONS, dice):
                    tb.add_scalar(f"val/dice_{r}", float(d), epoch)
        else:
            row += ["", "", "", "", ""]
        row.append(f"{time.time() - t0:.1f}")
        writer.writerow(row)
        log_f.flush()
        if tb:
            tb.add_scalar("train/loss", train_loss, epoch)
        save_checkpoint(out / "last.pt", model, opt, sched, scaler, epoch, best, cfg)

    log_f.close()
    return out
