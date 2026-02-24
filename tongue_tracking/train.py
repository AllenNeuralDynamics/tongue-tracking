"""
Train a U-Net for binary tongue segmentation.

All settings can be stored in ``tt-train.toml`` in the working directory.
CLI arguments always take priority over the TOML file.

Basic usage
-----------
  uv run tt-train
  uv run tt-train --epochs 300

Resuming
--------
  uv run tt-train --resume checkpoints/last.pth
  uv run tt-train --resume checkpoints/best.pth --new-labels --epochs 200
"""

import json
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import TongueSegDataset
from .unet import build_model, count_parameters


# ── ROI utilities ──────────────────────────────────────────────────────────────


def load_roi(roi_path: Path = Path("roi.json")) -> dict | None:
    """Load ROI from JSON file. Returns {'x', 'y', 'w', 'h'} or None.
    
    Handles both legacy format (single ROI) and new format (per-video ROI).
    For new format with multiple videos, uses the first ROI found.
    """
    if not roi_path.exists():
        return None
    
    raw = json.loads(roi_path.read_text())
    
    # Legacy format: direct {x, y, w, h}
    if "x" in raw and "y" in raw and "w" in raw and "h" in raw:
        return raw
    
    # New format: {video_path: {x, y, w, h}, ...}
    # Use the first ROI found
    if raw:
        first_video_path = next(iter(raw))
        roi = raw[first_video_path]
        print(f"Using ROI from: {first_video_path}")
        return roi
    
    return None


# ── Loss functions ─────────────────────────────────────────────────────────────


def dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0
) -> torch.Tensor:
    probs = torch.sigmoid(logits).view(-1)
    targets = targets.view(-1)
    inter = (probs * targets).sum()
    return 1.0 - (2.0 * inter + smooth) / (probs.sum() + targets.sum() + smooth)


def combined_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    return 0.5 * bce + 0.5 * dice_loss(logits, targets)


@torch.no_grad()
def iou_score(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
) -> float:
    pred = (torch.sigmoid(logits) > threshold).float()
    inter = (pred * targets).sum()
    union = pred.sum() + targets.sum() - inter
    return ((inter + 1) / (union + 1)).item()


# ── Train / eval loops ─────────────────────────────────────────────────────────


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in tqdm(loader, desc="  train", leave=False):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = combined_loss(model(images), masks)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss, total_iou = 0.0, 0.0
    for images, masks in tqdm(loader, desc="  val  ", leave=False):
        images, masks = images.to(device), masks.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
        total_loss += combined_loss(logits, masks).item()
        total_iou += iou_score(logits, masks)
    return total_loss / len(loader), total_iou / len(loader)


# ── Checkpoint helpers ─────────────────────────────────────────────────────────


def save_checkpoint(
    path: Path, model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg
):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "cfg": cfg,
        },
        path,
    )


# ── Settings ───────────────────────────────────────────────────────────────────


class TrainSettings(BaseSettings):
    """Settings for tt-train. Can be stored in ``tt-train.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-train.toml")

    model: Literal["unet", "unetpp"] = Field(
        "unet",
        description="Architecture. Checkpoints saved under checkpoints/<model>/",
    )
    dataset: str = Field("labeled-data", description="Dataset directory")
    checkpoint_dir: Path | None = Field(
        None,
        description="Override checkpoint directory (default: checkpoints/<model>)",
    )
    resume: Path | None = Field(
        None,
        description="Checkpoint to resume from (last.pth to continue, best.pth + --new-labels to fine-tune)",
    )
    new_labels: bool = Field(
        False,
        description="Reset LR/scheduler when resuming — use after adding new masks",
    )
    epochs: int = Field(300)
    batch_size: int = Field(4)
    lr: float = Field(1e-3)
    img_h: int | None = Field(
        None,
        description="Input height (divisible by 32; default: ROI height or 384)",
    )
    img_w: int | None = Field(
        None,
        description="Input width (divisible by 32; default: ROI width or 512)",
    )
    val_fraction: float = Field(0.2)
    workers: int = Field(
        4, description="Parallel data-loading workers (0 = synchronous)"
    )
    seed: int = Field(42, description="Seed for train/val split")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_amp = device.type == "cuda"
        print(f"Device: {device}  AMP: {use_amp}")

        # ── ROI: resolve img size ──────────────────────────────────────────────
        roi = load_roi()
        if roi is not None:
            img_h = self.img_h or roi["h"]
            img_w = self.img_w or roi["w"]
            print(
                f"ROI active: x={roi['x']} y={roi['y']} {roi['w']}x{roi['h']} px  →  training on {img_w}x{img_h}"
            )
        else:
            img_h = self.img_h or 384
            img_w = self.img_w or 512

        arch = self.model

        ckpt_dir = self.checkpoint_dir or Path("checkpoints") / arch
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        cfg = {**self.model_dump(), "img_h": img_h, "img_w": img_w, "model": arch}

        # ── Dataset ────────────────────────────────────────────────────────────
        dataset_dir = Path(self.dataset)
        shared_kwargs = dict(
            val_fraction=self.val_fraction,
            img_h=img_h,
            img_w=img_w,
            seed=self.seed,
            roi=roi,
        )
        train_ds = TongueSegDataset(dataset_dir, train=True, **shared_kwargs)
        val_ds = TongueSegDataset(dataset_dir, train=False, **shared_kwargs)
        print(f"Train: {len(train_ds)} samples   Val: {len(val_ds)} samples")

        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=self.workers > 0,
            prefetch_factor=4,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=self.workers > 0,
            prefetch_factor=4,
        )

        # ── Model + optimiser + scheduler ─────────────────────────────────────
        model = build_model(arch).to(device)
        print(f"Model: {arch}   Parameters: {count_parameters(model):,}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=1e-6
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_epoch = 0
        best_val_loss = float("inf")

        # ── Resume ─────────────────────────────────────────────────────────────
        if self.resume:
            ckpt = torch.load(self.resume, map_location=device, weights_only=False)

            saved_model = ckpt.get("cfg", {}).get("model", "unet")
            if saved_model != arch:
                print(
                    f"WARNING: checkpoint was trained with --model {saved_model!r}, "
                    f"switching to match (ignoring --model {arch!r})"
                )
                arch = saved_model
                cfg["model"] = arch
                model = build_model(arch).to(device)

            model.load_state_dict(ckpt["model"])
            best_val_loss = ckpt["best_val_loss"]

            if self.new_labels:
                print(
                    f"Loaded weights from epoch {ckpt['epoch'] + 1}. "
                    f"Starting fresh schedule for {self.epochs} epochs "
                    f"(new-labels mode, lr={self.lr * 0.1:.2e})."
                )
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=self.lr * 0.1, weight_decay=1e-4
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=self.epochs, eta_min=1e-7
                )
            else:
                optimizer.load_state_dict(ckpt["optimizer"])
                scheduler.load_state_dict(ckpt["scheduler"])
                scaler.load_state_dict(ckpt["scaler"])
                start_epoch = ckpt["epoch"] + 1
                print(f"Resuming from epoch {start_epoch} → {self.epochs}")

        # ── Training loop ──────────────────────────────────────────────────────
        log_path = ckpt_dir / "train_log.jsonl"

        for epoch in range(start_epoch, self.epochs):
            lr_now = optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(
                model, train_loader, optimizer, scaler, device, use_amp
            )
            val_loss, val_iou = eval_one_epoch(model, val_loader, device, use_amp)
            scheduler.step()

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                save_checkpoint(
                    ckpt_dir / "best.pth",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_val_loss,
                    cfg,
                )

            save_checkpoint(
                ckpt_dir / "last.pth",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_loss,
                cfg,
            )

            with open(log_path, "a") as f:
                json.dump(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "val_iou": val_iou,
                        "lr": lr_now,
                    },
                    f,
                )
                f.write("\n")

            marker = " *" if improved else ""
            print(
                f"Epoch {epoch + 1:4d}/{self.epochs}  "
                f"lr={lr_now:.2e}  train={train_loss:.4f}  "
                f"val={val_loss:.4f}  iou={val_iou:.4f}{marker}"
            )

        print(f"\nDone. Best val loss: {best_val_loss:.4f}")
        print(f"Checkpoints: {ckpt_dir}/best.pth   {ckpt_dir}/last.pth")
        print(f"Training log: {log_path}")


# ── Entry point ────────────────────────────────────────────────────────────────


def main():
    CliApp.run(TrainSettings)


if __name__ == "__main__":
    main()
