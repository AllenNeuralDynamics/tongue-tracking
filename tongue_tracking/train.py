"""
Train a U-Net for binary tongue segmentation.

Basic usage
-----------
  uv run tt-train                                   # fresh run
  uv run tt-train --epochs 300

Resuming
--------
  uv run tt-train --resume checkpoints/last.pth     # continue exactly where you left off
  uv run tt-train --resume checkpoints/best.pth \\
      --new-labels --epochs 200                     # fine-tune from best model after adding labels
                                                    # (resets LR, re-scans labeled-data/ automatically)
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import TongueSegDataset
from .roi import load_roi, ROI_DEFAULT_PATH
from .unet import build_model, count_parameters


# ── Loss functions ─────────────────────────────────────────────────────────────

def dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits).view(-1)
    targets = targets.view(-1)
    inter = (probs * targets).sum()
    return 1.0 - (2.0 * inter + smooth) / (probs.sum() + targets.sum() + smooth)


def combined_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    return 0.5 * bce + 0.5 * dice_loss(logits, targets)


@torch.no_grad()
def iou_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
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

def save_checkpoint(path: Path, model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "cfg": cfg,
    }, path)


# ── Entry point ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="unet", choices=["unet", "unetpp"],
                   help="Architecture (default: unet). Checkpoints are saved under checkpoints/<model>/")
    p.add_argument("--dataset", default="labeled-data")
    p.add_argument("--checkpoint-dir", default=None,
                   help="Override checkpoint directory (default: checkpoints/<model>)")
    p.add_argument("--resume", default=None, metavar="CKPT",
                   help="Checkpoint to resume from (use last.pth to continue, best.pth + --new-labels to fine-tune)")
    p.add_argument("--new-labels", action="store_true",
                   help="Use with --resume when new masks have been added: resets LR/scheduler, re-scans dataset")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-h", type=int, default=None,
                   help="Input height — must be divisible by 32 (default: ROI height if roi.json exists, else 384)")
    p.add_argument("--img-w", type=int, default=None,
                   help="Input width — must be divisible by 32 (default: ROI width if roi.json exists, else 512)")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=4, help="Number of parallel data loading workers (0 = synchronous)")
    p.add_argument("--seed", type=int, default=42, help="Seed for train/val split — keep stable across runs")
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}  AMP: {use_amp}")

    # ── ROI: resolve img size ──────────────────────────────────────────────────
    roi = load_roi(ROI_DEFAULT_PATH)
    if roi is not None:
        img_h = args.img_h or roi["h"]
        img_w = args.img_w or roi["w"]
        print(f"ROI active: x={roi['x']} y={roi['y']} {roi['w']}x{roi['h']} px  →  training on {img_w}x{img_h}")
    else:
        img_h = args.img_h or 384
        img_w = args.img_w or 512

    args.img_h = img_h
    args.img_w = img_w

    # ── Checkpoint dir: default to checkpoints/<model> ─────────────────────────
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path("checkpoints") / args.model
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = vars(args)

    # ── Dataset ────────────────────────────────────────────────────────────────
    dataset_dir = Path(args.dataset)
    shared_kwargs = dict(
        val_fraction=args.val_fraction,
        img_h=img_h,
        img_w=img_w,
        seed=args.seed,
        roi=roi,
    )
    train_ds = TongueSegDataset(dataset_dir, train=True, **shared_kwargs)
    val_ds = TongueSegDataset(dataset_dir, train=False, **shared_kwargs)
    print(f"Train: {len(train_ds)} samples   Val: {len(val_ds)} samples")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=args.workers > 0,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
        persistent_workers=args.workers > 0,
        prefetch_factor=4,
    )

    # ── Model + optimiser + scheduler ─────────────────────────────────────────
    model = build_model(args.model).to(device)
    print(f"Model: {args.model}   Parameters: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_loss = float("inf")

    # ── Resume ─────────────────────────────────────────────────────────────────
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)

        # Guard against architecture mismatch
        saved_model = ckpt.get("cfg", {}).get("model", "unet")
        if saved_model != args.model:
            print(f"WARNING: checkpoint was trained with --model {saved_model!r}, "
                  f"switching to match (ignoring --model {args.model!r})")
            args.model = saved_model
            model = build_model(args.model).to(device)

        model.load_state_dict(ckpt["model"])
        best_val_loss = ckpt["best_val_loss"]

        if args.new_labels:
            # Fine-tune from best weights with a lower LR so the new labels
            # steer the model without catastrophic forgetting.
            print(
                f"Loaded weights from epoch {ckpt['epoch']+1}. "
                f"Starting fresh schedule for {args.epochs} epochs "
                f"(new-labels mode, lr={args.lr * 0.1:.2e})."
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr * 0.1, weight_decay=1e-4
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs, eta_min=1e-7
            )
        else:
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            start_epoch = ckpt["epoch"] + 1
            print(f"Resuming from epoch {start_epoch} → {args.epochs}")

    # ── Training loop ──────────────────────────────────────────────────────────
    log_path = ckpt_dir / "train_log.jsonl"

    for epoch in range(start_epoch, args.epochs):
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device, use_amp)
        val_loss, val_iou = eval_one_epoch(model, val_loader, device, use_amp)
        scheduler.step()

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            save_checkpoint(
                ckpt_dir / "best.pth",
                model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg,
            )

        save_checkpoint(
            ckpt_dir / "last.pth",
            model, optimizer, scheduler, scaler, epoch, best_val_loss, cfg,
        )

        with open(log_path, "a") as f:
            json.dump({
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "val_iou": val_iou, "lr": lr_now,
            }, f)
            f.write("\n")

        marker = " *" if improved else ""
        print(
            f"Epoch {epoch+1:4d}/{args.epochs}  "
            f"lr={lr_now:.2e}  train={train_loss:.4f}  "
            f"val={val_loss:.4f}  iou={val_iou:.4f}{marker}"
        )

    print(f"\nDone. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints: {ckpt_dir}/best.pth   {ckpt_dir}/last.pth")
    print(f"Training log: {log_path}")


if __name__ == "__main__":
    main()
