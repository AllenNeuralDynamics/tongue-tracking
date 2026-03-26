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
from typing import Callable, Literal
import sys
import torch
import torch.nn as nn
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliImplicitFlag,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

import numpy as np
from PIL import Image as _PILImage

from .dataset import TongueSegDataset, _parse_export_json
from .roi import crop_to_roi
from .unet import build_model, count_parameters


# ── Dataset checks ────────────────────────────────────────────────────────────


def _check_rois(dataset_dir: Path) -> None:
    """Read export.json and report ROI status for every referenced video."""
    export_json = dataset_dir / "export.json"
    if not export_json.exists():
        print(f"ROI check: {export_json} not found — no ROI info available")
        return

    data = json.loads(export_json.read_text(encoding="utf-8"))
    rois: dict = data.get("rois", {})
    frames: dict = data.get("frames", {})

    # Unique videos referenced by the labeled frames
    videos = {v["video"] for v in frames.values() if "video" in v}

    print("ROI check:")
    for video in sorted(videos):
        roi = rois.get(video)
        if roi:
            print(
                f"  [OK]  {video}\n"
                f"        x={roi['x']} y={roi['y']} {roi['w']}x{roi['h']} px"
            )
        else:
            print(f"  [MISSING]  {video}")


def _check_frame_consistency(dataset_dir: Path) -> None:
    """Verify all frames produce consistent dimensions after ROI cropping.

    Catches mixed-resolution datasets (e.g. 384x512 frames under a 720x540 ROI)
    that would silently distort training data or crash with context frames.
    """
    img_dir = dataset_dir / "JPEGImages"
    jpegs = sorted(img_dir.glob("*.jpg"))
    if not jpegs:
        return

    roi_map, _, _ = _parse_export_json(dataset_dir)

    sizes: dict[tuple[int, int], list[str]] = {}
    for p in jpegs:
        img = np.array(_PILImage.open(p).convert("L"))
        roi = roi_map.get(p.stem)
        if roi is not None:
            img = crop_to_roi(img, roi)
        hw = img.shape[:2]
        sizes.setdefault(hw, []).append(p.stem)

    if len(sizes) <= 1:
        return

    print("\nERROR: Inconsistent frame sizes after ROI cropping:")
    for (h, w), frame_ids in sorted(sizes.items(), key=lambda x: -len(x[1])):
        examples = ", ".join(frame_ids[:3])
        suffix = f" ... (+{len(frame_ids) - 3} more)" if len(frame_ids) > 3 else ""
        print(f"  {w}x{h}: {len(frame_ids)} frames  (e.g. {examples}{suffix})")
    print(
        "\nFrames were likely exported at a different resolution than the "
        "current ROI expects.\nRemove stale frames or re-export them. "
        "Use --skip-frame-check to bypass this check."
    )
    raise SystemExit(1)


# ── Image size inference ───────────────────────────────────────────────────────


def _infer_image_size(dataset_dir: Path) -> tuple[int, int] | None:
    """Return (height, width) for the training resolution.

    Prefers the ROI dimensions from ``export.json`` (since images are
    stored full-frame and cropped to the ROI at load time).  Falls back
    to the first JPEG's dimensions for datasets without an ROI.
    """
    export_path = dataset_dir / "export.json"
    if export_path.exists():
        try:
            data = json.loads(export_path.read_text(encoding="utf-8"))
            rois = data.get("rois", {})
            if rois:
                roi = next(iter(rois.values()))
                return roi["h"], roi["w"]
        except Exception:
            pass

    img_dir = dataset_dir / "JPEGImages"
    jpegs = sorted(img_dir.glob("*.jpg"))
    if not jpegs:
        return None
    try:
        w, h = _PILImage.open(jpegs[0]).size
        return h, w
    except Exception:
        return None


# ── AMP helpers ───────────────────────────────────────────────────────────────


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    """Return the best autocast dtype for *device*, or ``None`` to disable AMP.

    Prefers BF16 (Ampere+) which has full FP32 range and needs no GradScaler.
    Falls back to FP16 on older CUDA GPUs.  Returns ``None`` on CPU.
    """
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ── Loss functions ─────────────────────────────────────────────────────────────


def dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0
) -> torch.Tensor:
    probs = torch.sigmoid(logits).view(-1)
    tgt = targets.view(-1)
    inter = (probs * tgt).sum()
    return 1.0 - (2.0 * inter + smooth) / (probs.sum() + tgt.sum() + smooth)


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal loss: downweights easy pixels, concentrates gradient on hard ones.

    *alpha* balances positive vs negative (higher → more weight on positives).
    *gamma* controls how aggressively easy pixels are downweighted (0 = plain BCE).
    """
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - p_t) ** gamma * bce).mean()


def make_loss_fn(
    loss: str = "bce",
    pos_weight: float = 1.0,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return a ``(logits, targets) -> scalar`` loss function.

    All modes compute ``0.5 * pixel_loss + 0.5 * dice_loss``.
    """
    if loss == "focal":

        def _focal_combined(
            logits: torch.Tensor, targets: torch.Tensor
        ) -> torch.Tensor:
            return 0.5 * focal_loss(
                logits, targets, focal_alpha, focal_gamma
            ) + 0.5 * dice_loss(logits, targets)

        return _focal_combined

    # Default: BCE (optionally weighted)
    pw = torch.tensor([pos_weight]) if pos_weight != 1.0 else None

    def _bce_combined(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw_dev = pw.to(logits.device) if pw is not None else None
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pw_dev
        )
        return 0.5 * bce + 0.5 * dice_loss(logits, targets)

    return _bce_combined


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
    device: torch.device,
    amp_dtype: torch.dtype | None,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in tqdm(loader, desc="  train", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad()
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.float32,
            enabled=amp_dtype is not None,
        ):
            loss = loss_fn(model(images), masks)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[float, float]:
    model.eval()
    total_loss, total_iou = 0.0, 0.0
    for images, masks in tqdm(loader, desc="  val  ", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.float32,
            enabled=amp_dtype is not None,
        ):
            logits = model(images)
        total_loss += loss_fn(logits, masks).item()
        total_iou += iou_score(logits, masks)
    return total_loss / len(loader), total_iou / len(loader)


# ── Checkpoint helpers ─────────────────────────────────────────────────────────


def save_checkpoint(
    path: Path, model, optimizer, scheduler, epoch, best_val_loss, cfg, scaler=None
):
    # Unwrap torch.compile's OptimizedModule so checkpoints are portable
    raw = getattr(model, "_orig_mod", model)
    data = {
        "epoch": epoch,
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
        "cfg": cfg,
    }
    if scaler is not None:
        data["scaler"] = scaler.state_dict()
    torch.save(data, path)


# ── Settings ───────────────────────────────────────────────────────────────────


class TrainSettings(BaseSettings):
    """Settings for tt-train. Can be stored in ``tt-train.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-train.toml")

    model: Literal["unet", "unetpp"] = Field(
        "unet",
        description="Architecture. Checkpoints saved under checkpoints/<model>/",
    )
    features: list[int] = Field(
        [16, 32, 64, 128],
        description="Channel widths per encoder level (length = network depth)",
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
    new_labels: CliImplicitFlag[bool] = Field(
        False,
        description="Reset LR/scheduler when resuming — use after adding new masks",
    )
    epochs: int = Field(300)
    batch_size: int = Field(16)
    lr: float = Field(1e-3)
    img_h: int | None = Field(
        None,
        description="Input height (divisible by 32; default: infer from first image or 384)",
    )
    img_w: int | None = Field(
        None,
        description="Input width (divisible by 32; default: infer from first image or 512)",
    )
    val_fraction: float = Field(0.2)
    workers: int = Field(
        4, description="Parallel data-loading workers (0 = synchronous)"
    )
    compile_mode: Literal["auto", "on", "off"] = Field(
        "auto",
        description=(
            "Model compilation mode: auto (enable when likely supported), "
            "on (force torch.compile), off (disable compile)."
        ),
    )
    seed: int = Field(42, description="Seed for train/val split")
    loss: Literal["bce", "focal"] = Field(
        "bce", description="Loss function: 'bce' (optionally weighted) or 'focal'"
    )
    pos_weight: float = Field(
        1.0,
        description="Positive class weight for BCE loss (e.g. 50.0 to upweight tongue pixels)",
    )
    focal_alpha: float = Field(
        0.75, description="Focal loss alpha (positive class weight, 0-1)"
    )
    focal_gamma: float = Field(
        2.0, description="Focal loss gamma (easy-pixel downweighting strength)"
    )
    neg_ratio: float = Field(
        -1,
        description="Ratio of negative (blank) to positive (tongue) frames per epoch. "
        "0.2 = 1 blank per 5 positive. Default -1 = uniform shuffle.",
    )
    context_frames: int = Field(
        0,
        description="Number of temporal context frames on each side (0 = single-frame, "
        "2 = 5-channel input with 2 preceding + 2 following).",
    )
    skip_frame_check: CliImplicitFlag[bool] = Field(
        False,
        description="Skip the frame consistency check (use if you know frames have "
        "mixed resolutions intentionally).",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        if init_settings.init_kwargs:
            return (init_settings, TomlConfigSettingsSource(settings_cls))
        return (
            CliSettingsSource(settings_cls, cli_parse_args=True, cli_kebab_case=True),
            TomlConfigSettingsSource(settings_cls),
        )

    def cli_cmd(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True

        amp_dtype = _amp_dtype(device)
        # FP16 needs GradScaler to avoid gradient underflow; BF16/CPU do not
        scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
        amp_label = {torch.bfloat16: "BF16", torch.float16: "FP16"}.get(
            amp_dtype, "off"
        )  # type: ignore[arg-type]

        # ── Resolve img size (from first JPEG if not specified) ────────────────
        dataset_dir = Path(self.dataset)
        img_size_source = "explicit"
        if self.img_h and self.img_w:
            img_h, img_w = self.img_h, self.img_w
        else:
            inferred = _infer_image_size(dataset_dir)
            if inferred is not None:
                img_h = self.img_h or inferred[0]
                img_w = self.img_w or inferred[1]
                img_size_source = "inferred from ROI"
            else:
                img_h = self.img_h or 384
                img_w = self.img_w or 512
                img_size_source = "default"

        arch = self.model
        features = tuple(self.features)
        context_frames = self.context_frames

        # ── Early checkpoint inspection ───────────────────────────────────────
        # Read saved config before building the dataset/model so that
        # arch, features, in_channels, and context_frames all match.
        ckpt_data = None
        if self.resume:
            ckpt_data = torch.load(self.resume, map_location=device, weights_only=False)
            saved_cfg = ckpt_data.get("cfg", {})
            saved_model = saved_cfg.get("model", arch)
            saved_features = tuple(saved_cfg.get("features", list(features)))
            saved_ctx = saved_cfg.get("context_frames", context_frames)
            if (
                saved_model != arch
                or saved_features != features
                or saved_ctx != context_frames
            ):
                print(
                    f"NOTE: checkpoint was trained with --model {saved_model!r} "
                    f"features={saved_features} context_frames={saved_ctx}, "
                    f"switching to match"
                )
                arch = saved_model
                features = saved_features
                context_frames = saved_ctx

        ckpt_dir = self.checkpoint_dir or Path("checkpoints") / arch
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        in_channels = 1 + 2 * context_frames
        cfg = {
            **self.model_dump(),
            "img_h": img_h,
            "img_w": img_w,
            "model": arch,
            "features": list(features),
            "in_channels": in_channels,
            "context_frames": context_frames,
        }

        # ── Loss function ──────────────────────────────────────────────────────
        loss_fn = make_loss_fn(
            self.loss, self.pos_weight, self.focal_alpha, self.focal_gamma
        )

        # ── Dataset ────────────────────────────────────────────────────────────
        shared_kwargs = dict(
            val_fraction=self.val_fraction,
            img_h=img_h,
            img_w=img_w,
            seed=self.seed,
            context_frames=context_frames,
        )
        train_ds = TongueSegDataset(dataset_dir, train=True, **shared_kwargs)
        val_ds = TongueSegDataset(dataset_dir, train=False, **shared_kwargs)

        # ── Weighted sampler ──────────────────────────────────────────────────
        sampler = None
        sampler_label = "shuffle"
        if self.neg_ratio >= 0:
            pos_flags = train_ds.positive_mask()
            n_pos = sum(pos_flags)
            n_neg = len(pos_flags) - n_pos
            weights = [1.0 if is_pos else self.neg_ratio for is_pos in pos_flags]
            sampler = WeightedRandomSampler(
                weights, num_samples=len(train_ds), replacement=True
            )
            sampler_label = (
                f"{n_pos} positive, {n_neg} negative  neg_ratio={self.neg_ratio}"
            )

        mp = self.workers > 0
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=self.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=mp,
            prefetch_factor=4 if mp else None,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=mp,
            prefetch_factor=4 if mp else None,
        )

        # ── Model + optimiser + scheduler ─────────────────────────────────────
        model = build_model(arch, features=features, in_channels=in_channels).to(device)

        # ── Config summary ────────────────────────────────────────────────────
        if self.loss == "focal":
            loss_label = (
                f"focal+dice  alpha={self.focal_alpha}  gamma={self.focal_gamma}"
            )
        elif self.pos_weight != 1.0:
            loss_label = f"bce+dice  pos_weight={self.pos_weight}"
        else:
            loss_label = "bce+dice"

        ctx_label = ""
        if context_frames:
            ctx_label = f"  context_frames={context_frames}"

        print(f"\n{'── Config ':─<52}")
        print(f"Device:   {device}  AMP: {amp_label}")
        print(f"Dataset:  {self.dataset}  ({len(train_ds)} train / {len(val_ds)} val)")
        print(f"Image:    {img_w}x{img_h}  ({img_size_source})")
        print(
            f"Model:    {arch}  features={features}  params={count_parameters(model):,}"
        )
        print(f"          in_channels={in_channels}{ctx_label}")
        print(f"Loss:     {loss_label}")
        print(f"Sampler:  {sampler_label}")
        print(
            f"Epochs:   {self.epochs}  lr={self.lr}  "
            f"batch={self.batch_size}  workers={self.workers}"
        )
        _check_rois(dataset_dir)
        if not self.skip_frame_check:
            _check_frame_consistency(dataset_dir)
        print()

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=1e-6
        )

        start_epoch = 0
        best_val_loss = float("inf")

        # ── Resume ─────────────────────────────────────────────────────────────
        if ckpt_data is not None:
            model.load_state_dict(ckpt_data["model"])
            best_val_loss = ckpt_data["best_val_loss"]

            if self.new_labels:
                print(
                    f"Loaded weights from epoch {ckpt_data['epoch'] + 1}. "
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
                optimizer.load_state_dict(ckpt_data["optimizer"])
                scheduler.load_state_dict(ckpt_data["scheduler"])
                if scaler is not None and "scaler" in ckpt_data:
                    scaler.load_state_dict(ckpt_data["scaler"])
                start_epoch = ckpt_data["epoch"] + 1
                print(f"Resuming from epoch {start_epoch} → {self.epochs}")

        # ── Compile ────────────────────────────────────────────────────────────
        compile_requested = self.compile_mode != "off"
        compile_blocked_reason: str | None = None

        if compile_requested and not hasattr(torch, "compile"):
            compile_requested = False
            compile_blocked_reason = (
                "torch.compile is not available in this PyTorch build"
            )

        if (
            compile_requested
            and self.compile_mode == "auto"
            and device.type == "cuda"
            and sys.platform.startswith("win")
        ):
            # CUDA+Windows typically lacks a working Triton backend for Inductor.
            compile_requested = False
            compile_blocked_reason = (
                "compile_mode=auto skipped torch.compile on Windows CUDA "
                "(Triton backend is usually unavailable)"
            )

        if compile_requested:
            print("Compiling model (first epoch will be slow)...", flush=True)
            compiled_model = torch.compile(model)
            try:
                # Trigger backend initialization early so we can gracefully
                # fall back to eager mode before the training loop starts.
                warmup_images, _ = next(iter(train_loader))
                warmup_images = warmup_images[:1].to(device, non_blocking=True)
                with (
                    torch.no_grad(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype or torch.float32,
                        enabled=amp_dtype is not None,
                    ),
                ):
                    _ = compiled_model(warmup_images)
                model = compiled_model
                print("Compile enabled", flush=True)
            except Exception as e:
                model = getattr(compiled_model, "_orig_mod", model)
                msg = str(e)
                if "triton" in msg.lower() or "inductor" in msg.lower():
                    print(
                        "Compile disabled: backend unavailable "
                        "(Triton/Inductor). Continuing in eager mode.",
                        flush=True,
                    )
                else:
                    print(
                        f"Compile disabled due to error: {e}. "
                        "Continuing in eager mode.",
                        flush=True,
                    )
        elif compile_blocked_reason is not None:
            print(f"Compile disabled: {compile_blocked_reason}", flush=True)

        # ── Training loop ──────────────────────────────────────────────────────
        log_path = ckpt_dir / "train_log.jsonl"

        for epoch in range(start_epoch, self.epochs):
            lr_now = optimizer.param_groups[0]["lr"]
            train_loss = train_one_epoch(
                model, train_loader, optimizer, device, amp_dtype, loss_fn, scaler
            )
            val_loss, val_iou = eval_one_epoch(
                model, val_loader, device, amp_dtype, loss_fn
            )
            scheduler.step()

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                save_checkpoint(
                    ckpt_dir / "best.pth",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_val_loss,
                    cfg,
                    scaler,
                )

            save_checkpoint(
                ckpt_dir / "last.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                cfg,
                scaler,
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
