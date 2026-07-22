"""
Evaluate a trained checkpoint against the held-out validation split.

Usage
-----
  uv run tt-eval checkpoints/unet/best.pth
  uv run tt-eval old_best.pth new_best.pth          # side-by-side comparison
  uv run tt-eval best.pth --dataset labeled-data
"""

from pathlib import Path

import torch
from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliPositionalArg,
    CliSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import TongueSegDataset
from .infer import load_model


def _amp_dtype(device: torch.device) -> torch.dtype | None:
    """Best autocast dtype for *device* (BF16 > FP16 > None)."""
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ── Metrics ───────────────────────────────────────────────────────────────────


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> list[dict]:
    """Run model over *loader* and return per-sample metrics.

    Each entry in the returned list has keys:
    ``iou``, ``dice``, ``precision``, ``recall``.
    """
    model.eval()
    results: list[dict] = []
    smooth = 1.0

    amp_dt = _amp_dtype(device)
    for images, masks in tqdm(loader, desc="  eval", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dt or torch.float32,
            enabled=amp_dt is not None,
        ):
            logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        # Per-sample metrics (iterate over the batch dimension)
        for i in range(images.shape[0]):
            p = preds[i].view(-1)
            t = masks[i].view(-1)
            tp = (p * t).sum()
            fp = (p * (1 - t)).sum()
            fn = ((1 - p) * t).sum()

            iou = ((tp + smooth) / (tp + fp + fn + smooth)).item()
            dice = ((2 * tp + smooth) / (2 * tp + fp + fn + smooth)).item()
            precision = ((tp + smooth) / (tp + fp + smooth)).item()
            recall = ((tp + smooth) / (tp + fn + smooth)).item()

            results.append(
                {"iou": iou, "dice": dice, "precision": precision, "recall": recall}
            )

    return results


def _print_summary(name: str, results: list[dict], n_worst: int = 5) -> dict:
    """Print aggregate metrics and worst samples. Returns the averages."""
    n = len(results)
    avg = {}
    for key in ("iou", "dice", "precision", "recall"):
        avg[key] = sum(r[key] for r in results) / n

    print(f"\n{'─' * 60}")
    print(f"  {name}  ({n} samples)")
    print(f"{'─' * 60}")
    print(f"  IoU        {avg['iou']:.4f}")
    print(f"  Dice       {avg['dice']:.4f}")
    print(f"  Precision  {avg['precision']:.4f}")
    print(f"  Recall     {avg['recall']:.4f}")

    worst = sorted(results, key=lambda r: r["iou"])[:n_worst]
    print(f"\n  Worst {n_worst} by IoU:")
    for i, r in enumerate(worst):
        print(
            f"    {i + 1}. IoU={r['iou']:.4f}  Dice={r['dice']:.4f}  "
            f"Prec={r['precision']:.4f}  Rec={r['recall']:.4f}"
        )

    return avg


# ── Settings ──────────────────────────────────────────────────────────────────


class EvalSettings(BaseSettings):
    """Settings for tt-eval. Can be stored in ``tt-eval.toml``."""

    model_config = SettingsConfigDict(toml_file="tt-eval.toml")

    checkpoint: CliPositionalArg[list[str]]
    dataset: str = Field("labeled-data", description="Dataset directory")
    val_fraction: float = Field(
        0.2, description="Validation fraction (must match training)"
    )
    seed: int = Field(42, description="Split seed (must match training)")
    batch_size: int = Field(4)
    workers: int = Field(4, description="Data-loading workers")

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
        print(f"Device: {device}")

        dataset_dir = Path(self.dataset)
        all_avgs: list[tuple[str, dict]] = []

        for ckpt_path_str in self.checkpoint:
            ckpt_path = Path(ckpt_path_str)
            model, cfg = load_model(ckpt_path, device)
            print(
                f"Loaded {cfg.get('model', 'unet')} checkpoint: {ckpt_path}  "
                f"(epoch {cfg.get('_epoch', '?')})"
            )

            img_h = cfg.get("img_h", 384)
            img_w = cfg.get("img_w", 512)
            # Must match the checkpoint's channel count, else a context model
            # (in_channels > 1) is fed single-channel input and the conv fails.
            context_frames = cfg.get("context_frames", 0)

            val_ds = TongueSegDataset(
                dataset_dir,
                train=False,
                val_fraction=self.val_fraction,
                img_h=img_h,
                img_w=img_w,
                seed=self.seed,
                context_frames=context_frames,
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
            print(f"Val split: {len(val_ds)} samples  ({img_w}x{img_h})")

            results = evaluate(model, val_loader, device)
            display_name = str(ckpt_path)
            avg = _print_summary(display_name, results)
            all_avgs.append((display_name, avg))

        # Side-by-side comparison when multiple checkpoints are given
        if len(all_avgs) > 1:
            print(f"\n{'═' * 60}")
            print("  Comparison")
            print(f"{'═' * 60}")
            header = f"  {'Checkpoint':<30s} {'IoU':>7s} {'Dice':>7s} {'Prec':>7s} {'Rec':>7s}"
            print(header)
            print(f"  {'─' * 58}")
            for name, avg in all_avgs:
                print(
                    f"  {name:<30s} {avg['iou']:7.4f} {avg['dice']:7.4f} "
                    f"{avg['precision']:7.4f} {avg['recall']:7.4f}"
                )


def main() -> None:
    CliApp.run(EvalSettings)


if __name__ == "__main__":
    main()
