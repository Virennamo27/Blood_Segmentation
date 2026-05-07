"""Training entrypoint for the BCCD blood cell segmentation UNet.

Usage:
    python -m src.train --data-dir data/raw --save-dir checkpoints --epochs 50

Logs train/val loss and val Dice/IoU to Weights & Biases each epoch and
saves the best checkpoint (by validation Dice) to
``<save-dir>/best_model.pth``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import wandb
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.dataset import BCCDDataset
from src.metrics import CombinedLoss, dice_score, iou_score
from src.model import get_model


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Resolved hyperparameters and paths for a training run."""

    epochs: int
    batch_size: int
    lr: float
    device: str
    data_dir: Path
    save_dir: Path
    val_split: float = 0.2
    num_workers: int = 4
    seed: int = 42
    wandb_project: str = "bccd-segmentation"


def parse_args() -> TrainConfig:
    """Parse CLI arguments into a :class:`TrainConfig`."""
    parser = argparse.ArgumentParser(description="Train BCCD UNet segmentation")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="bccd-segmentation")
    args = parser.parse_args()

    return TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        val_split=args.val_split,
        num_workers=args.num_workers,
        seed=args.seed,
        wandb_project=args.wandb_project,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def build_dataloaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    """Construct the train and validation dataloaders with an 80/20 split.

    Args:
        cfg: Resolved training configuration.

    Returns:
        ``(train_loader, val_loader)``.
    """
    # Discover all annotated stems via a temporary "val" dataset (no augmentation).
    discovery = BCCDDataset(root_dir=cfg.data_dir, split="val")
    all_ids: List[str] = discovery.image_ids
    if len(all_ids) < 2:
        raise RuntimeError(
            f"Need at least 2 annotated images, found {len(all_ids)} in {cfg.data_dir}"
        )

    train_ids, val_ids = train_test_split(
        all_ids,
        test_size=cfg.val_split,
        random_state=cfg.seed,
        shuffle=True,
    )

    train_ds = BCCDDataset(root_dir=cfg.data_dir, split="train", image_ids=train_ids)
    val_ds = BCCDDataset(root_dir=cfg.data_dir, split="val", image_ids=val_ids)

    print(f"Train set: {train_ds}")
    print(f"Val set:   {val_ds}")

    pin = cfg.device.startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Run one full pass over ``loader`` and return the mean training loss."""
    model.train()
    running_loss = 0.0
    n_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        bsz = images.size(0)
        running_loss += loss.item() * bsz
        n_samples += bsz

    return running_loss / max(n_samples, 1)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: str,
) -> Dict[str, float]:
    """Evaluate ``model`` on ``loader``.

    Returns:
        Dict with keys ``loss``, ``dice``, ``iou`` — all per-sample averages.
    """
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    running_iou = 0.0
    n_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        bsz = images.size(0)
        running_loss += loss.item() * bsz
        running_dice += dice_score(logits, masks) * bsz
        running_iou += iou_score(logits, masks) * bsz
        n_samples += bsz

    n = max(n_samples, 1)
    return {
        "loss": running_loss / n,
        "dice": running_dice / n,
        "iou": running_iou / n,
    }


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    metrics: Dict[str, float],
) -> None:
    """Persist model and training state to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "metrics": metrics,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def resolve_device(requested: str) -> str:
    """Fall back gracefully when ``requested`` isn't available."""
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] CUDA requested but unavailable. Falling back to CPU.")
        return "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        print(f"[warn] MPS requested but unavailable. Falling back to CPU.")
        return "cpu"
    return requested


def print_summary(
    best_epoch: int,
    best_dice: float,
    best_iou: float,
    total_epochs: int,
) -> None:
    """Print a compact end-of-run table to stdout."""
    bar = "+" + "-" * 38 + "+"
    print()
    print(bar)
    print(f"| {'Training summary':<36} |")
    print(bar)
    print(f"| {'Total epochs':<22}{total_epochs:>14} |")
    print(f"| {'Best epoch':<22}{best_epoch:>14} |")
    print(f"| {'Best val Dice':<22}{best_dice:>14.4f} |")
    print(f"| {'Best val IoU':<22}{best_iou:>14.4f} |")
    print(bar)


def main() -> None:
    """Top-level training entrypoint."""
    cfg = parse_args()
    torch.manual_seed(cfg.seed)

    device = resolve_device(cfg.device)
    print(f"Device: {device}")

    cfg.save_dir.mkdir(parents=True, exist_ok=True)
    best_path = cfg.save_dir / "best_model.pth"

    # W&B
    wandb.init(
        project=cfg.wandb_project,
        config={
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "val_split": cfg.val_split,
            "seed": cfg.seed,
            "encoder": "resnet34",
            "loss": "dice+bce(0.5/0.5)",
        },
    )

    train_loader, val_loader = build_dataloaders(cfg)

    model = get_model(device=device)
    criterion = CombinedLoss().to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_dice = -1.0
    best_iou = -1.0
    best_epoch = -1

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        log_payload = {
            "epoch": epoch,
            "train/loss": train_loss,
            "val/loss": val_metrics["loss"],
            "val/dice": val_metrics["dice"],
            "val/iou": val_metrics["iou"],
            "lr": current_lr,
        }
        wandb.log(log_payload)

        print(
            f"Epoch {epoch:03d}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_dice={val_metrics['dice']:.4f} | "
            f"val_iou={val_metrics['iou']:.4f} | "
            f"lr={current_lr:.2e}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            best_iou = val_metrics["iou"]
            best_epoch = epoch
            save_checkpoint(
                best_path, model, optimizer, scheduler, epoch, val_metrics
            )
            print(f"  -> new best (Dice={best_dice:.4f}); saved to {best_path}")

    wandb.summary["best_epoch"] = best_epoch
    wandb.summary["best_val_dice"] = best_dice
    wandb.summary["best_val_iou"] = best_iou
    wandb.finish()

    print_summary(best_epoch, best_dice, best_iou, cfg.epochs)


if __name__ == "__main__":
    main()
