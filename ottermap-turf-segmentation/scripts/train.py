#!/usr/bin/env python3
"""
train.py
--------
Training script for the SegFormer-b2 turf segmentation model.

Features:
  - Mixed-precision training (bf16 / fp16)
  - Cosine LR schedule with warmup
  - Class-weighted cross-entropy loss (handles turf/background imbalance)
  - Early stopping
  - Checkpoint saving (best mIoU + every N epochs)
  - Optional Weights & Biases logging

Usage:
    python scripts/train.py \\
        --data_dir data/tiles \\
        --config configs/segformer_b2.yaml \\
        --output_dir checkpoints/ \\
        --epochs 50

    # With W&B:
    python scripts/train.py --data_dir data/tiles --use_wandb
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.augmentations import get_train_transform, get_val_transform
from src.dataset import TiledAerialDataset
from src.metrics import SegmentationMetrics
from src.model import TurfSegFormer, build_feature_extractor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SegFormer for turf segmentation")
    p.add_argument("--data_dir", default="data/tiles")
    p.add_argument("--config", default="configs/segformer_b2.yaml")
    p.add_argument("--output_dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    p.add_argument("--batch_size", type=int, default=None, help="Override config batch_size")
    p.add_argument("--lr", type=float, default=None, help="Override learning rate")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (auto-detected if not set)")
    p.add_argument("--use_wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: TurfSegFormer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: "torch.cuda.amp.GradScaler",
    class_weights: torch.Tensor,
    grad_accum_steps: int = 1,
) -> dict:
    model.train()
    total_loss = 0.0
    n_steps = 0

    optimizer.zero_grad()
    for step, batch in enumerate(tqdm(loader, desc="  Train", leave=False)):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outputs = model(pixel_values=pixel_values, labels=labels)
            # HuggingFace computes cross-entropy internally, but we want weighted loss
            logits = outputs["logits"]  # (B, C, h, w) at 1/4 res
            # Downsample labels to match logit resolution
            labels_ds = F.interpolate(
                labels.float().unsqueeze(1),
                size=logits.shape[-2:],
                mode="nearest",
            ).squeeze(1).long()

            loss = F.cross_entropy(
                logits,
                labels_ds,
                weight=class_weights.to(device),
                ignore_index=255,
            )
            loss = loss / grad_accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps
        n_steps += 1

    return {"loss": total_loss / max(n_steps, 1)}


@torch.no_grad()
def validate(
    model: TurfSegFormer,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    tile_size: int = 512,
) -> dict:
    model.eval()
    metrics = SegmentationMetrics(num_classes=2)
    total_loss = 0.0
    n_steps = 0

    for batch in tqdm(loader, desc="  Val  ", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        probs = model.predict(pixel_values, original_size=(tile_size, tile_size))
        pred = probs.argmax(dim=1)  # (B, H, W)

        # Loss at downsampled resolution
        logits_ds = model(pixel_values)["logits"]
        labels_ds = F.interpolate(
            labels.float().unsqueeze(1),
            size=logits_ds.shape[-2:],
            mode="nearest",
        ).squeeze(1).long()
        loss = F.cross_entropy(logits_ds, labels_ds, weight=class_weights.to(device), ignore_index=255)
        total_loss += loss.item()
        n_steps += 1

        metrics.update(pred.cpu().numpy(), labels.cpu().numpy())

    results = metrics.compute()
    results["loss"] = total_loss / max(n_steps, 1)
    return results


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.lr:
        cfg["training"]["learning_rate"] = args.lr

    device = get_device(args.device)
    print(f"\nDevice: {device}")
    print(f"Config: {args.config}")
    print(f"Data:   {args.data_dir}")
    print(f"Output: {args.output_dir}\n")

    # ---- Build feature extractor & datasets --------------------------------
    backbone_id = cfg["model"]["backbone"]
    feature_extractor = build_feature_extractor(backbone_id)

    train_transform = get_train_transform(cfg["data"]["tile_size"])
    val_transform = get_val_transform()

    train_dataset = TiledAerialDataset(
        args.data_dir, split="train",
        transform=train_transform,
        feature_extractor=feature_extractor,
    )
    val_dataset = TiledAerialDataset(
        args.data_dir, split="val",
        transform=val_transform,
        feature_extractor=feature_extractor,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ---- Class weights -------------------------------------------------------
    cw_config = cfg["training"].get("class_weights", [0.4, 1.6])
    class_weights = torch.tensor(cw_config, dtype=torch.float32)
    print(f"Class weights: background={class_weights[0]:.2f}, turf={class_weights[1]:.2f}")

    # ---- Model ---------------------------------------------------------------
    model = TurfSegFormer(
        backbone_id=backbone_id,
        num_labels=cfg["model"]["num_labels"],
        pretrained=cfg["model"]["pretrained"],
    ).to(device)

    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resumed from epoch {start_epoch - 1}")

    # ---- Optimizer & scheduler -----------------------------------------------
    total_epochs = cfg["training"]["epochs"]
    warmup_epochs = max(1, int(total_epochs * cfg["training"]["warmup_ratio"]))

    optimizer = AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # ---- W&B (optional) ------------------------------------------------------
    wandb_run = None
    if args.use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project="ottermap-turf-seg", config={**cfg, "device": str(device)})
        except ImportError:
            print("wandb not installed — skipping W&B logging")

    # ---- Training loop -------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_iou = 0.0
    patience_counter = 0
    patience = cfg["training"]["early_stopping_patience"]
    history = []

    print(f"\nStarting training: {total_epochs} epochs, {len(train_dataset)} train tiles, "
          f"{len(val_dataset)} val tiles\n")

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()
        print(f"Epoch {epoch + 1}/{total_epochs}  (lr={scheduler.get_last_lr()[0]:.2e})")

        train_stats = train_one_epoch(
            model, train_loader, optimizer, device, scaler, class_weights,
            grad_accum_steps=cfg["training"]["gradient_accumulation_steps"],
        )
        val_stats = validate(model, val_loader, device, class_weights, cfg["data"]["tile_size"])
        scheduler.step()

        elapsed = time.time() - t0
        print(f"  train_loss={train_stats['loss']:.4f}  val_loss={val_stats['loss']:.4f}  "
              f"turf_iou={val_stats['turf_iou']:.4f}  turf_f1={val_stats['turf_f1']:.4f}  "
              f"({elapsed:.0f}s)")

        # Log to W&B
        if wandb_run:
            wandb_run.log({
                "epoch": epoch + 1,
                "train/loss": train_stats["loss"],
                "val/loss": val_stats["loss"],
                "val/turf_iou": val_stats["turf_iou"],
                "val/mean_iou": val_stats["mean_iou"],
                "val/turf_f1": val_stats["turf_f1"],
                "lr": scheduler.get_last_lr()[0],
            })

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            **{f"val_{k}": v for k, v in val_stats.items()},
        })

        # Save best checkpoint
        if val_stats["turf_iou"] > best_iou:
            best_iou = val_stats["turf_iou"]
            patience_counter = 0
            model.save_checkpoint(
                output_dir / "best_model.pth",
                epoch=epoch,
                optimizer_state=optimizer.state_dict(),
                metrics=val_stats,
            )
            print(f"  ✓ New best Turf IoU: {best_iou:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {patience} epochs without improvement.")
                break

        # Periodic checkpoint
        if (epoch + 1) % 10 == 0:
            model.save_checkpoint(
                output_dir / f"epoch_{epoch + 1:03d}.pth",
                epoch=epoch,
                metrics=val_stats,
            )

    # Save training history
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  Training complete.")
    print(f"  Best Turf IoU: {best_iou:.4f}")
    print(f"  Best checkpoint: {output_dir / 'best_model.pth'}")
    print(f"{'='*50}")

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
