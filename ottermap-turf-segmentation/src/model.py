"""
model.py
--------
SegFormer semantic segmentation wrapper.

Wraps HuggingFace SegformerForSemanticSegmentation to provide:
  - Clean train/eval API
  - Test-time augmentation (TTA) via horizontal/vertical flips
  - Checkpoint save/load utilities
  - ONNX export
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TurfSegFormer(nn.Module):
    """
    SegFormer-b2 for binary turf/background segmentation.

    Parameters
    ----------
    backbone_id   : HuggingFace model identifier (default: nvidia/mit-b2)
    num_labels    : number of output classes (2: background + turf)
    pretrained    : whether to load pretrained ImageNet weights for the encoder
    """

    def __init__(
        self,
        backbone_id: str = "nvidia/mit-b2",
        num_labels: int = 2,
        pretrained: bool = True,
        id2label: Optional[dict] = None,
        label2id: Optional[dict] = None,
    ):
        super().__init__()

        from transformers import SegformerForSemanticSegmentation

        if id2label is None:
            id2label = {0: "background", 1: "turf"}
        if label2id is None:
            label2id = {"background": 0, "turf": 1}

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                backbone_id,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
        else:
            from transformers import SegformerConfig
            config = SegformerConfig.from_pretrained(
                backbone_id,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
            )
            self.model = SegformerForSemanticSegmentation(config)

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass.

        Parameters
        ----------
        pixel_values : (B, C, H, W) float32 tensor, ImageNet-normalised
        labels       : (B, H, W) int64 tensor (optional, for loss computation)

        Returns
        -------
        dict with keys:
            logits : (B, num_labels, H/4, W/4) — raw logits at 1/4 resolution
            loss   : scalar cross-entropy loss (only if labels provided)
        """
        outputs = self.model(pixel_values=pixel_values, labels=labels)

        result = {
            "logits": outputs.logits,  # (B, C, H/4, W/4)
        }
        if labels is not None and hasattr(outputs, "loss") and outputs.loss is not None:
            result["loss"] = outputs.loss

        return result

    def predict(
        self,
        pixel_values: torch.Tensor,
        original_size: Optional[tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        Run forward pass and upsample logits to the target resolution.

        Parameters
        ----------
        pixel_values  : (B, C, H, W) float32
        original_size : (H_out, W_out) to upsample to; if None uses H, W of pixel_values

        Returns
        -------
        probs : (B, num_labels, H_out, W_out) float32 softmax probabilities
        """
        self.eval()
        with torch.no_grad():
            out = self.forward(pixel_values)
            logits = out["logits"]  # (B, C, h, w) at 1/4 resolution

        if original_size is None:
            original_size = (pixel_values.shape[2], pixel_values.shape[3])

        upsampled = F.interpolate(
            logits,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )
        probs = torch.softmax(upsampled, dim=1)
        return probs

    def predict_with_tta(
        self,
        pixel_values: torch.Tensor,
        original_size: Optional[tuple[int, int]] = None,
        flips: list[str] | None = None,
    ) -> torch.Tensor:
        """
        Inference with test-time augmentation (TTA).
        Averages predictions across original + flipped versions.

        Parameters
        ----------
        pixel_values : (B, C, H, W) float32
        original_size : target output resolution
        flips        : list of flip types to apply, e.g. ["horizontal", "vertical"]

        Returns
        -------
        probs : (B, num_labels, H_out, W_out) averaged softmax probabilities
        """
        if flips is None:
            flips = ["horizontal", "vertical"]

        probs_accum = self.predict(pixel_values, original_size)
        n_augs = 1

        for flip in flips:
            if flip == "horizontal":
                flipped = torch.flip(pixel_values, dims=[3])
            elif flip == "vertical":
                flipped = torch.flip(pixel_values, dims=[2])
            elif flip == "both":
                flipped = torch.flip(pixel_values, dims=[2, 3])
            else:
                continue

            p = self.predict(flipped, original_size)

            # Un-flip the prediction
            if flip == "horizontal":
                p = torch.flip(p, dims=[3])
            elif flip == "vertical":
                p = torch.flip(p, dims=[2])
            elif flip == "both":
                p = torch.flip(p, dims=[2, 3])

            probs_accum = probs_accum + p
            n_augs += 1

        return probs_accum / n_augs

    # ------------------------------------------------------------------
    # Checkpoint utilities
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        path: str | Path,
        epoch: int,
        optimizer_state: Optional[dict] = None,
        metrics: Optional[dict] = None,
    ) -> None:
        """Save model checkpoint (.pth)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "metrics": metrics or {},
        }
        if optimizer_state is not None:
            payload["optimizer_state_dict"] = optimizer_state
        torch.save(payload, path)
        print(f"Checkpoint saved → {path}")

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        backbone_id: str = "nvidia/mit-b2",
        num_labels: int = 2,
        device: str = "cpu",
    ) -> "TurfSegFormer":
        """Load a TurfSegFormer from a .pth checkpoint."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        model = cls(backbone_id=backbone_id, num_labels=num_labels, pretrained=False)
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        print(f"Loaded checkpoint from {path} (epoch {checkpoint.get('epoch', '?')})")
        return model

    def export_onnx(
        self,
        output_path: str | Path,
        tile_size: int = 512,
        opset: int = 17,
    ) -> None:
        """Export model to ONNX format for deployment."""
        import torch.onnx

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        dummy = torch.randn(1, 3, tile_size, tile_size)
        self.eval()

        torch.onnx.export(
            self,
            (dummy,),
            str(output_path),
            opset_version=opset,
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
        )
        print(f"ONNX model exported → {output_path}")


def build_feature_extractor(backbone_id: str = "nvidia/mit-b2"):
    """
    Build a HuggingFace SegformerImageProcessor for the given backbone.
    Returns the processor (handles normalization + resizing).
    """
    from transformers import SegformerImageProcessor
    processor = SegformerImageProcessor.from_pretrained(backbone_id)
    # Ensure it doesn't resize away from our 512×512 tiles
    processor.do_resize = False
    return processor
