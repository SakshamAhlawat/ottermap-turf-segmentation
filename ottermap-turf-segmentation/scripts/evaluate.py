#!/usr/bin/env python3
"""
evaluate.py
-----------
Run evaluation on a validation or test split, generate visual overlays,
and compute + print metrics.

Usage:
    python scripts/evaluate.py \\
        --checkpoint checkpoints/best_model.pth \\
        --imagery_dir data/raw/imagery \\
        --annotations_dir data/raw/annotations \\
        --image_ids 3 \\
        --output_dir results/val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.geo_utils import (
    mask_to_geojson,
    parse_geotiff_bounds,
    rasterize_geojson,
    save_geojson,
)
from src.metrics import SegmentationMetrics, binary_iou, binary_dice


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate turf segmentation model")
    p.add_argument("--checkpoint", required=True, help="Path to .pth model checkpoint")
    p.add_argument("--imagery_dir", required=True)
    p.add_argument("--annotations_dir", required=True)
    p.add_argument("--image_ids", nargs="+", default=None,
                   help="Image stems to evaluate (e.g. 1 2 3); default = all")
    p.add_argument("--output_dir", default="results/eval")
    p.add_argument("--tile_size", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--device", default=None)
    p.add_argument("--tta", action="store_true", default=True)
    p.add_argument("--conf_threshold", type=float, default=0.5)
    return p.parse_args()


def run_inference_on_image(
    tiff_path: Path,
    model,
    feature_extractor,
    tile_size: int,
    stride: int,
    device,
    use_tta: bool,
    conf_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run sliding-window inference on a full GeoTIFF.
    Returns (pred_mask, confidence_map) as (H, W) numpy arrays.
    """
    import torch
    from src.dataset import TiledInferenceDataset, stitch_predictions
    from torch.utils.data import DataLoader

    img_array = np.array(Image.open(tiff_path).convert("RGB"), dtype=np.uint8)
    H, W = img_array.shape[:2]

    inf_dataset = TiledInferenceDataset(
        image_array=img_array,
        tile_size=tile_size,
        stride=stride,
        feature_extractor=feature_extractor,
    )
    loader = DataLoader(inf_dataset, batch_size=4, shuffle=False, num_workers=2)

    predictions = []
    for batch in tqdm(loader, desc="  Inference", leave=False):
        pv = batch["pixel_values"].to(device)
        rows = batch["row"].numpy()
        cols = batch["col"].numpy()

        if use_tta:
            probs = model.predict_with_tta(pv, original_size=(tile_size, tile_size))
        else:
            probs = model.predict(pv, original_size=(tile_size, tile_size))

        probs_np = probs.cpu().numpy()  # (B, C, H, W)
        for b in range(probs_np.shape[0]):
            predictions.append((int(rows[b]), int(cols[b]), probs_np[b]))

    # Stitch into full-resolution probability map
    logit_map = stitch_predictions(predictions, H, W, num_classes=2, tile_size=tile_size)
    confidence_map = logit_map[1]  # turf class probability
    pred_mask = (confidence_map >= conf_threshold).astype(np.uint8)

    return pred_mask, confidence_map


def create_overlay(
    image_path: Path,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
    alpha: float = 0.4,
) -> Image.Image:
    """Create a visual overlay of predictions (green) and optional GT (red outline)."""
    base = Image.open(image_path).convert("RGB")
    overlay = base.copy()
    draw = ImageDraw.Draw(overlay)

    # Predicted turf = green overlay
    green_layer = Image.new("RGB", base.size, (0, 200, 60))
    mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8), mode="L")
    base.paste(green_layer, mask=mask_img)

    return base


def main() -> None:
    args = parse_args()

    import torch
    device_str = args.device
    if not device_str:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    from src.model import TurfSegFormer, build_feature_extractor
    model = TurfSegFormer.load_checkpoint(args.checkpoint, device=device_str)
    model.to(device)
    model.eval()
    feature_extractor = build_feature_extractor()

    imagery_dir = Path(args.imagery_dir)
    annotations_dir = Path(args.annotations_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "geojson").mkdir(exist_ok=True)

    tiff_files = sorted(imagery_dir.glob("*.tiff")) + sorted(imagery_dir.glob("*.tif"))
    if args.image_ids:
        tiff_files = [f for f in tiff_files if f.stem in args.image_ids]

    global_metrics = SegmentationMetrics(num_classes=2)
    per_image_results = []

    for tiff_path in tiff_files:
        stem = tiff_path.stem
        print(f"\nEvaluating image: {tiff_path.name}")

        bounds = parse_geotiff_bounds(tiff_path)

        pred_mask, confidence_map = run_inference_on_image(
            tiff_path, model, feature_extractor,
            args.tile_size, args.stride, device,
            args.tta, args.conf_threshold,
        )

        geojson_path = annotations_dir / f"{stem}.geojson"
        gt_mask = None
        if geojson_path.exists():
            gt_mask = rasterize_geojson(geojson_path, bounds)
            iou = binary_iou(pred_mask, gt_mask)
            dice = binary_dice(pred_mask, gt_mask)
            print(f"  Turf IoU: {iou:.4f} | Dice: {dice:.4f}")
            global_metrics.update(pred_mask, gt_mask)
            per_image_results.append({"image": stem, "iou": iou, "dice": dice})

        # Save overlay
        overlay = create_overlay(tiff_path, pred_mask, gt_mask)
        overlay_path = output_dir / f"{stem}_overlay.jpg"
        overlay.save(str(overlay_path), quality=90)
        print(f"  Overlay saved → {overlay_path}")

        # Save GeoJSON
        gj = mask_to_geojson(
            pred_mask, bounds,
            confidence_map=confidence_map,
            source_image=tiff_path.name,
        )
        gj_path = output_dir / "geojson" / f"{stem}_predictions.geojson"
        save_geojson(gj, gj_path)
        print(f"  GeoJSON saved → {gj_path} ({len(gj['features'])} polygons)")

    # Global summary
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    if per_image_results:
        for r in per_image_results:
            print(f"  Image {r['image']:>4}: IoU={r['iou']:.4f}  Dice={r['dice']:.4f}")
        print("-" * 60)
        global_results = global_metrics.compute()
        global_metrics.print_summary(global_results)


if __name__ == "__main__":
    main()
