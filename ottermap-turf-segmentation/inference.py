#!/usr/bin/env python3
"""
inference.py
------------
Main inference entrypoint for the Ottermap turf segmentation pipeline.
Produces GIS-compatible GeoJSON outputs and visual overlays.

Usage:
    # Single image
    python inference.py --image input_image.tif

    # Directory of images
    python inference.py --input ./images/

    # With custom checkpoint
    python inference.py --image input_image.tif --checkpoint checkpoints/best_model.pth

    # Export as Shapefile instead of GeoJSON
    python inference.py --image input_image.tif --format shp

    # Disable TTA (faster but slightly less accurate)
    python inference.py --image input_image.tif --no_tta
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Allow running without installing the package
sys.path.insert(0, str(Path(__file__).parent))


# ---------------------------------------------------------------------------
# Default checkpoint path — updated after training
# ---------------------------------------------------------------------------
DEFAULT_CHECKPOINT = "checkpoints/best_model.pth"
DEFAULT_BACKBONE = "nvidia/mit-b2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ottermap Turf Segmentation — Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference.py --image field.tif
  python inference.py --input ./aerial_images/
  python inference.py --image field.tif --checkpoint checkpoints/best_model.pth
  python inference.py --image field.tif --format shp --output_dir results/
        """,
    )

    # Input — one of --image or --input required
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single GeoTIFF image (.tif / .tiff)")
    group.add_argument("--input", type=str, help="Path to a directory of GeoTIFF images")

    p.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"Path to model checkpoint .pth file (default: {DEFAULT_CHECKPOINT})",
    )
    p.add_argument(
        "--backbone",
        default=DEFAULT_BACKBONE,
        help=f"SegFormer backbone HuggingFace ID (default: {DEFAULT_BACKBONE})",
    )
    p.add_argument("--output_dir", default="outputs", help="Directory for outputs (default: outputs/)")
    p.add_argument(
        "--format",
        choices=["geojson", "shp", "both"],
        default="geojson",
        help="Vector output format (default: geojson)",
    )
    p.add_argument("--tile_size", type=int, default=512, help="Inference tile size (default: 512)")
    p.add_argument("--stride", type=int, default=256, help="Tile stride — smaller = more overlap (default: 256)")
    p.add_argument("--conf_threshold", type=float, default=0.5, help="Confidence threshold (default: 0.5)")
    p.add_argument("--min_area_px", type=int, default=100, help="Min polygon area in pixels (default: 100)")
    p.add_argument("--no_tta", action="store_true", help="Disable test-time augmentation (faster)")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (auto-detected if not set)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--no_overlay", action="store_true", help="Skip saving visual overlay PNG")
    return p.parse_args()


def get_device(requested: str | None):
    import torch
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_tiff_paths(args: argparse.Namespace) -> list[Path]:
    """Return list of GeoTIFF paths from --image or --input argument."""
    if args.image:
        p = Path(args.image)
        if not p.exists():
            print(f"ERROR: File not found: {p}")
            sys.exit(1)
        if p.suffix.lower() not in (".tif", ".tiff"):
            print(f"WARNING: {p.name} may not be a GeoTIFF (extension: {p.suffix})")
        return [p]
    else:
        d = Path(args.input)
        if not d.is_dir():
            print(f"ERROR: Input directory not found: {d}")
            sys.exit(1)
        paths = sorted(d.glob("*.tiff")) + sorted(d.glob("*.tif"))
        if not paths:
            print(f"ERROR: No .tiff/.tif files found in {d}")
            sys.exit(1)
        return paths


def run_inference(
    tiff_path: Path,
    model,
    feature_extractor,
    device,
    tile_size: int,
    stride: int,
    use_tta: bool,
    conf_threshold: float,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sliding-window inference on a GeoTIFF.
    Returns (binary_mask, confidence_map) both of shape (H, W).
    """
    import torch
    from torch.utils.data import DataLoader

    from src.dataset import TiledInferenceDataset, stitch_predictions

    img_array = np.array(Image.open(tiff_path).convert("RGB"), dtype=np.uint8)
    H, W = img_array.shape[:2]
    print(f"    Image: {W}×{H}px")

    dataset = TiledInferenceDataset(
        image_array=img_array,
        tile_size=tile_size,
        stride=stride,
        feature_extractor=feature_extractor,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(4, batch_size),
        pin_memory=(device.type == "cuda"),
    )

    print(f"    Tiles: {len(dataset)} ({tile_size}×{tile_size}px, stride={stride})")

    predictions = []
    with torch.no_grad():
        from tqdm import tqdm
        for batch in tqdm(loader, desc="    Running inference", leave=False):
            pv = batch["pixel_values"].to(device)
            rows = batch["row"].numpy()
            cols = batch["col"].numpy()

            if use_tta:
                probs = model.predict_with_tta(pv, original_size=(tile_size, tile_size))
            else:
                probs = model.predict(pv, original_size=(tile_size, tile_size))

            probs_np = probs.cpu().numpy()
            for b in range(probs_np.shape[0]):
                predictions.append((int(rows[b]), int(cols[b]), probs_np[b]))

    logit_map = stitch_predictions(predictions, H, W, num_classes=2, tile_size=tile_size)
    confidence_map = logit_map[1]  # turf class
    binary_mask = (confidence_map >= conf_threshold).astype(np.uint8)

    n_turf_px = int(binary_mask.sum())
    print(f"    Turf pixels detected: {n_turf_px:,} / {H*W:,} ({n_turf_px/(H*W)*100:.1f}%)")

    return binary_mask, confidence_map


def save_overlay(
    tiff_path: Path,
    pred_mask: np.ndarray,
    output_path: Path,
    alpha: float = 0.45,
    overlay_color: tuple[int, int, int] = (0, 220, 70),
) -> None:
    """Save a visual overlay with predicted turf highlighted in green."""
    base = Image.open(tiff_path).convert("RGB")
    green = Image.new("RGB", base.size, overlay_color)
    mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8), mode="L")
    # Blend: keep original where mask=0, overlay where mask=1
    result = Image.composite(
        Image.blend(base, green, alpha),
        base,
        mask_img,
    )
    result.save(str(output_path), quality=92)


def process_image(
    tiff_path: Path,
    model,
    feature_extractor,
    device,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict:
    """Process one image end-to-end. Returns a result summary dict."""
    from src.geo_utils import (
        compute_gsd,
        mask_to_geojson,
        parse_geotiff_bounds,
        save_geojson,
        save_shapefile,
    )

    stem = tiff_path.stem
    print(f"\n  [{stem}] {tiff_path.name}")

    t0 = time.time()

    # --- Parse spatial bounds ---
    bounds = parse_geotiff_bounds(tiff_path)
    gsd_x, gsd_y = compute_gsd(bounds)
    print(f"    GSD: {gsd_x:.3f}m × {gsd_y:.3f}m/px | CRS: WGS84")

    # --- Run inference ---
    pred_mask, confidence_map = run_inference(
        tiff_path, model, feature_extractor, device,
        tile_size=args.tile_size,
        stride=args.stride,
        use_tta=not args.no_tta,
        conf_threshold=args.conf_threshold,
        batch_size=args.batch_size,
    )

    # --- GeoJSON export ---
    geojson_dict = mask_to_geojson(
        pred_mask,
        bounds,
        confidence_map=confidence_map,
        min_area_px=args.min_area_px,
        source_image=tiff_path.name,
    )
    n_polygons = len(geojson_dict["features"])
    print(f"    Polygons vectorized: {n_polygons}")

    result_paths = []

    if args.format in ("geojson", "both"):
        gj_dir = output_dir / "geojson"
        gj_dir.mkdir(parents=True, exist_ok=True)
        gj_path = gj_dir / f"{stem}.geojson"
        save_geojson(geojson_dict, gj_path)
        print(f"    GeoJSON → {gj_path}")
        result_paths.append(str(gj_path))

    if args.format in ("shp", "both"):
        shp_dir = output_dir / "shapefiles"
        shp_dir.mkdir(parents=True, exist_ok=True)
        shp_path = shp_dir / f"{stem}.shp"
        try:
            save_shapefile(geojson_dict, shp_path)
            print(f"    Shapefile → {shp_path}")
            result_paths.append(str(shp_path))
        except ImportError as e:
            print(f"    WARNING: {e}")

    # --- Overlay ---
    if not args.no_overlay:
        overlay_dir = output_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = overlay_dir / f"{stem}_prediction.jpg"
        save_overlay(tiff_path, pred_mask, overlay_path)
        print(f"    Overlay → {overlay_path}")
        result_paths.append(str(overlay_path))

    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.1f}s")

    return {
        "image": tiff_path.name,
        "polygons": n_polygons,
        "turf_pixels": int(pred_mask.sum()),
        "outputs": result_paths,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> None:
    args = parse_args()

    print("\n" + "=" * 60)
    print("  OTTERMAP TURF SEGMENTATION — INFERENCE")
    print("=" * 60)

    # ---- Device ----
    import torch
    device = get_device(args.device)
    print(f"  Device:     {device}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  TTA:        {'off' if args.no_tta else 'on (horizontal + vertical flips)'}")
    print(f"  Threshold:  {args.conf_threshold}")
    print(f"  Output:     {args.output_dir}/")

    # ---- Load model ----
    from src.model import TurfSegFormer, build_feature_extractor

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"\nERROR: Checkpoint not found at {checkpoint_path}")
        print("Please either:")
        print("  1. Run training first:  python scripts/train.py --data_dir data/tiles")
        print("  2. Download weights from the release and place at: checkpoints/best_model.pth")
        sys.exit(1)

    print("\n  Loading model...", end=" ", flush=True)
    model = TurfSegFormer.load_checkpoint(
        checkpoint_path,
        backbone_id=args.backbone,
        device=str(device),
    )
    model.to(device)
    model.eval()
    feature_extractor = build_feature_extractor(args.backbone)
    print("Ready.")

    # ---- Collect inputs ----
    tiff_paths = collect_tiff_paths(args)
    print(f"\n  Images to process: {len(tiff_paths)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Process ----
    all_results = []
    for tiff_path in tiff_paths:
        result = process_image(tiff_path, model, feature_extractor, device, args, output_dir)
        all_results.append(result)

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("  INFERENCE COMPLETE")
    print("=" * 60)
    total_polygons = sum(r["polygons"] for r in all_results)
    total_time = sum(r["elapsed_s"] for r in all_results)
    print(f"  Images processed  : {len(all_results)}")
    print(f"  Total polygons    : {total_polygons}")
    print(f"  Total time        : {total_time:.1f}s")
    print(f"  Outputs in        : {output_dir.resolve()}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
