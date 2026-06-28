#!/usr/bin/env python3
"""
prepare_dataset.py
------------------
Convert raw GeoTIFF imagery + GeoJSON annotations into training-ready
512×512 image/mask tile pairs.

Pipeline:
  1. For each (image.tiff, annotation.geojson) pair:
     a. Parse GeoTIFF spatial bounds
     b. Rasterize GeoJSON polygons → full-resolution binary mask
     c. Slide a 512×512 window (stride 256) across the image
     d. Save non-empty or randomly-sampled tiles to train/ or val/ splits

Usage:
    python scripts/prepare_dataset.py \\
        --imagery_dir data/raw/imagery \\
        --annotations_dir data/raw/annotations \\
        --output_dir data/tiles \\
        --tile_size 512 \\
        --stride 256 \\
        --val_split 0.15 \\
        --hold_out_image 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.geo_utils import parse_geotiff_bounds, rasterize_geojson


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare tiled dataset from GeoTIFF + GeoJSON pairs")
    p.add_argument("--imagery_dir", required=True, help="Directory with .tiff files")
    p.add_argument("--annotations_dir", required=True, help="Directory with .geojson annotation files")
    p.add_argument("--output_dir", required=True, help="Output directory for tiles")
    p.add_argument("--tile_size", type=int, default=512)
    p.add_argument("--stride", type=int, default=256)
    p.add_argument("--val_split", type=float, default=0.15,
                   help="Fraction of tiles from training images to use for validation")
    p.add_argument("--hold_out_image", type=int, default=3,
                   help="Image number to hold out entirely as test set (0 = no holdout)")
    p.add_argument("--min_turf_ratio", type=float, default=0.005,
                   help="Minimum fraction of turf pixels to keep a tile (filters near-empty tiles)")
    p.add_argument("--keep_background_ratio", type=float, default=0.3,
                   help="Fraction of background-only tiles to keep (class balance)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def extract_tiles(
    image_array: np.ndarray,
    mask_array: np.ndarray,
    tile_size: int,
    stride: int,
    image_id: str,
    min_turf_ratio: float,
    keep_background_ratio: float,
    rng: random.Random,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """
    Slide a window over (image_array, mask_array) and return valid tiles.

    Returns
    -------
    list of (image_tile, mask_tile, tile_name) tuples
    """
    H, W = image_array.shape[:2]
    tiles = []

    for r in range(0, H - tile_size + 1, stride):
        for c in range(0, W - tile_size + 1, stride):
            img_tile = image_array[r: r + tile_size, c: c + tile_size]
            mask_tile = mask_array[r: r + tile_size, c: c + tile_size]

            turf_ratio = float(mask_tile.sum()) / (tile_size * tile_size)
            is_background = turf_ratio < min_turf_ratio

            if is_background and rng.random() > keep_background_ratio:
                continue  # Discard most background-only tiles for class balance

            name = f"{image_id}_r{r:05d}_c{c:05d}"
            tiles.append((img_tile, mask_tile, name))

    return tiles


def save_tiles(
    tiles: list[tuple[np.ndarray, np.ndarray, str]],
    output_dir: Path,
    split: str,
) -> int:
    """Save tile pairs to output_dir/split/{images,masks}/."""
    img_out = output_dir / split / "images"
    mask_out = output_dir / split / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    saved = 0
    for img_tile, mask_tile, name in tiles:
        Image.fromarray(img_tile.astype(np.uint8)).save(img_out / f"{name}.png")
        # Masks stored as 0/255 for easy visualization (PIL uses uint8)
        Image.fromarray((mask_tile * 255).astype(np.uint8)).save(mask_out / f"{name}.png")
        saved += 1

    return saved


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    imagery_dir = Path(args.imagery_dir)
    annotations_dir = Path(args.annotations_dir)
    output_dir = Path(args.output_dir)

    # Find matching pairs by stem (e.g. "1.tiff" ↔ "1.geojson")
    tiff_files = sorted(imagery_dir.glob("*.tiff")) + sorted(imagery_dir.glob("*.tif"))
    if not tiff_files:
        print(f"ERROR: No .tiff files found in {imagery_dir}")
        sys.exit(1)

    print(f"\nFound {len(tiff_files)} imagery files")
    print(f"Tile size: {args.tile_size}px | Stride: {args.stride}px | "
          f"Val split: {args.val_split:.0%} | Hold-out image: {args.hold_out_image}")
    print("-" * 60)

    stats = {"train": 0, "val": 0, "test": 0}
    all_turf_pixels, all_total_pixels = 0, 0

    for tiff_path in tiff_files:
        stem = tiff_path.stem
        geojson_path = annotations_dir / f"{stem}.geojson"

        if not geojson_path.exists():
            print(f"  SKIP {tiff_path.name} — no matching annotation found at {geojson_path}")
            continue

        is_holdout = (args.hold_out_image > 0 and stem == str(args.hold_out_image))
        split_label = "test" if is_holdout else "train"

        print(f"\n[{'TEST HOLDOUT' if is_holdout else 'TRAINING'}] Processing {tiff_path.name}...")

        # 1. Parse bounds
        bounds = parse_geotiff_bounds(tiff_path)
        print(f"  Image: {bounds['width']}×{bounds['height']}px, "
              f"bounds: ({bounds['lon_min']:.4f}, {bounds['lat_min']:.4f}) → "
              f"({bounds['lon_max']:.4f}, {bounds['lat_max']:.4f})")

        # 2. Load image
        img_array = np.array(Image.open(tiff_path).convert("RGB"), dtype=np.uint8)

        # 3. Rasterize annotations
        mask_array = rasterize_geojson(geojson_path, bounds)
        turf_px = int(mask_array.sum())
        total_px = mask_array.size
        all_turf_pixels += turf_px
        all_total_pixels += total_px
        print(f"  Turf pixels: {turf_px:,} / {total_px:,} ({turf_px/total_px:.1%})")

        # 4. Extract tiles
        tiles = extract_tiles(
            img_array, mask_array,
            tile_size=args.tile_size,
            stride=args.stride,
            image_id=stem,
            min_turf_ratio=args.min_turf_ratio,
            keep_background_ratio=args.keep_background_ratio,
            rng=rng,
        )
        print(f"  Extracted {len(tiles)} valid tiles")

        if is_holdout:
            saved = save_tiles(tiles, output_dir, "test")
            stats["test"] += saved
            print(f"  Saved {saved} tiles to test/")
        else:
            # Split into train / val
            rng.shuffle(tiles)
            n_val = max(1, int(len(tiles) * args.val_split))
            val_tiles = tiles[:n_val]
            train_tiles = tiles[n_val:]

            saved_train = save_tiles(train_tiles, output_dir, "train")
            saved_val = save_tiles(val_tiles, output_dir, "val")
            stats["train"] += saved_train
            stats["val"] += saved_val
            print(f"  Saved {saved_train} train tiles, {saved_val} val tiles")

    # Save dataset manifest
    manifest = {
        "tile_size": args.tile_size,
        "stride": args.stride,
        "val_split": args.val_split,
        "hold_out_image": args.hold_out_image,
        "splits": stats,
        "global_turf_ratio": float(all_turf_pixels) / max(all_total_pixels, 1),
    }
    manifest_path = output_dir / "dataset_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 60)
    print("  DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print(f"  Train tiles : {stats['train']:,}")
    print(f"  Val tiles   : {stats['val']:,}")
    print(f"  Test tiles  : {stats['test']:,}")
    print(f"  Global turf ratio: {manifest['global_turf_ratio']:.2%}")
    print(f"  Manifest saved → {manifest_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
