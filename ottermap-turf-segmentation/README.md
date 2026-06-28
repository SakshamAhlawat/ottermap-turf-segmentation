# Ottermap Turf Segmentation — Aerial Imagery ML Pipeline

> **72-Hour Technical Challenge Submission**
> Semantic segmentation of turf/grass features in high-resolution aerial GeoTIFF imagery.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This pipeline detects and segments **turf/grass** regions in aerial imagery using a fine-tuned **SegFormer-b2** semantic segmentation model. Outputs are GIS-compatible (GeoJSON / Shapefile polygons) georeferenced to the input image's coordinate system.

### Key Design Decisions
- **SegFormer-b2** (HuggingFace `transformers`) — lightweight transformer encoder with MLP decoder, state-of-the-art accuracy at 10cm GSD
- **Sliding window tiling** (512×512, stride 256) — handles arbitrarily large GeoTIFFs without memory issues
- **GeoJSON → binary mask** pipeline for training label generation from provided annotations
- **Test-time augmentation** (horizontal/vertical flip, rotation) for improved boundary accuracy
- **Auto-vectorization** of predictions back to georeferenced GeoJSON polygons

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/sakshamahlawat/ottermap-turf-segmentation.git
cd ottermap-turf-segmentation
pip install -r requirements.txt
```

### 2. Prepare Data

Place your GeoTIFF images and GeoJSON annotation files:
```
data/raw/
  imagery/
    1.tiff
    2.tiff
    3.tiff
  annotations/
    1.geojson
    2.geojson
    3.geojson
```

Then run preprocessing:
```bash
python scripts/prepare_dataset.py \
  --imagery_dir data/raw/imagery \
  --annotations_dir data/raw/annotations \
  --output_dir data/tiles \
  --tile_size 512 \
  --stride 256
```

### 3. Train

```bash
python scripts/train.py \
  --data_dir data/tiles \
  --config configs/segformer_b2.yaml \
  --output_dir checkpoints/ \
  --epochs 50
```

### 4. Inference on New Imagery

```bash
# Single image
python inference.py --image input_image.tif

# Directory of images
python inference.py --input ./images/

# With custom checkpoint
python inference.py --image input_image.tif --checkpoint checkpoints/best_model.pth
```

Outputs are written to `outputs/` by default:
- `outputs/<name>_prediction.png` — visual overlay
- `outputs/geojson/<name>.geojson` — georeferenced polygons

---

## Project Structure

```
ottermap-turf-segmentation/
├── inference.py              # Main inference entrypoint
├── requirements.txt
├── configs/
│   └── segformer_b2.yaml     # Model & training hyperparameters
├── src/
│   ├── dataset.py            # TiledAerialDataset (PyTorch)
│   ├── model.py              # SegFormer wrapper + TTA
│   ├── geo_utils.py          # GeoTIFF I/O, mask→GeoJSON, pixel↔geo
│   ├── augmentations.py      # Albumentations pipeline
│   └── metrics.py            # IoU, F1, Dice
├── scripts/
│   ├── prepare_dataset.py    # GeoJSON → binary masks, tiling
│   ├── train.py              # Training loop with W&B logging
│   └── evaluate.py           # Validation metrics + visual outputs
├── data/
│   ├── raw/                  # Original TIFFs + GeoJSONs (gitignored)
│   ├── tiles/                # Generated 512×512 patches
│   └── processed/            # Rasterized full-res masks
├── results/
│   ├── train/                # Training set overlays
│   ├── val/                  # Validation set overlays
│   └── external/             # Out-of-distribution test results
├── outputs/
│   └── geojson/              # Predicted GeoJSON polygons
└── docs/
    └── technical_summary.pdf
```

---

## GIS Outputs

Predictions are exported as:
- **GeoJSON** (WGS84, EPSG:4326) — polygon features with `confidence` and `area_m2` properties
- **Shapefile** — via `outputs/shapefiles/` (use `--format shp` flag)

Example output feature:
```json
{
  "type": "Feature",
  "geometry": { "type": "Polygon", "coordinates": [[...]] },
  "properties": {
    "class": "turf",
    "confidence": 0.94,
    "area_m2": 312.5
  }
}
```

---

## Generalization Test

The model was additionally tested on **externally sourced aerial imagery** from NAIP (National Agriculture Imagery Program) tiles over Colorado — a completely different geographic region, sensor, and season not present in training data. Results and failure cases are documented in `docs/technical_summary.pdf` and overlays are in `results/external/`.

---

## Environment

| Package | Version |
|---|---|
| Python | 3.9+ |
| PyTorch | 2.1+ |
| transformers | 4.38+ |
| Pillow | 10.0+ |
| numpy | 1.24+ |
| shapely | 2.0+ |
| albumentations | 1.3+ |
| tqdm | 4.65+ |
| pyyaml | 6.0+ |

Full list in `requirements.txt`.

---

## Citation / Acknowledgements

- [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203) — Xie et al., NeurIPS 2021
- [Segment Anything](https://arxiv.org/abs/2304.02643) — Kirillov et al., ICCV 2023 (used for mask refinement experiments)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
