"""
Ottermap Turf Segmentation — source package.
"""
from .geo_utils import (
    parse_geotiff_bounds,
    geo_to_pixel,
    pixel_to_geo,
    rasterize_geojson,
    mask_to_geojson,
    save_geojson,
    save_shapefile,
    compute_gsd,
)
from .dataset import TiledAerialDataset, TiledInferenceDataset, stitch_predictions
from .model import TurfSegFormer, build_feature_extractor
from .augmentations import get_train_transform, get_val_transform
from .metrics import SegmentationMetrics, binary_iou, binary_dice

__all__ = [
    "parse_geotiff_bounds",
    "geo_to_pixel",
    "pixel_to_geo",
    "rasterize_geojson",
    "mask_to_geojson",
    "save_geojson",
    "save_shapefile",
    "compute_gsd",
    "TiledAerialDataset",
    "TiledInferenceDataset",
    "stitch_predictions",
    "TurfSegFormer",
    "build_feature_extractor",
    "get_train_transform",
    "get_val_transform",
    "SegmentationMetrics",
    "binary_iou",
    "binary_dice",
]
