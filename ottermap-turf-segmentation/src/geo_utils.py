"""
geo_utils.py
------------
Geospatial utilities for the Ottermap turf segmentation pipeline.

Handles:
  - Reading GeoTIFF images with their spatial metadata
  - Rasterizing GeoJSON polygon annotations → binary masks
  - Converting pixel-space predicted masks → georeferenced GeoJSON polygons
  - Pixel ↔ geographic coordinate transforms
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Coordinate utilities (pure Python, no rasterio required at import time)
# ---------------------------------------------------------------------------

def parse_geotiff_bounds(tiff_path: str | Path) -> dict:
    """
    Extract spatial bounds and transform from a GeoTIFF using PIL tag parsing.
    Returns a dict with keys: lon_min, lon_max, lat_min, lat_max, width, height, crs_wkt.
    """
    img = Image.open(tiff_path)
    tag_v2 = getattr(img, "tag_v2", {})

    # ModelTiepointTag (33922) contains: [I,J,K, X,Y,Z, ...] repeated for each tiepoint
    tiepoints = tag_v2.get(33922, None)
    # ModelPixelScaleTag (33550) contains: [ScaleX, ScaleY, ScaleZ]
    pixel_scale = tag_v2.get(33550, None)
    # GeoAsciiParamsTag (34737)
    crs_wkt = tag_v2.get(34737, "WGS 84")

    width, height = img.size
    img.close()

    if tiepoints is not None:
        # Multiple tiepoints → find corners
        tp = list(tiepoints)
        # Group into sets of 6
        points = [tp[i:i+6] for i in range(0, len(tp), 6)]
        lons = [p[3] for p in points]
        lats = [p[4] for p in points]
        lon_min, lon_max = min(lons), max(lons)
        lat_min, lat_max = min(lats), max(lats)
    elif pixel_scale is not None:
        raise ValueError("Single tiepoint + PixelScale not yet supported; "
                         "use rasterio for this file.")
    else:
        raise ValueError(f"Cannot determine spatial extent from {tiff_path}. "
                         "File may not be a valid GeoTIFF.")

    return {
        "lon_min": lon_min,
        "lon_max": lon_max,
        "lat_min": lat_min,
        "lat_max": lat_max,
        "width": width,
        "height": height,
        "crs_wkt": crs_wkt,
    }


def geo_to_pixel(
    lon: float,
    lat: float,
    bounds: dict,
) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) to image (col, row) pixel coordinates."""
    col = (lon - bounds["lon_min"]) / (bounds["lon_max"] - bounds["lon_min"]) * bounds["width"]
    row = (1.0 - (lat - bounds["lat_min"]) / (bounds["lat_max"] - bounds["lat_min"])) * bounds["height"]
    return col, row


def pixel_to_geo(
    col: float,
    row: float,
    bounds: dict,
) -> tuple[float, float]:
    """Convert image (col, row) pixel coordinates to WGS84 (lon, lat)."""
    lon = bounds["lon_min"] + (col / bounds["width"]) * (bounds["lon_max"] - bounds["lon_min"])
    lat = bounds["lat_max"] - (row / bounds["height"]) * (bounds["lat_max"] - bounds["lat_min"])
    return lon, lat


def compute_gsd(bounds: dict) -> tuple[float, float]:
    """
    Approximate ground sample distance in metres per pixel (x, y).
    Uses the equirectangular approximation — accurate to <1% for small extents.
    """
    lat_mid = (bounds["lat_min"] + bounds["lat_max"]) / 2.0
    lat_rad = math.radians(lat_mid)
    m_per_deg_lon = 111_320.0 * math.cos(lat_rad)
    m_per_deg_lat = 110_540.0
    dlon = bounds["lon_max"] - bounds["lon_min"]
    dlat = bounds["lat_max"] - bounds["lat_min"]
    gsd_x = (dlon * m_per_deg_lon) / bounds["width"]
    gsd_y = (dlat * m_per_deg_lat) / bounds["height"]
    return gsd_x, gsd_y


# ---------------------------------------------------------------------------
# Mask rasterization (GeoJSON annotations → numpy binary mask)
# ---------------------------------------------------------------------------

def rasterize_geojson(
    geojson_path: str | Path,
    bounds: dict,
    dtype: np.dtype = np.uint8,
) -> np.ndarray:
    """
    Rasterize a GeoJSON FeatureCollection of Polygon features into a binary mask.

    Parameters
    ----------
    geojson_path : path to the GeoJSON annotation file
    bounds       : spatial bounds dict from parse_geotiff_bounds()
    dtype        : output dtype (default uint8, 0=background, 1=turf)

    Returns
    -------
    mask : np.ndarray of shape (H, W), values 0 or 1
    """
    from PIL import Image as PILImage
    from PIL import ImageDraw

    width, height = bounds["width"], bounds["height"]
    mask_img = PILImage.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)

    with open(geojson_path) as f:
        gj = json.load(f)

    features = gj.get("features", [])
    for feat in features:
        geom = feat.get("geometry", {})
        geom_type = geom.get("type", "")

        if geom_type == "Polygon":
            rings = geom["coordinates"]
            _draw_polygon(draw, rings, bounds)
        elif geom_type == "MultiPolygon":
            for polygon_coords in geom["coordinates"]:
                _draw_polygon(draw, polygon_coords, bounds)

    mask = np.array(mask_img, dtype=dtype)
    return mask


def _draw_polygon(draw, rings: list, bounds: dict) -> None:
    """Draw a polygon (exterior + holes) onto a PIL ImageDraw canvas."""
    from PIL import ImageDraw  # noqa: F401 (already imported above but keep local)

    # Exterior ring → fill white
    exterior = rings[0]
    pixels = [geo_to_pixel(lon, lat, bounds) for lon, lat in exterior]
    if len(pixels) >= 3:
        draw.polygon(pixels, fill=1)

    # Interior rings (holes) → fill black
    for hole in rings[1:]:
        hole_pixels = [geo_to_pixel(lon, lat, bounds) for lon, lat in hole]
        if len(hole_pixels) >= 3:
            draw.polygon(hole_pixels, fill=0)


# ---------------------------------------------------------------------------
# Vectorization (predicted numpy mask → GeoJSON FeatureCollection)
# ---------------------------------------------------------------------------

def mask_to_geojson(
    mask: np.ndarray,
    bounds: dict,
    confidence_map: np.ndarray | None = None,
    min_area_px: int = 100,
    simplify_tolerance: float = 1.5,
    source_image: str = "",
) -> dict:
    """
    Convert a binary prediction mask to a georeferenced GeoJSON FeatureCollection.

    Parameters
    ----------
    mask               : np.ndarray (H, W), dtype uint8, values 0/1
    bounds             : spatial bounds dict from parse_geotiff_bounds()
    confidence_map     : optional (H, W) float32 confidence scores per pixel
    min_area_px        : discard polygons smaller than this (noise filter)
    simplify_tolerance : Douglas-Peucker tolerance in *pixel* units
    source_image       : optional filename string for GeoJSON metadata

    Returns
    -------
    GeoJSON FeatureCollection dict
    """
    try:
        from shapely.geometry import shape, mapping
        from shapely.ops import unary_union
        import shapely.affinity
        _has_shapely = True
    except ImportError:
        _has_shapely = False
        warnings.warn("shapely not installed; falling back to simple contour vectorization.")

    try:
        import cv2
        _has_cv2 = True
    except ImportError:
        _has_cv2 = False

    features = []
    gsd_x, gsd_y = compute_gsd(bounds)
    m2_per_px = gsd_x * gsd_y

    if _has_cv2:
        # Use OpenCV findContours for fast, accurate contour extraction
        mask_u8 = (mask > 0).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(
            mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1
        )
        if contours is None or len(contours) == 0:
            return _empty_feature_collection(source_image)

        for idx, contour in enumerate(contours):
            if contour.shape[0] < 3:
                continue
            area_px = cv2.contourArea(contour)
            if area_px < min_area_px:
                continue

            # Simplify contour
            epsilon = simplify_tolerance
            approx = cv2.approxPolyDP(contour, epsilon, closed=True)
            if approx.shape[0] < 3:
                continue

            # Convert pixel coords to geo coords
            geo_ring = []
            for pt in approx.reshape(-1, 2):
                lon, lat = pixel_to_geo(float(pt[0]), float(pt[1]), bounds)
                geo_ring.append([lon, lat])
            # Close ring
            if geo_ring[0] != geo_ring[-1]:
                geo_ring.append(geo_ring[0])

            if len(geo_ring) < 4:
                continue

            # Compute mean confidence if available
            conf = None
            if confidence_map is not None:
                mask_roi = np.zeros_like(mask_u8)
                cv2.drawContours(mask_roi, [contour], -1, 255, -1)
                conf_vals = confidence_map[mask_roi > 0]
                conf = float(np.mean(conf_vals)) if len(conf_vals) > 0 else None

            feat = {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [geo_ring],
                },
                "properties": {
                    "class": "turf",
                    "area_px": float(area_px),
                    "area_m2": round(float(area_px) * m2_per_px, 2),
                },
            }
            if conf is not None:
                feat["properties"]["confidence"] = round(conf, 4)

            features.append(feat)

    else:
        # Fallback: simple row-scan connected components (no OpenCV)
        warnings.warn("OpenCV not available; using scipy label-based vectorization (slower).")
        features = _fallback_vectorize(mask, bounds, confidence_map, min_area_px, m2_per_px)

    return {
        "type": "FeatureCollection",
        "crs": {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
        },
        "metadata": {
            "source_image": source_image,
            "feature_count": len(features),
            "class": "turf",
        },
        "features": features,
    }


def _empty_feature_collection(source_image: str = "") -> dict:
    return {
        "type": "FeatureCollection",
        "features": [],
        "metadata": {"source_image": source_image, "feature_count": 0},
    }


def _fallback_vectorize(
    mask: np.ndarray,
    bounds: dict,
    confidence_map,
    min_area_px: int,
    m2_per_px: float,
) -> list:
    """Simple scipy-based connected component vectorizer (OpenCV fallback)."""
    try:
        from scipy import ndimage
    except ImportError:
        warnings.warn("scipy not available; cannot vectorize predictions without OpenCV or scipy.")
        return []

    labeled, n_labels = ndimage.label(mask > 0)
    features = []
    for label_id in range(1, n_labels + 1):
        component = (labeled == label_id)
        area_px = int(component.sum())
        if area_px < min_area_px:
            continue
        rows, cols = np.where(component)
        # Bounding box polygon (coarse — not a true outline)
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        # Convert corners
        tl = pixel_to_geo(c0, r0, bounds)
        tr = pixel_to_geo(c1, r0, bounds)
        br = pixel_to_geo(c1, r1, bounds)
        bl = pixel_to_geo(c0, r1, bounds)
        geo_ring = [list(tl), list(tr), list(br), list(bl), list(tl)]
        feat = {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [geo_ring]},
            "properties": {
                "class": "turf",
                "area_px": float(area_px),
                "area_m2": round(float(area_px) * m2_per_px, 2),
                "note": "bounding_box_approximation",
            },
        }
        features.append(feat)
    return features


def save_geojson(geojson_dict: dict, output_path: str | Path) -> None:
    """Write a GeoJSON dict to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(geojson_dict, f, indent=2)


def save_shapefile(geojson_dict: dict, output_path: str | Path) -> None:
    """
    Write a GeoJSON FeatureCollection as a Shapefile (requires fiona + geopandas).
    """
    try:
        import geopandas as gpd
        from shapely.geometry import shape
    except ImportError:
        raise ImportError("geopandas and shapely are required for Shapefile export. "
                          "Install with: pip install geopandas shapely")

    features = geojson_dict.get("features", [])
    if not features:
        warnings.warn("No features to save.")
        return

    records = []
    for feat in features:
        geom = shape(feat["geometry"])
        props = feat.get("properties", {})
        records.append({"geometry": geom, **props})

    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(str(output_path), driver="ESRI Shapefile")
