"""
augmentations.py
----------------
Albumentations augmentation pipelines for aerial imagery segmentation.

ImageNet mean/std are used for normalization (SegFormer was pre-trained on ImageNet).
Augmentations are tuned for high-resolution (10cm GSD) aerial imagery:
  - Geometric: flips, 90° rotations, mild elastic transforms
  - Colour: brightness/contrast, HSV jitter, simulated haze (blur)
  - Structural: coarse dropout (simulates shadows / occlusions)
"""

from __future__ import annotations

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    _ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    _ALBUMENTATIONS_AVAILABLE = False


# ImageNet statistics (used by SegFormer / most HuggingFace vision models)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(tile_size: int = 512) -> "A.Compose":
    """
    Full augmentation pipeline for training.

    Applied after tiling — input is a (tile_size, tile_size, 3) uint8 numpy array.
    Output is still a numpy array (ToTensorV2 is intentionally omitted here
    because HuggingFace SegformerImageProcessor handles the final conversion).
    """
    if not _ALBUMENTATIONS_AVAILABLE:
        raise ImportError(
            "albumentations is required for augmentation. "
            "Install with: pip install albumentations"
        )

    return A.Compose([
        # ---- Geometric -------------------------------------------------------
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),

        # Mild perspective warp to simulate different drone tilt angles
        A.Perspective(scale=(0.02, 0.05), p=0.2),

        # Elastic is light — turf patches have smooth boundaries
        A.ElasticTransform(
            alpha=30,
            sigma=5,
            alpha_affine=5,
            p=0.1,
        ),

        # ---- Colour ----------------------------------------------------------
        # Simulates different lighting conditions across geographic locations
        A.RandomBrightnessContrast(
            brightness_limit=(-0.2, 0.2),
            contrast_limit=(-0.2, 0.2),
            p=0.4,
        ),

        # Seasonal/sensor variation in green channel
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=15,
            p=0.3,
        ),

        # Simulate atmospheric haze / slight blur from altitude variation
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.2),

        # Simulate slight sensor noise
        A.GaussNoise(var_limit=(5.0, 20.0), p=0.15),

        # ---- Structural ------------------------------------------------------
        # Simulates shadows from trees / buildings at patch boundaries
        A.CoarseDropout(
            max_holes=4,
            max_height=tile_size // 8,
            max_width=tile_size // 8,
            min_holes=1,
            fill_value=0,
            mask_fill_value=0,  # treat dropped regions as background
            p=0.15,
        ),

        # ---- Normalization ---------------------------------------------------
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transform() -> "A.Compose":
    """
    Validation transform — normalization only, no geometric/colour augmentation.
    """
    if not _ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations is required.")

    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_tta_transforms() -> list["A.Compose"]:
    """
    Returns a list of test-time augmentation transforms.
    Used in TurfSegFormer.predict_with_tta() — each transform is applied
    independently and predictions are averaged.
    """
    if not _ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations is required.")

    base = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]

    return [
        # Original
        A.Compose(base),
        # Horizontal flip
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        # Vertical flip
        A.Compose([A.VerticalFlip(p=1.0)] + base),
        # Both flips
        A.Compose([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)] + base),
    ]


def denormalize(image: "np.ndarray") -> "np.ndarray":
    """
    Reverse ImageNet normalization for visualization.
    Input: (H, W, C) float32 normalized. Output: (H, W, C) uint8.
    """
    import numpy as np
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    img = image * std + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return img
