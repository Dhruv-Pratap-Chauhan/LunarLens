"""
Data Loader — Load and preprocess lunar images.

Handles:
- Standard image formats (PNG, JPG, TIFF)
- GeoTIFF via rasterio (when available)
- Automatic resizing to max_image_size
- Grayscale conversion for matching
"""

import cv2
import numpy as np
from pathlib import Path
from src.config import get_model_config


def load_image(path: str, grayscale: bool = False) -> np.ndarray:
    """
    Load an image from disk.
    
    Args:
        path: Path to the image file
        grayscale: If True, convert to grayscale
    
    Returns:
        Image as numpy array (H, W, C) or (H, W) if grayscale
    """
    path = str(path)
    
    if not Path(path).exists():
        raise FileNotFoundError(f"Image not found: {path}")
    
    if grayscale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        # Convert BGR to RGB if color
        if img is not None and len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    
    return img


def resize_to_max(img: np.ndarray, max_size: int = None) -> tuple[np.ndarray, float]:
    """
    Resize image so its largest dimension is max_size.
    
    Args:
        img: Input image
        max_size: Maximum dimension (from config if None)
    
    Returns:
        (resized_image, scale_factor)
    """
    if max_size is None:
        max_size = get_model_config()["max_image_size"]
    
    h, w = img.shape[:2]
    max_dim = max(h, w)
    
    if max_dim <= max_size:
        return img, 1.0
    
    scale = max_size / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert image to grayscale if it's color."""
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def normalize_to_float(img: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 1] float32."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return img.astype(np.float32)


def load_and_prepare(path: str, grayscale: bool = True) -> tuple[np.ndarray, float]:
    """
    Full loading pipeline: load → resize → normalize.
    
    Args:
        path: Image file path
        grayscale: Convert to grayscale
    
    Returns:
        (prepared_image as float32 [0,1], scale_factor)
    """
    img = load_image(path, grayscale=grayscale)
    img, scale = resize_to_max(img)
    img = normalize_to_float(img)
    return img, scale


def load_image_pair(source_path: str, reference_path: str, grayscale: bool = True):
    """
    Load a source-reference image pair.
    
    Returns:
        dict with 'source', 'reference', 'source_scale', 'reference_scale',
        'source_original', 'reference_original'
    """
    # Load originals for display
    src_orig = load_image(source_path)
    ref_orig = load_image(reference_path)
    
    # Load and prepare for matching
    src, src_scale = load_and_prepare(source_path, grayscale)
    ref, ref_scale = load_and_prepare(reference_path, grayscale)
    
    return {
        "source": src,
        "reference": ref,
        "source_scale": src_scale,
        "reference_scale": ref_scale,
        "source_original": src_orig,
        "reference_original": ref_orig,
        "source_path": source_path,
        "reference_path": reference_path,
    }
