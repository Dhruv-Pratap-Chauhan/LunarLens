"""
Preprocessing — Illumination normalization and radiometric correction.

For prototype: Uses CLAHE (Contrast Limited Adaptive Histogram Equalization)
               as a stand-in for NASA SPICE-based sun-angle correction.
               
For final:     Will use SpiceyPy to compute exact per-pixel solar incidence
               angle and apply physics-based radiometric normalization.
"""

import cv2
import numpy as np


def apply_clahe(img: np.ndarray, clip_limit: float = 3.0, 
                grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE for local contrast enhancement.
    This normalizes illumination variation — our prototype stand-in
    for SPICE-based sun-angle correction.
    
    Args:
        img: Grayscale image (float32 [0,1] or uint8)
        clip_limit: CLAHE contrast limit
        grid_size: CLAHE tile grid size
    
    Returns:
        CLAHE-enhanced image (same dtype as input)
    """
    was_float = img.dtype == np.float32
    
    if was_float:
        img_u8 = (img * 255).clip(0, 255).astype(np.uint8)
    else:
        img_u8 = img
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced = clahe.apply(img_u8)
    
    if was_float:
        return enhanced.astype(np.float32) / 255.0
    return enhanced


def histogram_equalize(img: np.ndarray) -> np.ndarray:
    """
    Global histogram equalization.
    Useful as a baseline illumination normalization.
    """
    was_float = img.dtype == np.float32
    
    if was_float:
        img_u8 = (img * 255).clip(0, 255).astype(np.uint8)
    else:
        img_u8 = img
    
    equalized = cv2.equalizeHist(img_u8)
    
    if was_float:
        return equalized.astype(np.float32) / 255.0
    return equalized


def gaussian_blur(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply Gaussian blur to reduce noise."""
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def unsharp_mask(img: np.ndarray, sigma: float = 1.0, 
                 strength: float = 1.5) -> np.ndarray:
    """
    Sharpen image via unsharp masking.
    Enhances crater rims and surface features.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, strength, blurred, -(strength - 1), 0)
    return np.clip(sharpened, 0, 1 if img.dtype == np.float32 else 255)


def normalize_intensity(img: np.ndarray) -> np.ndarray:
    """
    Normalize pixel intensities to use full [0, 1] range.
    Handles images where actual content uses only part of dynamic range.
    """
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    
    min_val = img.min()
    max_val = img.max()
    
    if max_val - min_val < 1e-6:
        return img
    
    return (img - min_val) / (max_val - min_val)


def preprocess_for_matching(img: np.ndarray, clip_limit: float = 3.0) -> np.ndarray:
    """
    Full preprocessing pipeline for a lunar image before matching.
    
    Pipeline:
    1. Normalize intensity range
    2. CLAHE for local contrast (illumination normalization)
    3. Light Gaussian blur for noise reduction
    
    Args:
        img: Grayscale image (float32 [0,1])
        clip_limit: CLAHE contrast clip limit (configurable via sidebar)
    
    Returns:
        Preprocessed image ready for feature matching
    """
    # Step 1: Normalize to full range
    img = normalize_intensity(img)
    
    # Step 2: CLAHE — local contrast enhancement
    # This is our prototype illumination normalizer
    # Simulates what SPICE sun-angle correction would do:
    # making features visible regardless of lighting conditions
    img = apply_clahe(img, clip_limit=clip_limit, grid_size=(8, 8))
    
    # Step 3: Light blur to reduce sensor noise
    img = gaussian_blur(img, kernel_size=3)
    
    return img


def preprocess_pair(source: np.ndarray, reference: np.ndarray,
                    clip_limit: float = 3.0) -> tuple:
    """
    Preprocess both source and reference images.
    
    Args:
        source: Source grayscale image
        reference: Reference grayscale image
        clip_limit: CLAHE contrast clip limit (configurable via sidebar)
    
    Returns:
        (preprocessed_source, preprocessed_reference)
    """
    src_processed = preprocess_for_matching(source, clip_limit=clip_limit)
    ref_processed = preprocess_for_matching(reference, clip_limit=clip_limit)
    return src_processed, ref_processed
