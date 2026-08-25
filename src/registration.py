"""
Registration — Apply geometric transformation to align source to reference image.

Applies homography warping and generates registered output products.
"""

import cv2
import numpy as np


def warp_image(image: np.ndarray, H: np.ndarray, target_shape: tuple) -> np.ndarray:
    """
    Warp source image onto reference coordinate system using Homography H.

    Args:
        image: Source image (H, W) or (H, W, C)
        H: 3x3 Homography matrix
        target_shape: (H, W) of the target/reference image

    Returns:
        Warped image aligned with reference coordinates
    """
    if H is None:
        raise ValueError("Cannot warp image: Homography matrix is None")

    h, w = target_shape[:2]
    warped = cv2.warpPerspective(
        image,
        H,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return warped


def create_blended_overlay(warped_source: np.ndarray, reference: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Create a composite overlay of aligned source and reference images.
    
    Args:
        warped_source: Aligned source image
        reference: Reference image
        alpha: Blending weight (0.0 to 1.0)
    
    Returns:
        RGB composite image highlighting alignment
    """
    # Convert both to float RGB [0, 1]
    def to_rgb_float(img):
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        elif img.dtype != np.float32:
            img = img.astype(np.float32)
            if img.max() > 1.0:
                img = img / img.max()
        
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return img

    src_rgb = to_rgb_float(warped_source)
    ref_rgb = to_rgb_float(reference)

    # False-color overlay: Source in Cyan/Green, Reference in Red/Orange to visually check alignment
    # Overlapping aligned regions appear neutral/yellow/white
    checker = np.zeros_like(src_rgb)
    checker[:, :, 0] = ref_rgb[:, :, 0]                     # Red = Reference
    checker[:, :, 1] = src_rgb[:, :, 1] * 0.7 + ref_rgb[:, :, 1] * 0.3 # Green = Mix
    checker[:, :, 2] = src_rgb[:, :, 2]                     # Blue = Source

    blend = (1 - alpha) * ref_rgb + alpha * src_rgb
    
    return np.clip(blend, 0, 1), np.clip(checker, 0, 1)


def register_images(source: np.ndarray, reference: np.ndarray, H: np.ndarray) -> dict:
    """
    Perform full image registration using computed Homography.

    Args:
        source: Source image (original or preprocessed)
        reference: Reference image
        H: 3x3 Homography matrix

    Returns:
        dict containing warped_source, blend_overlay, false_color_overlay
    """
    warped = warp_image(source, H, reference.shape)
    blend, false_color = create_blended_overlay(warped, reference)

    return {
        "warped_source": warped,
        "blend_overlay": blend,
        "false_color_overlay": false_color,
    }
