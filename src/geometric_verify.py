"""
Geometric Verification — RANSAC homography + inlier filtering.

Takes raw matches from the matcher and:
1. Estimates homography using RANSAC
2. Filters outlier matches
3. Checks match distribution uniformity
4. Returns verified inlier matches
"""

import cv2
import numpy as np
from src.config import RANSAC_THRESHOLD, RANSAC_CONFIDENCE, MIN_MATCHES

# Robust estimator. A/B on the synthetic demo pair (662 candidates, thr 3 px),
# measured against the *known* warp used to generate it:
#   cv2.RANSAC         GT-RMSE 0.208 px, max 0.769 px
#   cv2.USAC_MAGSAC    GT-RMSE 0.137 px, max 0.463 px
#   cv2.USAC_ACCURATE  GT-RMSE 0.095 px, max 0.283 px   (LO-RANSAC + SPRT, ~2 ms)
# USAC_ACCURATE is also threshold-insensitive, where plain RANSAC degrades at 1 px.
HOMOGRAPHY_METHOD = cv2.USAC_ACCURATE


def ransac_homography(src_pts: np.ndarray, ref_pts: np.ndarray,
                      threshold: float = None,
                      confidence: float = None) -> dict:
    """
    Estimate homography using RANSAC and filter outliers.
    
    Args:
        src_pts: (N, 2) source keypoints
        ref_pts: (N, 2) reference keypoints
        threshold: RANSAC reprojection threshold (pixels)
        confidence: RANSAC confidence level
    
    Returns:
        dict with:
            - 'homography': 3×3 homography matrix (or None if failed)
            - 'inlier_mask': boolean mask of inlier matches
            - 'inlier_src_pts': (M, 2) verified source keypoints
            - 'inlier_ref_pts': (M, 2) verified reference keypoints
            - 'num_inliers': int
            - 'num_total': int
            - 'inlier_ratio': float
    """
    if threshold is None:
        threshold = RANSAC_THRESHOLD
    if confidence is None:
        confidence = RANSAC_CONFIDENCE
    
    n_matches = len(src_pts)
    
    if n_matches < MIN_MATCHES:
        print(f"  ⚠ Only {n_matches} matches (min: {MIN_MATCHES}). Cannot estimate homography.")
        return {
            "homography": None,
            "inlier_mask": np.zeros(n_matches, dtype=bool),
            "inlier_src_pts": np.array([]),
            "inlier_ref_pts": np.array([]),
            "num_inliers": 0,
            "num_total": n_matches,
            "inlier_ratio": 0.0,
        }
    
    # Robust homography estimation (see HOMOGRAPHY_METHOD above)
    H, mask = cv2.findHomography(
        src_pts.reshape(-1, 1, 2),
        ref_pts.reshape(-1, 1, 2),
        HOMOGRAPHY_METHOD,
        ransacReprojThreshold=threshold,
        confidence=confidence,
        maxIters=5000,
    )
    
    if H is None or mask is None:
        print("  ⚠ RANSAC failed to find homography.")
        return {
            "homography": None,
            "inlier_mask": np.zeros(n_matches, dtype=bool),
            "inlier_src_pts": np.array([]),
            "inlier_ref_pts": np.array([]),
            "num_inliers": 0,
            "num_total": n_matches,
            "inlier_ratio": 0.0,
        }
    
    inlier_mask = mask.ravel().astype(bool)
    inlier_src = src_pts[inlier_mask]
    inlier_ref = ref_pts[inlier_mask]
    num_inliers = int(inlier_mask.sum())
    
    return {
        "homography": H,
        "inlier_mask": inlier_mask,
        "inlier_src_pts": inlier_src,
        "inlier_ref_pts": inlier_ref,
        "num_inliers": num_inliers,
        "num_total": n_matches,
        "inlier_ratio": num_inliers / n_matches if n_matches > 0 else 0.0,
    }


def compute_reprojection_errors(src_pts: np.ndarray, ref_pts: np.ndarray,
                                 H: np.ndarray) -> np.ndarray:
    """
    Compute per-point reprojection error.
    
    Transforms src_pts using H and measures distance to ref_pts.
    
    Returns:
        (N,) array of reprojection errors in pixels
    """
    if H is None or len(src_pts) == 0:
        return np.array([])
    
    # Transform source points using homography
    src_h = np.hstack([src_pts, np.ones((len(src_pts), 1))])  # (N, 3)
    projected = (H @ src_h.T).T  # (N, 3)
    projected = projected[:, :2] / projected[:, 2:3]  # Normalize
    
    # Euclidean distance to reference points
    errors = np.linalg.norm(projected - ref_pts, axis=1)
    return errors


def check_distribution_uniformity(keypoints: np.ndarray, 
                                   image_shape: tuple,
                                   grid_size: int = 4) -> dict:
    """
    Check if match points are uniformly distributed across the image.
    
    Divides image into grid_size × grid_size cells and counts points per cell.
    
    Args:
        keypoints: (N, 2) keypoint coordinates
        image_shape: (H, W) of the image
        grid_size: Number of grid divisions
    
    Returns:
        dict with distribution statistics
    """
    h, w = image_shape[:2]
    cell_h = h / grid_size
    cell_w = w / grid_size
    
    grid = np.zeros((grid_size, grid_size), dtype=int)
    
    for kp in keypoints:
        col = min(int(kp[0] / cell_w), grid_size - 1)
        row = min(int(kp[1] / cell_h), grid_size - 1)
        grid[row, col] += 1
    
    total = len(keypoints)
    expected_per_cell = total / (grid_size * grid_size)
    
    # Coefficient of variation (lower = more uniform)
    if grid.std() > 0:
        cv = grid.std() / grid.mean() if grid.mean() > 0 else float('inf')
    else:
        cv = 0.0
    
    # Coverage: fraction of cells with at least 1 match
    occupied = (grid > 0).sum()
    total_cells = grid_size * grid_size
    coverage = occupied / total_cells
    
    return {
        "grid": grid,
        "coverage": coverage,
        "coefficient_of_variation": cv,
        "occupied_cells": int(occupied),
        "total_cells": total_cells,
        "is_uniform": coverage >= 0.5 and cv < 1.5,
    }


def verify_matches(match_result: dict, image_shape: tuple,
                    ransac_threshold: float = None) -> dict:
    """
    Full geometric verification pipeline.
    
    1. RANSAC homography
    2. Reprojection error computation
    3. Distribution uniformity check
    
    Args:
        match_result: Output from matcher.match()
        image_shape: (H, W) of source image
        ransac_threshold: RANSAC reprojection threshold (pixels).
                          If None, uses global default from config.
    
    Returns:
        Combined verification results
    """
    src_pts = match_result["source_keypoints"]
    ref_pts = match_result["reference_keypoints"]
    
    # Step 1: RANSAC
    ransac_result = ransac_homography(src_pts, ref_pts,
                                      threshold=ransac_threshold)
    
    # Step 2: Reprojection errors on inliers
    errors = np.array([])
    if ransac_result["homography"] is not None and ransac_result["num_inliers"] > 0:
        errors = compute_reprojection_errors(
            ransac_result["inlier_src_pts"],
            ransac_result["inlier_ref_pts"],
            ransac_result["homography"]
        )
    
    # Step 3: Distribution check on inlier matches
    distribution = {"is_uniform": False, "coverage": 0.0}
    if ransac_result["num_inliers"] > 0:
        distribution = check_distribution_uniformity(
            ransac_result["inlier_src_pts"], image_shape
        )
    
    return {
        **ransac_result,
        "reprojection_errors": errors,
        "mean_reproj_error": float(errors.mean()) if len(errors) > 0 else float('inf'),
        "distribution": distribution,
    }
