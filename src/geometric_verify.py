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
from src.config import (RANSAC_THRESHOLD, RANSAC_CONFIDENCE, MIN_MATCHES,
                        MIN_INLIERS, MIN_INLIER_RATIO)

# Robust estimator. A/B on the synthetic demo pair (662 candidates, thr 3 px),
# measured against the *known* warp used to generate it:
#   cv2.RANSAC         GT-RMSE 0.208 px, max 0.769 px
#   cv2.USAC_MAGSAC    GT-RMSE 0.137 px, max 0.463 px
#   cv2.USAC_ACCURATE  GT-RMSE 0.095 px, max 0.283 px   (LO-RANSAC + SPRT, ~2 ms)
# USAC_ACCURATE is also threshold-insensitive, where plain RANSAC degrades at 1 px.
HOMOGRAPHY_METHOD = cv2.USAC_ACCURATE


def validate_homography(H: np.ndarray, src_shape: tuple,
                        ref_shape: tuple = None) -> tuple[bool, str]:
    """
    Reject geometrically degenerate homographies.

    RANSAC will happily return a matrix that fits a handful of collinear or
    clustered points but folds, mirrors or explodes the image. Such a matrix
    scores a *low* reprojection error on its own inliers — the metric cannot
    catch it — so it is checked here against the geometry it implies for the
    image as a whole. Without this, a 4-inlier fit is reported as a successful
    registration and renders as a garbage overlay.

    Returns (is_valid, reason).
    """
    if H is None or not np.all(np.isfinite(H)):
        return False, "matrix is missing or contains non-finite values"

    if abs(H[2, 2]) < 1e-12:
        return False, "homography is not normalisable (h33 ~ 0)"
    H = H / H[2, 2]

    # 1. The linear part must preserve orientation and stay within sane scaling.
    det = float(np.linalg.det(H[:2, :2]))
    if det <= 0:
        return False, f"transform mirrors the image (det={det:.3g})"
    if not (1e-4 < det < 1e4):
        return False, f"implausible scale change (det={det:.3g})"

    # 2. Conditioning — a near-singular matrix collapses the image to a line.
    try:
        cond = float(np.linalg.cond(H[:2, :2]))
    except np.linalg.LinAlgError:
        return False, "linear part is singular"
    if cond > 1e4:
        return False, f"near-degenerate transform (condition number {cond:.3g})"

    # 3. Project the source corners and check the resulting quadrilateral.
    h, w = src_shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    hom = np.hstack([corners, np.ones((4, 1))])
    proj = (H @ hom.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-9):
        return False, "corners project to infinity"
    quad = proj[:, :2] / proj[:, 2:3]
    if not np.all(np.isfinite(quad)):
        return False, "projected corners are not finite"

    # Shoelace area, and convexity via consistent cross-product signs.
    x, y = quad[:, 0], quad[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    src_area = float(w * h)
    if area < src_area * 1e-4:
        return False, "transform collapses the image to near-zero area"

    edges = np.roll(quad, -1, axis=0) - quad
    nxt = np.roll(edges, -1, axis=0)
    # 2-D cross product z-component (np.cross dropped 2-D support in NumPy 2).
    crosses = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    if not (np.all(crosses > 0) or np.all(crosses < 0)):
        return False, "projected image is self-intersecting (bow-tie)"

    # 4. The result must land somewhere near the reference, not 10^5 px away.
    if ref_shape is not None:
        rh, rw = ref_shape[:2]
        limit = 20.0 * max(rw, rh)
        if np.any(np.abs(quad) > limit):
            return False, "projected image lands far outside the reference frame"
        ratio = area / float(rw * rh)
        if not (1e-4 < ratio < 1e3):
            return False, f"projected area is implausible ({ratio:.3g}x the reference)"

    return True, "ok"


def _failed(n_matches: int, reason: str) -> dict:
    return {
        "homography": None,
        "inlier_mask": np.zeros(n_matches, dtype=bool),
        "inlier_src_pts": np.array([]),
        "inlier_ref_pts": np.array([]),
        "num_inliers": 0,
        "num_total": n_matches,
        "inlier_ratio": 0.0,
        "rejection_reason": reason,
    }


def ransac_homography(src_pts: np.ndarray, ref_pts: np.ndarray,
                      threshold: float = None,
                      confidence: float = None,
                      src_shape: tuple = None,
                      ref_shape: tuple = None) -> dict:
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
        return _failed(n_matches, f"only {n_matches} candidate matches (minimum {MIN_MATCHES})")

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
        return _failed(n_matches, "RANSAC could not fit a homography to these matches")

    inlier_mask = mask.ravel().astype(bool)
    inlier_src = src_pts[inlier_mask]
    inlier_ref = ref_pts[inlier_mask]
    num_inliers = int(inlier_mask.sum())
    ratio = num_inliers / n_matches if n_matches > 0 else 0.0

    # A handful of clustered or collinear inliers can fit a matrix that scores a
    # low reprojection error while being geometric nonsense. Reject those here
    # rather than reporting them as a successful registration.
    if num_inliers < MIN_INLIERS:
        print(f"  ⚠ Only {num_inliers} inliers (min: {MIN_INLIERS}) — rejecting as unreliable.")
        return _failed(n_matches, f"only {num_inliers} geometrically consistent matches "
                                  f"(minimum {MIN_INLIERS}) — too few to trust")

    if ratio < MIN_INLIER_RATIO:
        print(f"  ⚠ Inlier ratio {ratio:.2f} below {MIN_INLIER_RATIO} — rejecting as unreliable.")
        return _failed(n_matches, f"only {ratio*100:.0f}% of matches agreed on a single "
                                  f"transform (minimum {MIN_INLIER_RATIO*100:.0f}%)")

    if src_shape is not None:
        ok, reason = validate_homography(H, src_shape, ref_shape)
        if not ok:
            print(f"  ⚠ Rejected degenerate homography: {reason}")
            return _failed(n_matches, f"estimated transform was degenerate — {reason}")

    return {
        "homography": H,
        "inlier_mask": inlier_mask,
        "inlier_src_pts": inlier_src,
        "inlier_ref_pts": inlier_ref,
        "num_inliers": num_inliers,
        "num_total": n_matches,
        "inlier_ratio": ratio,
        "rejection_reason": None,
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
                    ransac_threshold: float = None,
                    reference_shape: tuple = None) -> dict:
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
    
    # Step 1: RANSAC, with degeneracy rejection
    ransac_result = ransac_homography(src_pts, ref_pts,
                                      threshold=ransac_threshold,
                                      src_shape=image_shape,
                                      ref_shape=reference_shape)
    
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
