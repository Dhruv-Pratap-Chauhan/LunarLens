"""
Hierarchical Coarse-to-Fine Matching — 3-stage progressive zoom pipeline.

Bridges the 400× resolution gap between IIRS (80m) and OHRC (0.25m) by
progressively narrowing the search window:
  Stage 1 (Coarse 256px)  → approximate region (~50m accuracy)
  Stage 2 (Medium 512px)  → refined location (~2m accuracy)
  Stage 3 (Fine 1024px)   → sub-pixel lock (<0.5px accuracy)
"""

import cv2
import numpy as np
from src.config import DEVICE, get_model_config
from src.geometric_verify import ransac_homography, compute_reprojection_errors, check_distribution_uniformity


class HierarchicalMatcher:
    """
    3-stage hierarchical coarse-to-fine matching pipeline.
    Uses progressive resolution scaling and pre-warping to bridge
    large scale and viewpoint differences between sensor images.
    """

    def __init__(self, matcher):
        """
        Args:
            matcher: Initialized LunarMatcher instance.
        """
        self.matcher = matcher

    def _resize_image(self, img: np.ndarray, max_dim: int):
        """Resize image so largest dimension = max_dim. Returns (resized, scale)."""
        h, w = img.shape[:2]
        scale = max_dim / max(h, w)
        if scale >= 1.0:
            return img.copy(), 1.0
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

    def _get_scale_matrix(self, scale: float) -> np.ndarray:
        """Create a 3x3 scaling matrix."""
        return np.array([
            [scale, 0, 0],
            [0, scale, 0],
            [0, 0, 1]
        ], dtype=np.float64)

    def _run_stage(self, source, reference, stage_name, resolution_label, ransac_threshold=None):
        """Run a single matching + RANSAC stage. Returns (match_result, ransac_result, rmse, errors)."""
        match_result = self.matcher.match(source, reference)
        n = match_result["num_matches"]

        if n < 10:
            return match_result, None, float('inf'), np.array([])

        ransac_result = ransac_homography(
            match_result["source_keypoints"],
            match_result["reference_keypoints"],
            threshold=ransac_threshold
        )
        H = ransac_result["homography"]
        if H is None:
            return match_result, ransac_result, float('inf'), np.array([])

        errors = compute_reprojection_errors(
            ransac_result["inlier_src_pts"],
            ransac_result["inlier_ref_pts"],
            H
        )
        rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) > 0 else float('inf')

        return match_result, ransac_result, rmse, errors

    def match_hierarchical(self, source: np.ndarray,
                            reference: np.ndarray,
                            ransac_threshold: float = None) -> dict:
        """
        Run 3-stage hierarchical coarse-to-fine matching.

        Args:
            source: Source image (grayscale float32 [0,1])
            reference: Reference image (grayscale float32 [0,1])

        Returns:
            dict with:
                - 'final_homography': np.ndarray (3x3)
                - 'stages': list of stage info dicts
                - 'match_result': final stage match result
                - 'verify_result': final stage verification result
        """
        stages = []
        final_H_orig = np.eye(3, dtype=np.float64)
        final_match = None
        final_verify = None

        # ── Stage 1: Coarse (256px) ───────────────────────────────────
        print("  [Hierarchical] Stage 1: Coarse (256px)...")
        src_c, s_src_c = self._resize_image(source, 256)
        ref_c, s_ref_c = self._resize_image(reference, 256)

        match_c, ransac_c, rmse_c, _ = self._run_stage(src_c, ref_c, "Coarse", "256px", ransac_threshold)

        if ransac_c is not None and ransac_c["homography"] is not None:
            H1 = ransac_c["homography"]
            # Scale H1 to original resolution
            S_src = self._get_scale_matrix(s_src_c)
            S_ref = self._get_scale_matrix(s_ref_c)
            H1_orig = np.linalg.inv(S_ref) @ H1 @ S_src
            final_H_orig = H1_orig
            final_match = match_c
            final_verify = ransac_c

            stages.append({
                "name": "Coarse", "resolution": "256px",
                "num_matches": match_c["num_matches"],
                "num_inliers": ransac_c["num_inliers"],
                "rmse": rmse_c,
                "homography": H1.copy()
            })
            print(f"    ✓ {ransac_c['num_inliers']} inliers, RMSE={rmse_c:.3f}px")
        else:
            print("    ⚠ Coarse stage failed, returning identity.")
            return {
                "final_homography": np.eye(3),
                "stages": stages,
                "match_result": match_c,
                "verify_result": {"homography": None, "num_inliers": 0,
                                   "inlier_ratio": 0.0, "inlier_mask": np.array([])}
            }

        # ── Stage 2: Medium (512px) ───────────────────────────────────
        print("  [Hierarchical] Stage 2: Medium (512px)...")
        src_m, s_src_m = self._resize_image(source, 512)
        ref_m, s_ref_m = self._resize_image(reference, 512)

        # Pre-warp source using H from Stage 1
        S_src_m = self._get_scale_matrix(s_src_m)
        S_ref_m = self._get_scale_matrix(s_ref_m)
        H1_m = S_ref_m @ final_H_orig @ np.linalg.inv(S_src_m)

        h_m, w_m = ref_m.shape[:2]
        warped_m = cv2.warpPerspective(src_m, H1_m, (w_m, h_m))

        match_m, ransac_m, rmse_m, _ = self._run_stage(warped_m, ref_m, "Medium", "512px", ransac_threshold)

        if ransac_m is not None and ransac_m["homography"] is not None:
            H2 = ransac_m["homography"]
            H_combined_m = H2 @ H1_m
            H_medium_orig = np.linalg.inv(S_ref_m) @ H_combined_m @ S_src_m
            final_H_orig = H_medium_orig
            final_match = match_m
            final_verify = ransac_m

            stages.append({
                "name": "Medium", "resolution": "512px",
                "num_matches": match_m["num_matches"],
                "num_inliers": ransac_m["num_inliers"],
                "rmse": rmse_m,
                "homography": H_combined_m.copy()
            })
            print(f"    ✓ {ransac_m['num_inliers']} inliers, RMSE={rmse_m:.3f}px")
        else:
            print("    ⚠ Medium stage failed, using Coarse result.")

        # ── Stage 3: Fine (1024px) ────────────────────────────────────
        print("  [Hierarchical] Stage 3: Fine (1024px)...")
        src_f, s_src_f = self._resize_image(source, 1024)
        ref_f, s_ref_f = self._resize_image(reference, 1024)

        S_src_f = self._get_scale_matrix(s_src_f)
        S_ref_f = self._get_scale_matrix(s_ref_f)
        H_prev_f = S_ref_f @ final_H_orig @ np.linalg.inv(S_src_f)

        h_f, w_f = ref_f.shape[:2]
        warped_f = cv2.warpPerspective(src_f, H_prev_f, (w_f, h_f))

        match_f, ransac_f, rmse_f, errors_f = self._run_stage(warped_f, ref_f, "Fine", "1024px", ransac_threshold)

        if ransac_f is not None and ransac_f["homography"] is not None:
            H3 = ransac_f["homography"]
            H_combined_f = H3 @ H_prev_f
            H_fine_orig = np.linalg.inv(S_ref_f) @ H_combined_f @ S_src_f
            final_H_orig = H_fine_orig
            final_match = match_f
            
            # Enrich ransac_f with full metrics before returning it
            final_verify = dict(ransac_f)
            final_verify["homography"] = H_fine_orig
            final_verify["mean_reproj_error"] = float(errors_f.mean())
            final_verify["reprojection_errors"] = errors_f
            final_verify["distribution"] = check_distribution_uniformity(
                ransac_f["inlier_src_pts"], warped_f.shape
            )
            
            stages.append({
                "name": "Fine", "resolution": "1024px",
                "num_matches": match_f["num_matches"],
                "num_inliers": ransac_f["num_inliers"],
                "rmse": rmse_f,
                "homography": H_combined_f.copy()
            })
            print(f"    ✓ {ransac_f['num_inliers']} inliers, RMSE={rmse_f:.3f}px")
        else:
            print("    ⚠ Fine stage failed, using previous result.")

        return {
            "final_homography": final_H_orig,
            "stages": stages,
            "match_result": final_match,
            "verify_result": final_verify,
        }
