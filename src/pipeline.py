"""
Registration Pipeline — End-to-end execution of the lunar image registration workflow.

Data Loading -> Preprocessing (Illumination) -> Feature Matching (LightGlue) ->
Geometric Verification (RANSAC) -> Registration (Warping) -> Evaluation Report
"""

import time
import os
import numpy as np

from src.config import OUTPUT_DIR, print_config
from src.data_loader import load_image_pair, load_image, resize_to_max, normalize_to_float
from src.preprocessing import preprocess_pair
from src.matcher import LunarMatcher
from src.geometric_verify import verify_matches
from src.registration import register_images
from src.evaluation import generate_evaluation_report, print_report
from src.visualize import draw_matches_side_by_side, plot_registration_dashboard


class LunarRegistrationPipeline:
    """
    Complete end-to-end multi-modal lunar image registration pipeline.
    """

    def __init__(self, device=None):
        print("\n🚀 Initializing Chandrayaan-2 Registration Engine...")
        self.matcher = LunarMatcher(device=device)
        print("✅ Pipeline ready.\n")

    def run(
        self,
        source_input: str | np.ndarray,
        reference_input: str | np.ndarray,
        save_visuals: bool = True,
        output_prefix: str = "lunar_registration"
    ) -> dict:
        """
        Execute full registration on source & reference pair.

        Args:
            source_input: Filepath or numpy array of moving image
            reference_input: Filepath or numpy array of fixed basemap
            save_visuals: Whether to save comparison charts to disk
            output_prefix: Filename prefix for outputs

        Returns:
            dict containing report, homography, warped_source, blend_overlay, match_info
        """
        start_time = time.time()
        print("=" * 60)
        print("  🛰️ EXECUTING CHANDRAYAAN-2 REGISTRATION PIPELINE")
        print("=" * 60)

        # ── 1. Data Ingestion ──────────────────────────────────────────
        print("[1/5] Ingesting source & reference images...")
        if isinstance(source_input, str) and isinstance(reference_input, str):
            data = load_image_pair(source_input, reference_input, grayscale=True)
            source_raw = data["source"]
            reference_raw = data["reference"]
            source_orig = data["source_original"]
            reference_orig = data["reference_original"]
        else:
            def prep(img):
                if isinstance(img, str):
                    img = load_image(img)
                orig = img.copy()
                img, _ = resize_to_max(img)
                if len(img.shape) == 3:
                    import cv2
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                return normalize_to_float(img), orig

            source_raw, source_orig = prep(source_input)
            reference_raw, reference_orig = prep(reference_input)

        # ── 2. Illumination & Radiometric Preprocessing ────────────────
        print("[2/5] Applying illumination normalization (CLAHE / SPICE simulation)...")
        source_prep, reference_prep = preprocess_pair(source_raw, reference_raw)

        # ── 3. Feature Matching (SuperPoint + LightGlue) ───────────────
        print("[3/5] Extracting features and matching correspondences...")
        match_result = self.matcher.match(source_prep, reference_prep)
        print(f"      Found {match_result['num_matches']} raw candidate matches.")

        # ── 4. Geometric Verification & Inlier Filtering (RANSAC) ──────
        print("[4/5] RANSAC homography estimation & spatial distribution check...")
        verify_result = verify_matches(match_result, source_prep.shape)
        H = verify_result["homography"]
        print(f"      Verified {verify_result['num_inliers']} inliers ({verify_result['inlier_ratio']*100:.1f}%).")

        # ── 5. Image Registration & Evaluation ─────────────────────────
        print("[5/5] Warping source coordinate space and compiling report...")
        if H is not None:
            reg_result = register_images(source_raw, reference_raw, H)
            warped = reg_result["warped_source"]
            blend = reg_result["blend_overlay"]
            false_color = reg_result["false_color_overlay"]
        else:
            print("  ⚠️ Warning: No valid homography found; registration failed.")
            warped = np.zeros_like(reference_raw)
            blend = np.zeros((*reference_raw.shape, 3), dtype=np.float32)
            false_color = np.zeros((*reference_raw.shape, 3), dtype=np.float32)

        # Generate metrics
        report = generate_evaluation_report(verify_result, match_result)
        report["elapsed_time_sec"] = time.time() - start_time
        print_report(report)

        # ── Visualizations ─────────────────────────────────────────────
        matches_vis = None
        if save_visuals:
            print("🎨 Generating visual artifacts...")
            matches_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_matches.png")
            dash_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_dashboard.png")

            matches_vis = draw_matches_side_by_side(
                source_prep,
                reference_prep,
                match_result["source_keypoints"],
                match_result["reference_keypoints"],
                inlier_mask=verify_result["inlier_mask"],
                save_path=matches_path
            )

            plot_registration_dashboard(
                source=source_raw,
                reference=reference_raw,
                warped_source=warped,
                blend=blend,
                matches_img=matches_vis,
                report=report,
                save_path=dash_path
            )

        print(f"✨ Pipeline completed in {report['elapsed_time_sec']:.2f} seconds.")
        print("=" * 60)

        return {
            "report": report,
            "homography": H,
            "source_raw": source_raw,
            "reference_raw": reference_raw,
            "warped_source": warped,
            "blend_overlay": blend,
            "false_color_overlay": false_color,
            "match_result": match_result,
            "verify_result": verify_result,
            "matches_vis": matches_vis
        }
