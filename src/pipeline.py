"""
Registration Pipeline — End-to-end execution of the lunar image registration workflow.

Full pipeline:
  Data Loading → Preprocessing (CLAHE) → DINOv2 Cross-Modal Embedding →
  Feature Matching (SuperPoint + LightGlue) → Geometric Verification (RANSAC) →
  Monte Carlo Dropout Uncertainty → Registration (Warping) → Evaluation Report

Prototype: DINOv2 ViT-S/14, LightGlue, 10 MC passes
Final:     DINOv2 ViT-B/14, LoFTR, 50 MC passes, SAM segmentation
"""

import time
import os
import numpy as np

from src.config import OUTPUT_DIR, get_model_config, print_config
from src.data_loader import load_image_pair, load_image, resize_to_max, normalize_to_float
from src.preprocessing import preprocess_pair
from src.matcher import LunarMatcher
from src.geometric_verify import verify_matches
from src.registration import register_images
from src.evaluation import generate_evaluation_report, print_report
from src.visualize import draw_matches_side_by_side, plot_registration_dashboard
from src.uncertainty import estimate_uncertainty
from src.hierarchical import HierarchicalMatcher
from src.scale_pyramid import ScalePyramidMatcher
from src.dense_align import DenseAreaMatcher


class LunarRegistrationPipeline:
    """
    Complete end-to-end multi-modal lunar image registration pipeline.
    Integrates DINOv2 cross-modal embeddings, SuperPoint+LightGlue matching,
    RANSAC geometric verification, Monte Carlo Dropout uncertainty estimation,
    and optional hierarchical coarse-to-fine matching.
    """

    def __init__(self, device=None):
        print("\n🚀 Initializing Chandrayaan-2 Registration Engine...")
        self.matcher = LunarMatcher(device=device)
        self.hierarchical = HierarchicalMatcher(self.matcher)
        self.scale_pyramid = ScalePyramidMatcher(self.matcher)
        self.dense = DenseAreaMatcher()
        self.cfg = get_model_config()
        print("✅ Pipeline ready.\n")

    def run(
        self,
        source_input: str | np.ndarray,
        reference_input: str | np.ndarray,
        save_visuals: bool = True,
        output_prefix: str = "lunar_registration",
        clahe_clip: float = 3.0,
        ransac_thresh: float = None,
        enable_mc_dropout: bool = True,
        enable_hierarchical: bool = False,
        enable_dense_fallback: bool = True,
        force_dense: bool = False,
        scale_ratio: float | None = None,
        source_gsd: float | None = None,
        reference_gsd: float | None = None,
        progress_callback=None,
    ) -> dict:
        """
        Execute full registration on source & reference pair.

        Args:
            source_input: Filepath or numpy array of moving image
            reference_input: Filepath or numpy array of fixed basemap
            save_visuals: Whether to save comparison charts to disk
            output_prefix: Filename prefix for outputs
            clahe_clip: CLAHE contrast clip limit (from sidebar slider)
            ransac_thresh: RANSAC reprojection threshold in pixels (from sidebar slider)
            enable_mc_dropout: Whether to run MC Dropout uncertainty estimation
            enable_hierarchical: Route matching through the scale-bridging
                pyramid (scale normalisation + pre-warped refinement) instead
                of a single full-resolution pass.
            enable_dense_fallback: When sparse feature matching produces no
                accepted transform, retry with dense area correlation. Two
                frames of the same ground under very different illumination
                have no repeatable keypoints, but they still correlate — see
                src/dense_align.py.
            force_dense: Skip sparse matching entirely and go straight to the
                dense estimator.
            scale_ratio: (reference GSD / source GSD) when known. Values > 1
                mean the source is finer. If None and the bridge is enabled,
                the ratio is recovered by search.
            source_gsd, reference_gsd: ground sample distances in metres per
                pixel. If both are given they define scale_ratio directly,
                which is faster and more reliable than searching.
            progress_callback: Optional callable(step_idx, total_steps, message)
                invoked as each of the 6 stages begins (drives UI progress)

        Returns:
            dict containing report, homography, warped_source, blend_overlay,
            match_info, uncertainty_result, hierarchical_stages
        """
        start_time = time.time()
        print("=" * 60)
        print("  🛰️ EXECUTING CHANDRAYAAN-2 REGISTRATION PIPELINE")
        print("=" * 60)

        def _step(i, msg):
            print(f"[{i}/6] {msg}")
            if progress_callback is not None:
                try:
                    progress_callback(i, 6, msg)
                except Exception:
                    pass  # UI progress must never break the pipeline

        # ── 1. Data Ingestion ──────────────────────────────────────────
        _step(1, "Ingesting source & reference images")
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
        _step(2, f"Illumination normalization (CLAHE clip={clahe_clip})")
        source_prep, reference_prep = preprocess_pair(
            source_raw, reference_raw, clip_limit=clahe_clip
        )

        # ── 3. Feature Matching (DINOv2 + SuperPoint + LightGlue) ─────
        _step(3, "DINOv2 cross-modal analysis + SuperPoint/LightGlue matching")
        hierarchical_stages = None
        dense_stages = None
        estimator = "sparse features (SuperPoint + LightGlue)"

        scale_info = None

        # The scale ratio is quoted against the images as stored, but ingestion
        # downsamples anything larger than max_image_size and matching happens
        # at that working resolution. Rebase once, here, so every estimator that
        # consumes the ratio sees the same, correct number.
        if scale_ratio is None and source_gsd and reference_gsd:
            scale_ratio = float(reference_gsd) / float(source_gsd)
            print(f"      Scale ratio from sensor GSD: {scale_ratio:.2f}x "
                  f"({source_gsd:g} m/px -> {reference_gsd:g} m/px)")
        if scale_ratio is not None:
            fs = source_orig.shape[1] / source_raw.shape[1]
            fr = reference_orig.shape[1] / reference_raw.shape[1]
            working_ratio = scale_ratio * fr / fs
            if abs(working_ratio - scale_ratio) > 1e-6:
                print(f"      Rebased to working resolution: "
                      f"{scale_ratio:.2f}x -> {working_ratio:.2f}x "
                      f"(source /{fs:.2f}, reference /{fr:.2f})")
            scale_ratio = working_ratio

        if force_dense:
            print("      Dense area correlation (requested directly)...")
            dense_result = self.dense.match(
                source_prep, reference_prep,
                scale_ratio=scale_ratio, ransac_threshold=ransac_thresh)
            match_result = dense_result["match_result"]
            verify_result = dense_result["verify_result"]
            H = verify_result.get("homography")
            dense_stages = dense_result.get("stages", [])
            estimator = "dense area correlation"
            scale_info = {"scale_ratio_used": dense_result.get("scale_ratio_used"),
                          "scale_search": [],
                          "scale_ratio_source": ("metadata"
                                                 if (source_gsd and reference_gsd)
                                                 else "supplied" if scale_ratio is not None
                                                 else "estimated")}
        elif enable_hierarchical:
            print("      Using scale-bridging pyramid (normalise scale, then refine)...")
            hier_result = self.scale_pyramid.match(
                source_prep, reference_prep,
                scale_ratio=scale_ratio, ransac_threshold=ransac_thresh,
            )
            hierarchical_stages = hier_result.get("stages", [])
            match_result = hier_result["match_result"]
            # Already a full verify dict in original coords (errors, distribution)
            verify_result = hier_result["verify_result"]
            H = verify_result.get("homography")
            scale_info = {
                "scale_ratio_used": hier_result.get("scale_ratio_used"),
                "scale_search": hier_result.get("scale_search") or [],
                "scale_ratio_source": ("metadata" if (source_gsd and reference_gsd)
                                       else "supplied" if scale_ratio is not None
                                       else "estimated"),
            }
            print(f"      Verified {verify_result.get('num_inliers', 0)} inliers "
                  f"({verify_result.get('inlier_ratio', 0.0)*100:.1f}%).")
        else:
            match_result = self.matcher.match(source_prep, reference_prep)
            print(f"      Found {match_result['num_matches']} raw candidate matches.")
            if "dinov2_similarity" in match_result:
                print(f"      DINOv2 cross-modal similarity: {match_result['dinov2_similarity']:.3f}")

            # ── 4. Geometric Verification & Inlier Filtering (RANSAC) ──
            _step(4, f"RANSAC homography estimation (thresh={ransac_thresh or 'default'} px)")
            verify_result = verify_matches(
                match_result, source_prep.shape,
                ransac_threshold=ransac_thresh,
                reference_shape=reference_prep.shape,
            )
            H = verify_result["homography"]
            print(f"      Verified {verify_result['num_inliers']} inliers "
                  f"({verify_result['inlier_ratio']*100:.1f}%).")

        # Sparse matching needs repeatable keypoints. Where illumination differs
        # enough that the detector fires in different places — a grazing-lit
        # polar frame against an illumination-averaged basemap — it returns a
        # handful of matches and nothing survives verification. Area correlation
        # does not depend on keypoints at all, so it is worth a second attempt
        # before declaring the pair unregisterable.
        if H is None and enable_dense_fallback and not force_dense:
            sparse_reason = (verify_result or {}).get("rejection_reason")
            print(f"      Sparse matching did not produce a transform "
                  f"({sparse_reason}).")
            print("      Retrying with dense area correlation...")
            dense_result = self.dense.match(
                source_prep, reference_prep,
                scale_ratio=scale_ratio, ransac_threshold=ransac_thresh)
            dense_stages = dense_result.get("stages", [])
            if dense_result["verify_result"].get("homography") is not None:
                # DINOv2 ran during the sparse attempt and its similarity score
                # is *most* informative here: it is the evidence that the terrain
                # was recognised semantically even though no keypoint survived.
                # Replacing match_result wholesale would discard it exactly when
                # it matters, so carry it across.
                semantic = {k: v for k, v in (match_result or {}).items()
                            if k.startswith("dinov2_")}
                match_result = {**dense_result["match_result"], **semantic}
                verify_result = dense_result["verify_result"]
                H = verify_result["homography"]
                estimator = "dense area correlation (sparse fallback)"
                scale_info = dict(scale_info or {})
                scale_info.setdefault("scale_ratio_used",
                                      dense_result.get("scale_ratio_used"))
                print(f"      Dense fallback verified {verify_result['num_inliers']} "
                      f"inliers ({verify_result['inlier_ratio']*100:.1f}%).")
            else:
                # Keep the sparse rejection reason as the headline and record the
                # dense one alongside it, so the failure report says that both
                # estimators were tried rather than only naming the last one.
                verify_result = dict(verify_result or {})
                verify_result["dense_rejection_reason"] = \
                    dense_result["verify_result"].get("rejection_reason")
                print("      Dense fallback also found no transform: "
                      f"{verify_result['dense_rejection_reason']}")

        # ── 5. Monte Carlo Dropout Uncertainty Estimation ──────────────
        # MC Dropout perturbs the *sparse* matcher's descriptors and measures how
        # far its keypoints wander. When the dense estimator produced the
        # transform, those keypoints are not the tie-points behind the result --
        # they are the ones that just failed verification. Reporting their
        # confidence beside a dense result attaches a reassuring number to the
        # wrong thing, so it is skipped and the reason recorded instead.
        uncertainty_result = None
        uncertainty_skipped = None
        if enable_mc_dropout and "dense" in estimator:
            uncertainty_skipped = (
                "MC Dropout measures sparse keypoint stability. This pair was "
                "registered by dense area correlation, whose tie-points come from "
                "window correlation rather than keypoints, so the figure would not "
                "describe the result shown."
            )
            _step(5, "Monte Carlo Dropout: not applicable to a dense result")
            print(f"      {uncertainty_skipped}")
        elif enable_mc_dropout:
            mc_passes = self.cfg.get("mc_dropout_passes", 10)
            _step(5, f"Monte Carlo Dropout uncertainty ({mc_passes} passes)")
            try:
                uncertainty_result = estimate_uncertainty(
                    self.matcher, source_prep, reference_prep,
                    n_passes=mc_passes
                )
                print(f"      Mean confidence: {uncertainty_result['mean_confidence']:.3f}")
                print(f"      High-confidence points: {uncertainty_result['high_confidence_count']}")
                print(f"      Low-confidence points: {uncertainty_result['low_confidence_count']}")
            except Exception as e:
                print(f"      ⚠ MC Dropout failed: {e}")
                uncertainty_result = {
                    "mean_confidence": 0.0,
                    "high_confidence_count": 0,
                    "low_confidence_count": 0,
                    "per_point_uncertainty": np.array([]),
                    "per_point_confidence": np.array([]),
                    "uncertainty_map": None,
                }
        else:
            _step(5, "Monte Carlo Dropout: skipped")

        if uncertainty_skipped:
            report_uncertainty_note = uncertainty_skipped
        else:
            report_uncertainty_note = None

        # ── 6. Image Registration & Evaluation ─────────────────────────
        _step(6, "Warping source into reference frame & compiling report")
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
        report = generate_evaluation_report(
            verify_result, match_result,
            uncertainty_result=uncertainty_result
        )
        report["elapsed_time_sec"] = time.time() - start_time

        # Add DINOv2 similarity to report
        if "dinov2_similarity" in (match_result or {}):
            report["dinov2_similarity"] = match_result["dinov2_similarity"]

        # Scale-bridge diagnostics: what ratio was used and where it came from
        if scale_info:
            report.update(scale_info)

        # Add hierarchical stage info
        if hierarchical_stages:
            report["hierarchical_stages"] = hierarchical_stages

        # Which estimator produced the result, and what the dense stage did.
        report["estimator"] = estimator
        if report_uncertainty_note:
            report["uncertainty_not_applicable"] = report_uncertainty_note
        if dense_stages:
            report["dense_stages"] = dense_stages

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
                inlier_mask=verify_result.get("inlier_mask"),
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
            "matches_vis": matches_vis,
            "uncertainty_result": uncertainty_result,
            "hierarchical_stages": hierarchical_stages,
            "dense_stages": dense_stages,
            "estimator": estimator,
        }
