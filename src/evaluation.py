"""
Evaluation — Compute ISRO-required metrics.

Metrics (as specified by ISRO):
1. RMSE (Root Mean Square Error) — registration accuracy
2. Inlier Match Count — number of verified correspondences
3. Inlier Ratio — fraction of matches that are geometrically consistent
"""

import numpy as np
from datetime import datetime


def compute_rmse(errors: np.ndarray) -> float:
    """
    Compute Root Mean Square Error from reprojection errors.
    
    RMSE = sqrt(mean(errors²))
    
    Target: < 0.5 pixels for sub-pixel accuracy
    """
    if len(errors) == 0:
        return float('inf')
    return float(np.sqrt(np.mean(errors ** 2)))


def compute_inlier_ratio(num_inliers: int, num_total: int) -> float:
    """
    Compute inlier ratio.
    
    Inlier Ratio = verified_matches / total_matches
    Higher is better. > 0.6 is good.
    """
    if num_total == 0:
        return 0.0
    return num_inliers / num_total


def compute_max_error(errors: np.ndarray) -> float:
    """Maximum reprojection error."""
    if len(errors) == 0:
        return float('inf')
    return float(np.max(errors))


def compute_median_error(errors: np.ndarray) -> float:
    """Median reprojection error (robust to outliers)."""
    if len(errors) == 0:
        return float('inf')
    return float(np.median(errors))


def generate_evaluation_report(verification_result: dict,
                                match_result: dict = None,
                                uncertainty_result: dict = None) -> dict:
    """
    Generate a complete evaluation report.
    
    Args:
        verification_result: Output from geometric_verify.verify_matches()
        match_result: Optional, output from matcher.match()
        uncertainty_result: Optional, output from uncertainty.estimate_uncertainty()
    
    Returns:
        Complete evaluation report dict
    """
    errors = verification_result.get("reprojection_errors", np.array([]))
    
    report = {
        # ── ISRO-Required Metrics ──
        "rmse": compute_rmse(errors),
        "inlier_match_count": verification_result.get("num_inliers", 0),
        "inlier_ratio": verification_result.get("inlier_ratio", 0.0),
        
        # ── Additional Metrics ──
        "total_matches": verification_result.get("num_total", 0),
        "median_error": compute_median_error(errors),
        "max_error": compute_max_error(errors),
        "mean_error": verification_result.get("mean_reproj_error", float('inf')),
        
        # ── Distribution Metrics ──
        "distribution_uniform": verification_result.get("distribution", {}).get("is_uniform", False),
        "distribution_coverage": verification_result.get("distribution", {}).get("coverage", 0.0),
        
        # ── Status ──
        "sub_pixel_achieved": compute_rmse(errors) < 0.5,
        "homography_found": verification_result.get("homography") is not None,
        "timestamp": datetime.now().isoformat(),
    }
    
    # Add keypoint detection stats if available
    if match_result:
        report["source_keypoints_detected"] = match_result.get("source_total_keypoints", 0)
        report["reference_keypoints_detected"] = match_result.get("reference_total_keypoints", 0)
    
    # Add MC Dropout Uncertainty stats if available
    if uncertainty_result:
        report["mean_confidence"] = uncertainty_result.get("mean_confidence", 0.0)
        report["high_confidence_count"] = uncertainty_result.get("high_confidence_count", 0)
        report["low_confidence_count"] = uncertainty_result.get("low_confidence_count", 0)
        
    return report


def print_report(report: dict):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 55)
    print("  📊 EVALUATION REPORT")
    print("=" * 55)
    
    # ISRO-Required
    print("\n  ── ISRO-Required Metrics ──────────────────")
    rmse = report['rmse']
    rmse_status = "✅" if rmse < 0.5 else ("⚠️" if rmse < 2.0 else "❌")
    print(f"  {rmse_status}  RMSE:              {rmse:.4f} px")
    print(f"  {'✅' if report['inlier_match_count'] > 10 else '⚠️'}  Inlier Count:      {report['inlier_match_count']}")
    ir = report['inlier_ratio']
    ir_status = "✅" if ir > 0.6 else ("⚠️" if ir > 0.3 else "❌")
    print(f"  {ir_status}  Inlier Ratio:      {ir:.4f} ({ir*100:.1f}%)")
    
    # Additional
    print("\n  ── Additional Metrics ─────────────────────")
    print(f"      Total Matches:    {report['total_matches']}")
    print(f"      Median Error:     {report['median_error']:.4f} px")
    print(f"      Max Error:        {report['max_error']:.4f} px")
    
    # Distribution
    print("\n  ── Distribution ──────────────────────────")
    dist_ok = report['distribution_uniform']
    print(f"  {'✅' if dist_ok else '⚠️'}  Uniform:           {'Yes' if dist_ok else 'No'}")
    print(f"      Coverage:         {report['distribution_coverage']*100:.1f}%")
    
    # Overall
    print("\n  ── Overall ───────────────────────────────")
    subpx = report['sub_pixel_achieved']
    print(f"  {'✅' if subpx else '❌'}  Sub-pixel (<0.5px): {'ACHIEVED' if subpx else 'NOT YET'}")
    print(f"  {'✅' if report['homography_found'] else '❌'}  Homography:         {'Found' if report['homography_found'] else 'Failed'}")
    
    if report.get("source_keypoints_detected"):
        print(f"\n      Source keypoints:  {report['source_keypoints_detected']}")
        print(f"      Ref keypoints:    {report['reference_keypoints_detected']}")
        
    if "mean_confidence" in report:
        print("\n  ── Uncertainty Estimation (MC Dropout) ─────────")
        conf = report['mean_confidence']
        print(f"  {'✅' if conf > 0.7 else '⚠️'}  Mean Confidence:   {conf:.3f}")
        print(f"      High Conf Points: {report['high_confidence_count']}")
        print(f"      Low Conf Points:  {report['low_confidence_count']}")
    
    if "dinov2_similarity" in report:
        print("\n  ── Cross-Modal Semantic Analysis ───────────────")
        sim = report['dinov2_similarity']
        print(f"  {'✅' if sim > 0.5 else '⚠️'}  DINOv2 Similarity: {sim:.3f}")
    
    print("\n" + "=" * 55)
