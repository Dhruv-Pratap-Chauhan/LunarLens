import torch
import numpy as np
from collections import defaultdict
from src.config import DEVICE, get_model_config

def estimate_uncertainty(
    matcher: 'LunarMatcher',
    source: np.ndarray,
    reference: np.ndarray,
    n_passes: int = 10,
    noise_std: float = 0.01,
    confidence_threshold: float = 2.0
) -> dict:
    """
    Estimate uncertainty in feature matching using Monte Carlo Dropout.
    
    Since LightGlue uses pretrained networks that may lack standard dropout,
    this implements MC Dropout on the matching stage by adding stochastic
    Gaussian noise to feature descriptors across multiple passes.
    
    Args:
        matcher: Initialized LunarMatcher instance.
        source: Source image (numpy array).
        reference: Reference image (numpy array).
        n_passes: Number of stochastic passes (default: 10).
        noise_std: Standard deviation of Gaussian noise added to descriptors.
        confidence_threshold: Threshold for standard deviation (σ) to consider
                              a match confident (default: 2.0 px).
                              
    Returns:
        dict containing:
            - 'mean_confidence': float (average across all valid points)
            - 'high_confidence_count': int (points with confidence > 0.8)
            - 'low_confidence_count': int (points with confidence <= 0.8)
            - 'per_point_uncertainty': np.ndarray of σ values
            - 'per_point_confidence': np.ndarray of confidence values
            - 'uncertainty_map': None (placeholder for visualization-ready heatmap)
            - 'source_keypoints': np.ndarray of valid source keypoints
            - 'reference_keypoints': np.ndarray of mean reference keypoints
    """
    if n_passes < 2:
        print("Warning: n_passes < 2. Need at least 2 passes for uncertainty estimation.")
        
    src_tensor = matcher._prepare_image(source)
    ref_tensor = matcher._prepare_image(reference)
    
    # 1. Extract base features once
    with torch.no_grad():
        feats0 = matcher.extractor.extract(src_tensor)
        feats1 = matcher.extractor.extract(ref_tensor)
        
    src_kpts = feats0["keypoints"][0].cpu().numpy()
    ref_kpts = feats1["keypoints"][0].cpu().numpy()
    
    match_history = defaultdict(list)
    
    # 2. Run matching multiple times with added noise
    for i in range(n_passes):
        print(f"  MC Pass {i+1}/{n_passes}...")
        
        # Add small Gaussian noise to simulate stochastic variation
        noisy_desc0 = feats0["descriptors"] + torch.randn_like(feats0["descriptors"]) * noise_std
        noisy_desc1 = feats1["descriptors"] + torch.randn_like(feats1["descriptors"]) * noise_std
        
        noisy_feats0 = {**feats0, "descriptors": noisy_desc0}
        noisy_feats1 = {**feats1, "descriptors": noisy_desc1}
        
        with torch.no_grad():
            matches_result = matcher.matcher({"image0": noisy_feats0, "image1": noisy_feats1})
            
        matches = matches_result["matches0"][0]
        valid = matches > -1
        
        matched_src_idx = torch.where(valid)[0].cpu().numpy()
        matched_ref_idx = matches[valid].cpu().numpy()
        
        # 3. Collect all matched keypoint positions
        for s_idx, r_idx in zip(matched_src_idx, matched_ref_idx):
            match_history[s_idx].append(ref_kpts[r_idx])
            
    # 4. Compute statistics for consistently-matched keypoints
    consistent_src_kpts = []
    mean_ref_kpts = []
    uncertainties = []
    confidences = []
    
    for s_idx, ref_pts in match_history.items():
        if len(ref_pts) < 2:
            # Need at least 2 passes to compute standard deviation
            continue
            
        ref_pts_arr = np.array(ref_pts)
        
        # Mean position across passes
        mean_pos = np.mean(ref_pts_arr, axis=0)
        
        # Standard deviation (σ) as uncertainty (using spatial standard deviation)
        std_x = np.std(ref_pts_arr[:, 0])
        std_y = np.std(ref_pts_arr[:, 1])
        sigma = np.sqrt(std_x**2 + std_y**2)
        
        # Confidence score
        conf = 1.0 / (1.0 + sigma)
        
        consistent_src_kpts.append(src_kpts[s_idx])
        mean_ref_kpts.append(mean_pos)
        uncertainties.append(sigma)
        confidences.append(conf)
        
    if not consistent_src_kpts:
        return {
            'mean_confidence': 0.0,
            'high_confidence_count': 0,
            'low_confidence_count': 0,
            'per_point_uncertainty': np.array([]),
            'per_point_confidence': np.array([]),
            'uncertainty_map': None,
            'source_keypoints': np.array([]).reshape(0, 2),
            'reference_keypoints': np.array([]).reshape(0, 2)
        }
        
    uncertainties = np.array(uncertainties)
    confidences = np.array(confidences)
    consistent_src_kpts = np.array(consistent_src_kpts)
    mean_ref_kpts = np.array(mean_ref_kpts)
    
    # 5. Filter out low-confidence points (σ > threshold)
    valid_mask = uncertainties <= confidence_threshold
    
    final_src = consistent_src_kpts[valid_mask]
    final_ref = mean_ref_kpts[valid_mask]
    final_unc = uncertainties[valid_mask]
    final_conf = confidences[valid_mask]
    
    # 6. Format return dictionary
    mean_confidence = float(np.mean(final_conf)) if len(final_conf) > 0 else 0.0
    high_conf_count = int(np.sum(final_conf > 0.8))
    low_conf_count = int(np.sum(final_conf <= 0.8))
    
    return {
        'mean_confidence': mean_confidence,
        'high_confidence_count': high_conf_count,
        'low_confidence_count': low_conf_count,
        'per_point_uncertainty': final_unc,
        'per_point_confidence': final_conf,
        'uncertainty_map': None,
        'source_keypoints': final_src,
        'reference_keypoints': final_ref
    }
