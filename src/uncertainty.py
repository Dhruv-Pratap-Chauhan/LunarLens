import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from contextlib import contextmanager
from src.config import DEVICE, get_model_config


@contextmanager
def mc_dropout(model: nn.Module, p: float = 0.1):
    """
    Enable Monte Carlo Dropout on a pretrained network that was trained without
    dropout layers (test-time dropout injection, Ledda et al. 2023).

    Dropout is applied to the hidden activation of every transformer
    feed-forward block (the GELU output, where standard transformers place it).
    The hooks are removed on exit, so normal matching stays deterministic.
    """
    def drop(module, inputs, output):
        return F.dropout(output, p=p, training=True)

    handles = [m.register_forward_hook(drop) for m in model.modules() if isinstance(m, nn.GELU)]
    if not handles:
        raise ValueError("mc_dropout: model has no GELU activations to apply dropout to")
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def estimate_uncertainty(
    matcher: 'LunarMatcher',
    source: np.ndarray,
    reference: np.ndarray,
    n_passes: int = 10,
    dropout_p: float = 0.1,
    confidence_threshold: float = 2.0
) -> dict:
    """
    Estimate uncertainty in feature matching using Monte Carlo Dropout.
    
    SuperPoint features are extracted once; LightGlue is then run n_passes
    times with dropout active (see mc_dropout). The spread of each source
    keypoint's matched reference position across passes is its uncertainty.
    
    Args:
        matcher: Initialized LunarMatcher instance.
        source: Source image (numpy array).
        reference: Reference image (numpy array).
        n_passes: Number of stochastic passes (default: 10).
        dropout_p: Dropout probability inside LightGlue's transformer layers.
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
    matches_per_pass = []
    
    # 2. Run matching multiple times with dropout active
    for i in range(n_passes):
        print(f"  MC Pass {i+1}/{n_passes}...")
        with torch.no_grad(), mc_dropout(matcher.matcher, p=dropout_p):
            matches_result = matcher.matcher({"image0": feats0, "image1": feats1})
            
        matches = matches_result["matches0"][0]
        valid = matches > -1
        
        matches_per_pass.append(int(valid.sum()))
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
    match_rates = []
    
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
        
        # Confidence: how often the point matched at all, times how stable its match position was
        rate = len(ref_pts) / n_passes
        conf = rate / (1.0 + sigma)
        
        consistent_src_kpts.append(src_kpts[s_idx])
        mean_ref_kpts.append(mean_pos)
        uncertainties.append(sigma)
        confidences.append(conf)
        match_rates.append(rate)
        
    if not consistent_src_kpts:
        return {
            'mean_confidence': 0.0,
            'high_confidence_count': 0,
            'low_confidence_count': 0,
            'per_point_uncertainty': np.array([]),
            'per_point_confidence': np.array([]),
            'uncertainty_map': None,
            'source_keypoints': np.array([]).reshape(0, 2),
            'reference_keypoints': np.array([]).reshape(0, 2),
            'unstable_point_count': 0,
            'per_point_match_rate': np.array([]),
            'mean_matches_per_pass': float(np.mean(matches_per_pass)) if matches_per_pass else 0.0,
        }
        
    uncertainties = np.array(uncertainties)
    confidences = np.array(confidences)
    match_rates = np.array(match_rates)
    unstable_point_count = int(np.sum((uncertainties > 0) | (match_rates < 1.0)))
    consistent_src_kpts = np.array(consistent_src_kpts)
    mean_ref_kpts = np.array(mean_ref_kpts)
    
    # 5. Filter out low-confidence points (σ > threshold)
    valid_mask = uncertainties <= confidence_threshold
    
    final_src = consistent_src_kpts[valid_mask]
    final_ref = mean_ref_kpts[valid_mask]
    final_unc = uncertainties[valid_mask]
    final_conf = confidences[valid_mask]
    final_rate = match_rates[valid_mask]
    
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
        'reference_keypoints': final_ref,
        'unstable_point_count': unstable_point_count,
        'per_point_match_rate': final_rate,
        'mean_matches_per_pass': float(np.mean(matches_per_pass)),
    }

