"""
Feature Matcher — SuperPoint + LightGlue.

Core matching engine that:
1. Detects keypoints using SuperPoint
2. Matches them across image pairs using LightGlue
3. Returns keypoints, matches, and confidence scores

Prototype:  LightGlue (light, runs on MPS/CPU)
Final:      Can switch to LoFTR for denser matches
"""

import torch
import numpy as np
from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch
from src.config import DEVICE, get_model_config


class LunarMatcher:
    """
    Feature matching engine for lunar image registration.
    Uses SuperPoint for keypoint detection + LightGlue for matching.
    """
    
    def __init__(self, device=None):
        self.device = device or DEVICE
        cfg = get_model_config()
        self.max_keypoints = cfg["max_keypoints"]
        
        print(f"  Loading SuperPoint (max_keypoints={self.max_keypoints})...")
        self.extractor = SuperPoint(
            max_num_keypoints=self.max_keypoints
        ).eval().to(self.device)
        
        print(f"  Loading LightGlue...")
        self.matcher = LightGlue(
            features="superpoint"
        ).eval().to(self.device)
        
        print(f"  ✓ Matcher ready on {self.device}")
    
    def _prepare_image(self, img: np.ndarray) -> torch.Tensor:
        """
        Convert numpy image to torch tensor for LightGlue.
        
        Args:
            img: Grayscale image (float32 [0,1]) shape (H, W)
        
        Returns:
            Torch tensor (1, 1, H, W) on device
        """
        if img.dtype != np.float32:
            img = img.astype(np.float32)
        
        # Ensure [0, 1] range
        if img.max() > 1.0:
            img = img / 255.0
        
        # LightGlue expects (H, W) or (C, H, W)
        if len(img.shape) == 2:
            # Grayscale: add channel dim
            tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
        elif len(img.shape) == 3:
            # Color: convert to grayscale first
            import cv2
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
        
        return tensor.to(self.device)
    
    def extract_features(self, img: np.ndarray) -> dict:
        """
        Extract SuperPoint features from an image.
        
        Args:
            img: Grayscale image (float32 [0,1])
        
        Returns:
            dict with 'keypoints', 'descriptors', 'scores' tensors
        """
        tensor = self._prepare_image(img)
        
        with torch.no_grad():
            features = self.extractor.extract(tensor)
        
        return features
    
    def match(self, source: np.ndarray, reference: np.ndarray) -> dict:
        """
        Match features between source and reference images.
        
        Args:
            source: Source image (grayscale float32 [0,1])
            reference: Reference image (grayscale float32 [0,1])
        
        Returns:
            dict with:
                - 'source_keypoints': (N, 2) numpy array of matched keypoints in source
                - 'reference_keypoints': (N, 2) numpy array of matched keypoints in reference
                - 'confidence': (N,) numpy array of match confidence scores
                - 'num_matches': int
                - 'source_all_keypoints': all detected keypoints in source
                - 'reference_all_keypoints': all detected keypoints in reference
        """
        # Extract features
        src_tensor = self._prepare_image(source)
        ref_tensor = self._prepare_image(reference)
        
        with torch.no_grad():
            feats0 = self.extractor.extract(src_tensor)
            feats1 = self.extractor.extract(ref_tensor)
            
            # Match
            matches_result = self.matcher({"image0": feats0, "image1": feats1})
        
        # Extract matched keypoints
        matches = matches_result["matches0"][0]  # (M,) indices into feats1
        valid = matches > -1
        
        src_kpts = feats0["keypoints"][0].cpu().numpy()    # All keypoints
        ref_kpts = feats1["keypoints"][0].cpu().numpy()
        
        # Get matched pairs
        matched_src_idx = torch.where(valid)[0].cpu().numpy()
        matched_ref_idx = matches[valid].cpu().numpy()
        
        matched_src_kpts = src_kpts[matched_src_idx]
        matched_ref_kpts = ref_kpts[matched_ref_idx]
        
        # Confidence scores
        if "matching_scores0" in matches_result:
            scores = matches_result["matching_scores0"][0][valid].cpu().numpy()
        else:
            scores = np.ones(len(matched_src_kpts))
        
        return {
            "source_keypoints": matched_src_kpts,
            "reference_keypoints": matched_ref_kpts,
            "confidence": scores,
            "num_matches": len(matched_src_kpts),
            "source_all_keypoints": src_kpts,
            "reference_all_keypoints": ref_kpts,
            "source_total_keypoints": len(src_kpts),
            "reference_total_keypoints": len(ref_kpts),
        }
