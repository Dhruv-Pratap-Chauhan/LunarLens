"""
Feature Matcher — DINOv2 Cross-Modal Embeddings + SuperPoint + LightGlue.

Core matching engine that:
1. Extracts DINOv2 semantic embeddings for cross-modal understanding
2. Detects keypoints using SuperPoint
3. Matches them across image pairs using LightGlue
4. Returns keypoints, matches, confidence scores, and DINOv2 similarity

Prototype:  DINOv2 ViT-S/14 (85MB) + LightGlue (runs on MPS/CPU)
Final:      DINOv2 ViT-B/14 (330MB) + LoFTR for denser matches
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch
from src.config import DEVICE, get_model_config, DINOV2_HUB_REPO


class LunarMatcher:
    """
    Feature matching engine for lunar image registration.
    Uses DINOv2 for semantic cross-modal embeddings + SuperPoint for keypoint
    detection + LightGlue for correspondence matching.
    """

    def __init__(self, device=None):
        self.device = device or DEVICE
        cfg = get_model_config()
        self.max_keypoints = cfg["max_keypoints"]
        self.dinov2_variant = cfg["dinov2_variant"]

        # ── Load DINOv2 Foundation Model ──────────────────────────────
        print(f"  Loading DINOv2 ({self.dinov2_variant})...")
        self.dinov2 = torch.hub.load(
            DINOV2_HUB_REPO, self.dinov2_variant,
            trust_repo=True, skip_validation=True,
        )
        self.dinov2 = self.dinov2.eval().to(self.device)
        print(f"  ✓ DINOv2 ready ({self.dinov2_variant})")

        # ── Load SuperPoint + LightGlue ──────────────────────────────
        print(f"  Loading SuperPoint (max_keypoints={self.max_keypoints})...")
        self.extractor = SuperPoint(
            max_num_keypoints=self.max_keypoints
        ).eval().to(self.device)

        print(f"  Loading LightGlue...")
        self.matcher = LightGlue(
            features="superpoint"
        ).eval().to(self.device)

        print(f"  ✓ Full matcher ready on {self.device}")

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
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)

        return tensor.to(self.device)

    def _prepare_for_dinov2(self, img: np.ndarray) -> torch.Tensor:
        """
        Prepare image for DINOv2 inference.
        DINOv2 expects (B, 3, H, W) with ImageNet normalization.
        Image dimensions must be divisible by 14 (patch size).
        """
        if img.dtype != np.float32:
            img = img.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0

        # Convert grayscale to 3-channel
        if len(img.shape) == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 1:
            img = np.concatenate([img, img, img], axis=-1)

        # Resize to be divisible by 14 (DINOv2 patch size)
        h, w = img.shape[:2]
        new_h = (h // 14) * 14
        new_w = (w // 14) * 14
        if new_h == 0:
            new_h = 14
        if new_w == 0:
            new_w = 14
        img = cv2.resize(img, (new_w, new_h))

        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std

        # (H, W, 3) -> (1, 3, H, W)
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
        return tensor.to(self.device)

    def extract_dinov2_features(self, img: np.ndarray) -> torch.Tensor:
        """
        Extract DINOv2 patch-level semantic feature tokens.

        Args:
            img: Image (float32 [0,1], grayscale or RGB)

        Returns:
            Feature tensor (1, N_patches, D) where D=384 for ViT-S/14
        """
        tensor = self._prepare_for_dinov2(img)
        with torch.no_grad():
            features = self.dinov2.forward_features(tensor)
            patch_tokens = features["x_norm_patchtokens"]  # (1, N, D)
        return patch_tokens

    def compute_dinov2_similarity(self, source: np.ndarray,
                                   reference: np.ndarray) -> dict:
        """
        Compute cross-modal semantic similarity between source and reference
        using DINOv2 embeddings.

        This is the key innovation: DINOv2 can understand that a bright
        optical crater and a dark infrared crater represent the same
        geological feature, even though their pixel values are completely
        different.

        Returns:
            dict with:
                - 'similarity_score': float (0-1, cosine similarity of global features)
                - 'source_features': tensor of patch tokens
                - 'reference_features': tensor of patch tokens
                - 'similarity_map': np.ndarray heatmap of per-patch similarities
        """
        src_features = self.extract_dinov2_features(source)
        ref_features = self.extract_dinov2_features(reference)

        # Global similarity (CLS-equivalent: mean pool patch tokens)
        src_global = F.normalize(src_features.mean(dim=1), dim=-1)
        ref_global = F.normalize(ref_features.mean(dim=1), dim=-1)
        global_sim = float(F.cosine_similarity(src_global, ref_global).item())

        # Per-patch similarity map (for visualization)
        src_norm = F.normalize(src_features[0], dim=-1)  # (N_src, D)
        ref_norm = F.normalize(ref_features[0], dim=-1)  # (N_ref, D)
        sim_matrix = torch.mm(src_norm, ref_norm.T)       # (N_src, N_ref)

        # Best match similarity for each source patch
        best_sims = sim_matrix.max(dim=1).values.cpu().numpy()  # (N_src,)

        # Reshape to spatial grid for heatmap
        src_tensor = self._prepare_for_dinov2(source)
        h, w = src_tensor.shape[2], src_tensor.shape[3]
        grid_h, grid_w = h // 14, w // 14
        if len(best_sims) == grid_h * grid_w:
            sim_heatmap = best_sims.reshape(grid_h, grid_w)
            # Upsample to image resolution
            sim_heatmap = cv2.resize(sim_heatmap, (w, h),
                                     interpolation=cv2.INTER_LINEAR)
        else:
            sim_heatmap = None

        return {
            "similarity_score": global_sim,
            "source_features": src_features,
            "reference_features": ref_features,
            "similarity_map": sim_heatmap,
        }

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
        Uses DINOv2 for cross-modal semantic understanding + SuperPoint
        + LightGlue for precise keypoint correspondence.

        Args:
            source: Source image (grayscale float32 [0,1])
            reference: Reference image (grayscale float32 [0,1])

        Returns:
            dict with:
                - 'source_keypoints': (N, 2) numpy array
                - 'reference_keypoints': (N, 2) numpy array
                - 'confidence': (N,) numpy array
                - 'num_matches': int
                - 'source_all_keypoints': all detected keypoints in source
                - 'reference_all_keypoints': all detected keypoints in reference
                - 'dinov2_similarity': float (global cross-modal similarity)
        """
        # ── Step 1: DINOv2 Cross-Modal Semantic Analysis ──────────────
        dinov2_result = self.compute_dinov2_similarity(source, reference)

        # ── Step 2: SuperPoint Feature Detection + LightGlue Matching ─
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
            "dinov2_similarity": dinov2_result["similarity_score"],
            "dinov2_similarity_map": dinov2_result["similarity_map"],
        }
