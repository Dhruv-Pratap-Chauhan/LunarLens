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
from lightglue import LightGlue, SuperPoint, ALIKED
from lightglue.utils import numpy_image_to_torch
from src.config import DEVICE, get_model_config, DINOV2_HUB_REPO


def _to_unit_range(img: np.ndarray) -> np.ndarray:
    """
    Normalise an image to float32 in [0, 1], whatever it arrives as.

    The obvious test — `if img.max() > 1.0: img /= 255` — is subtly wrong on
    float input and caused a total, silent failure. Resampling a float image
    whose maximum is exactly 1.0 can overshoot to 1.0000001 through ordinary
    interpolation rounding; that trips the test, the array is divided by 255,
    and a perfectly good image becomes near-black. SuperPoint then finds zero
    keypoints, registration is rejected, and nothing in the metrics reveals
    that the input was destroyed rather than merely difficult.

    Decide on dtype and magnitude instead, then clamp, so a floating-point
    epsilon can never change the interpretation of the data.
    """
    if img.dtype == np.uint8:
        return (img.astype(np.float32) / 255.0)
    if img.dtype == np.uint16:
        return (img.astype(np.float32) / 65535.0)
    out = img.astype(np.float32, copy=False)
    if out.size and float(out.max()) > 1.5:      # genuinely 0-255 stored as float
        out = out / 255.0
    return np.clip(out, 0.0, 1.0)


class LunarMatcher:
    """
    Feature matching engine for lunar image registration.
    Uses DINOv2 for semantic cross-modal embeddings + a LightGlue-compatible
    keypoint detector (SuperPoint by default) + LightGlue for correspondence
    matching.
    """

    # Extractors LightGlue ships pretrained weights for and this class knows how
    # to build. Selected via cfg["lightglue_features"]; SuperPoint is the
    # measured default — see the comparison below before changing it.
    _EXTRACTORS = {"superpoint": SuperPoint, "aliked": ALIKED}

    def __init__(self, device=None):
        self.device = device or DEVICE
        cfg = get_model_config()
        self.max_keypoints = cfg["max_keypoints"]
        self.dinov2_variant = cfg["dinov2_variant"]
        self.feature_type = cfg.get("lightglue_features", "superpoint")
        self._cpu_extractor = None   # lazily built; see _extract_robust

        if self.feature_type not in self._EXTRACTORS:
            raise ValueError(f"Unknown lightglue_features {self.feature_type!r}; "
                             f"expected one of {list(self._EXTRACTORS)}")

        # ── Load DINOv2 Foundation Model ──────────────────────────────
        print(f"  Loading DINOv2 ({self.dinov2_variant})...")
        self.dinov2 = torch.hub.load(
            DINOV2_HUB_REPO, self.dinov2_variant,
            trust_repo=True, skip_validation=True,
        )
        self.dinov2 = self.dinov2.eval().to(self.device)
        print(f"  ✓ DINOv2 ready ({self.dinov2_variant})")

        # ── Load keypoint extractor + LightGlue ────────────────────────
        # ALIKED is available (bundled with the pinned LightGlue package) and
        # measurably localises tighter — inlier RMSE roughly halves on real
        # Chandrayaan-2 and NAC pairs. It is NOT the default: on the hardest
        # cross-modal pair tested (a false-colour Clementine iron map against
        # grey optical imagery) its transform error was 15.2 px against
        # SuperPoint's 1.17 px, on far fewer candidate matches. Tighter
        # self-consistency does not imply better cross-modal correspondence.
        # See docs/BENCHMARKS.md §6c for the full comparison before switching
        # cfg["lightglue_features"] to "aliked".
        extractor_cls = self._EXTRACTORS[self.feature_type]
        print(f"  Loading {extractor_cls.__name__} (max_keypoints={self.max_keypoints})...")
        self.extractor = extractor_cls(
            max_num_keypoints=self.max_keypoints
        ).eval().to(self.device)

        print(f"  Loading LightGlue ({self.feature_type})...")
        self.matcher = LightGlue(
            features=self.feature_type
        ).eval().to(self.device)

        print(f"  ✓ Full matcher ready on {self.device}")

    def _prepare_image(self, img: np.ndarray, device=None) -> torch.Tensor:
        """
        Convert numpy image to torch tensor for LightGlue.

        Args:
            img: Grayscale image (float32 [0,1]) shape (H, W)

        Returns:
            Torch tensor (1, 1, H, W) on device
        """
        img = _to_unit_range(img)

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # SuperPoint's encoder downsamples by 8. A side that is not a multiple
        # of 8 leaves the detection head and the descriptor grid disagreeing on
        # shape, and the extractor silently returns *zero* keypoints — which
        # surfaces downstream as "no matches" and is indistinguishable from a
        # genuine failure to find correspondence. Trimming a few edge rows or
        # columns is lossless in every way that matters and removes the whole
        # failure class.
        h, w = img.shape[:2]
        ch, cw = (h // 8) * 8, (w // 8) * 8
        if ch >= 8 and cw >= 8 and (ch != h or cw != w):
            img = img[:ch, :cw]

        tensor = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0).unsqueeze(0)
        return tensor.to(device if device is not None else self.device)

    def _prepare_for_dinov2(self, img: np.ndarray) -> torch.Tensor:
        """
        Prepare image for DINOv2 inference.
        DINOv2 expects (B, 3, H, W) with ImageNet normalization.
        Image dimensions must be divisible by 14 (patch size).
        """
        img = _to_unit_range(img)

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

    def _extract_robust(self, img: np.ndarray) -> dict:
        """
        Run SuperPoint on a numpy image, guarding against an empty detection.

        On the Apple MPS backend, SuperPoint intermittently returns *zero*
        keypoints for a perfectly ordinary image. It is not reproducible in
        isolation — the same array extracted on its own yields a full 1024
        keypoints every time — but appears once many differently-shaped tensors
        have been allocated on the same queue alongside DINOv2 and LightGlue.
        The symptom reaches the user as "no matches found" and a rejected
        registration, indistinguishable from a genuine failure to correspond.

        Recovery escalates: synchronise and clear the MPS cache, retry, then
        rebuild on CPU. The tensor is reconstructed from the numpy array at
        each step rather than moved between devices, because a tensor that
        already read back as empty cannot be trusted as the input to the
        fallback.

        CPU and CUDA are unaffected; the retry path simply never fires there.
        """
        feats = self._extract_on(img, self.device)
        if feats["keypoints"].shape[1] > 0:
            return feats

        dev = getattr(self.device, "type", str(self.device))
        if dev == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
            feats = self._extract_on(img, self.device)
            if feats["keypoints"].shape[1] > 0:
                return feats

        if self._cpu_extractor is None:
            self._cpu_extractor = self._EXTRACTORS[self.feature_type](
                max_num_keypoints=self.max_keypoints).eval().to("cpu")
        print("  ⚠ Empty keypoint detection on "
              f"{dev} — recovered via CPU extractor.")
        cpu_feats = self._extract_on(img, "cpu", extractor=self._cpu_extractor)
        return {k: (v.to(self.device) if torch.is_tensor(v) else v)
                for k, v in cpu_feats.items()}

    def _extract_on(self, img: np.ndarray, device, extractor=None) -> dict:
        """Build a fresh tensor from `img` on `device` and extract."""
        tensor = self._prepare_image(img, device=device)
        with torch.no_grad():
            return (extractor or self.extractor).extract(tensor)

    def extract_features(self, img: np.ndarray) -> dict:
        """
        Extract SuperPoint features from an image.

        Args:
            img: Grayscale image (float32 [0,1])

        Returns:
            dict with 'keypoints', 'descriptors', 'scores' tensors
        """
        return self._extract_robust(img)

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
        feats0 = self._extract_robust(source)
        feats1 = self._extract_robust(reference)

        if feats0["keypoints"].shape[1] == 0 or feats1["keypoints"].shape[1] == 0:
            return {
                "source_keypoints": np.zeros((0, 2)), "reference_keypoints": np.zeros((0, 2)),
                "confidence": np.zeros(0), "num_matches": 0,
                "source_all_keypoints": feats0["keypoints"][0].cpu().numpy(),
                "reference_all_keypoints": feats1["keypoints"][0].cpu().numpy(),
                "source_total_keypoints": int(feats0["keypoints"].shape[1]),
                "reference_total_keypoints": int(feats1["keypoints"].shape[1]),
                "dinov2_similarity": dinov2_result["similarity_score"],
                "dinov2_similarity_map": dinov2_result["similarity_map"],
            }

        with torch.no_grad():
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
