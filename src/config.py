"""
Global Configuration for Chandrayaan-2 Image Registration Pipeline.

Change DEVICE and MODEL_SIZE to scale from prototype to full version.
"""

import torch
import os

# ── DEVICE SELECTION ──────────────────────────────────────────────────────────
# "mps"  → Apple M1/M2 GPU (prototype on Mac)
# "cuda" → NVIDIA GPU (RTX 5050 for final)
# "cpu"  → Fallback

def _cuda_actually_works() -> bool:
    """
    Whether CUDA can run a kernel, not merely whether it is present.

    `torch.cuda.is_available()` answers "is there a driver and a device", which
    is not the same question. Install a wheel built for the wrong architecture --
    cu126 on an RTX 50-series card, say, where Blackwell needs sm_120 -- and it
    reports True, then every kernel launch dies with "no kernel image is
    available for execution on the device". That failure surfaces deep in the
    matcher rather than at startup, which is the worst place for it.

    So launch one real kernel and synchronise. Costs a few milliseconds once.
    """
    if not torch.cuda.is_available():
        return False
    try:
        probe = torch.randn(64, 64, device="cuda")
        float((probe @ probe).sum().item())      # forces a launch and a sync
        return True
    except Exception as exc:  # noqa: BLE001 — any failure means "use something else"
        print(f"  ⚠ CUDA reports a device but cannot run kernels ({type(exc).__name__}). "
              f"Falling back to CPU.")
        print(f"    Usually a PyTorch build that does not match the card — an "
              f"RTX 50-series (Blackwell) needs the cu128 wheel or newer.")
        return False


def get_device():
    if _cuda_actually_works():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

DEVICE = get_device()

# ── MODEL SIZE ────────────────────────────────────────────────────────────────
# "light" → Prototype variants (M1, 8GB)
# "full"  → Original full-weight models (RTX 5050, 16GB)
MODEL_SIZE = "light"

# ── MODEL CONFIGS ─────────────────────────────────────────────────────────────
MODELS = {
    "light": {
        # Prototype profile, sized for 8GB unified memory (M1/M2 base, CPU-only
        # VPS). Larger DINOv2 variants and dense matchers (LoFTR/RoMa) do not
        # fit alongside the web server + browser on 8GB and will swap during MC
        # dropout -- see docs/ROADMAP.md for the upgrade path when a GPU host
        # is available.
        "dinov2_variant": "dinov2_vits14",         # 85MB
        "lightglue_features": "superpoint",        # SuperPoint + LightGlue
        # Bumped from 1024. LightGlue is O(N^2) in keypoints so this doubles
        # the matcher's cost, but on MPS with SuperPoint outputs that is still
        # sub-second per pair, and the extra tie-points measurably improve grid
        # coverage on textured terrain.
        "max_keypoints": 2048,
        # Held at 1024. BENCHMARKS.md 8a: raising to 2400 moved inlier RMSE
        # 0.883 -> 0.935 on the polar pair -- keypoint localisation is the
        # binding constraint, not pixel count, so bigger images cost memory for
        # no accuracy gain.
        "max_image_size": 1024,
        # Held at 10. Bumping to 20 pushed a Mode 1 run to 8s on M1 MPS while
        # mean confidence stayed pegged at 0.999 -- the marginal information
        # gain does not justify the added demo latency.
        "mc_dropout_passes": 10,
        "sam_enabled": False,                      # Too heavy for 8GB
    },
    "full": {
        "dinov2_variant": "dinov2_vitb14",         # 330MB
        "lightglue_features": "superpoint",        # Or switch to LoFTR
        "max_keypoints": 2048,
        "max_image_size": 4096,
        "mc_dropout_passes": 50,
        "sam_enabled": True,
    }
}

def get_model_config():
    return MODELS[MODEL_SIZE]

# ── SUPPLY-CHAIN PINS ─────────────────────────────────────────────────────────
# torch.hub downloads and *executes* hubconf.py from this GitHub repo at load
# time. Pinning to an exact commit means an upstream push can't change what
# runs on our machine. skip_validation also avoids a GitHub API round-trip on
# every start (which hangs on a VPS with flaky GitHub access).
DINOV2_HUB_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"

# ── PATHS ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
SAMPLE_DIR   = os.path.join(DATA_DIR, "sample")
REAL_DIR     = os.path.join(DATA_DIR, "real")
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "output")

# ── LOCAL PLANETARY PRODUCTS ──────────────────────────────────────────────────
# Directories scanned for PDS4 / ISIS products the operator already holds on
# this machine. A full Chandrayaan-2 OHRC strip is ~1.2 GB, so it is read from
# disk in windows rather than uploaded through a browser -- see
# src/geotiff_io.read_planetary and docs/DATA.md.
#
# This is a scan list, not a path the user types. The dashboard offers what it
# finds here and nothing else: a free-text path field on a public host would be
# an arbitrary-file-read hole, and no amount of extension filtering fixes that.
PRODUCT_SEARCH_DIRS = [
    os.path.join(DATA_DIR, "real", "isro"),
    os.path.expanduser("~/Downloads"),
]
PRODUCT_SCAN_MAX_DEPTH = 6      # keep a stray scan of a deep tree cheap

# Create dirs if needed
os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── REGISTRATION PARAMS ──────────────────────────────────────────────────────
RANSAC_THRESHOLD   = 3.0      # RANSAC reprojection threshold in pixels
RANSAC_CONFIDENCE  = 0.999    # RANSAC confidence level
MIN_MATCHES        = 10       # Minimum candidate matches to attempt registration
SUBPIXEL_TARGET    = 0.5      # Target accuracy in pixels

# Acceptance gates. A homography needs only 4 points, but a fit from a handful
# of clustered or collinear points scores a low reprojection error while being
# geometric nonsense — the error metric cannot detect it. These thresholds, plus
# validate_homography() in geometric_verify.py, reject those instead of
# reporting them as a successful registration.
MIN_INLIERS        = 15       # Minimum geometrically consistent matches to accept
MIN_INLIER_RATIO   = 0.10     # Minimum share of candidates agreeing on one transform

# ── PRINT CONFIG ON IMPORT ────────────────────────────────────────────────────
def print_config():
    cfg = get_model_config()
    print("=" * 50)
    print("  Chandrayaan-2 Image Registration — Config")
    print("=" * 50)
    print(f"  Device:          {DEVICE}")
    print(f"  Model Size:      {MODEL_SIZE}")
    print(f"  DINOv2:          {cfg['dinov2_variant']}")
    print(f"  Matcher:         LightGlue ({cfg['lightglue_features']})")
    print(f"  Max Keypoints:   {cfg['max_keypoints']}")
    print(f"  Max Image Size:  {cfg['max_image_size']}px")
    print(f"  MC Dropout:      {cfg['mc_dropout_passes']} passes")
    print(f"  SAM Enabled:     {cfg['sam_enabled']}")
    print(f"  RANSAC Thresh:   {RANSAC_THRESHOLD}px")
    print(f"  Output Dir:      {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    print_config()
