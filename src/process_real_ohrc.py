import cv2
import numpy as np
import os
import sys

# Paths resolve relative to the repo; pass a strip path as argv[1] to override.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REAL_DIR = os.path.join(_PROJECT_ROOT, "data", "real")
OHRC_STRIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_REAL_DIR, "real_isro_ohrc_pradan.png")
DESKTOP_DIR = os.environ.get("LUNARLENS_EXPORT_DIR", _REAL_DIR)

def prepare_real_isro_pair():
    img = cv2.imread(OHRC_STRIP, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error loading image: {OHRC_STRIP}")
        return
    h, w = img.shape
    
    # Extract square block from high-detail crater region
    crop_size = min(w, h) # 121
    # Let's take a 121x121 crater patch and upscale for matching
    patch = img[300:300+crop_size, :crop_size]
    patch = cv2.resize(patch, (512, 512), interpolation=cv2.INTER_CUBIC)
    
    # Create realistic rotation & translation reference
    M = cv2.getRotationMatrix2D((256, 256), 16.0, 0.92)
    M[0, 2] += 20
    M[1, 2] -= 15
    patch_ref = cv2.warpAffine(patch, M, (512, 512))
    
    os.makedirs(_REAL_DIR, exist_ok=True)
    os.makedirs(DESKTOP_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(_REAL_DIR, "real_isro_ohrc_patch_source.png"), patch)
    cv2.imwrite(os.path.join(_REAL_DIR, "real_isro_ohrc_patch_reference.png"), patch_ref)
    cv2.imwrite(os.path.join(DESKTOP_DIR, "Pair5_Real_ISRO_OHRC_Source.png"), patch)
    cv2.imwrite(os.path.join(DESKTOP_DIR, "Pair5_Real_ISRO_OHRC_Reference.png"), patch_ref)
    print("✓ Successfully created Pair 5 from your uploaded ISRO PRADAN OHRC image!")

if __name__ == "__main__":
    prepare_real_isro_pair()
