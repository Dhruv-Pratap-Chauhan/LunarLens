"""
Create a test pair using the ENTIRE untouched raw Chandrayaan-2 pushbroom strip uploaded by the user.
"""

import cv2
import numpy as np
import os
import sys

# Paths resolve relative to the repo; pass a strip path as argv[1] to override.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REAL_DIR = os.path.join(_PROJECT_ROOT, "data", "real")
OHRC_STRIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_REAL_DIR, "real_isro_ohrc_pradan.png")
DESKTOP_DIR = os.environ.get("LUNARLENS_EXPORT_DIR", _REAL_DIR)

def create_full_strip_pair():
    # Load exact original untouched strip
    img = cv2.imread(OHRC_STRIP, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error loading image")
        return
    
    h, w = img.shape
    print(f"Original Raw ISRO Strip Shape: {w}x{h} px")
    
    # Source is 100% the exact raw strip
    src_full = img.copy()
    
    # Reference is the entire orbital swath in the reference coordinate system
    # Apply orbital rotation (e.g. 10 deg) and scale shift to the entire strip
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, 12.0, 0.95)
    M[0, 2] += 15
    M[1, 2] -= 25
    
    # Perspective tilt across the flight track
    H = np.eye(3)
    H[:2] = M
    H[2, 1] = 0.00005
    
    ref_full = cv2.warpPerspective(src_full, H, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    os.makedirs(DESKTOP_DIR, exist_ok=True)
    os.makedirs(_REAL_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DESKTOP_DIR, "Pair6_Full_ISRO_Raw_Strip_Source.png"), src_full)
    cv2.imwrite(os.path.join(DESKTOP_DIR, "Pair6_Full_ISRO_Raw_Strip_Reference.png"), ref_full)
    cv2.imwrite(os.path.join(_REAL_DIR, "pair6_full_isro_source.png"), src_full)
    cv2.imwrite(os.path.join(_REAL_DIR, "pair6_full_isro_reference.png"), ref_full)
    
    print("✓ Successfully generated Pair 6 with the ENTIRE untouched raw ISRO strip!")

if __name__ == "__main__":
    create_full_strip_pair()
