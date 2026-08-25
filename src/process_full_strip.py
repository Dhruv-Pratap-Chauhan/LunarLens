"""
Create a test pair using the ENTIRE untouched raw Chandrayaan-2 pushbroom strip uploaded by the user.
"""

import cv2
import numpy as np
import os

OHRC_STRIP = "/Users/dhruv/sih/data/real/real_isro_ohrc_pradan.png"
DESKTOP_DIR = "/Users/dhruv/Desktop/Chandrayaan2_Test_Images"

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
    
    # Save both
    p_src = os.path.join(DESKTOP_DIR, "Pair6_Full_ISRO_Raw_Strip_Source.png")
    p_ref = os.path.join(DESKTOP_DIR, "Pair6_Full_ISRO_Raw_Strip_Reference.png")
    
    cv2.imwrite(p_src, src_full)
    cv2.imwrite(p_ref, ref_full)
    
    # Also save to data/real
    cv2.imwrite("/Users/dhruv/sih/data/real/pair6_full_isro_source.png", src_full)
    cv2.imwrite("/Users/dhruv/sih/data/real/pair6_full_isro_reference.png", ref_full)
    
    print("✓ Successfully generated Pair 6 with the ENTIRE untouched raw ISRO strip!")

if __name__ == "__main__":
    create_full_strip_pair()
