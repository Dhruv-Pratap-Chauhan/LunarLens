import cv2
import numpy as np
import os

OHRC_STRIP = "/Users/dhruv/sih/data/real/real_isro_ohrc_pradan.png"
DESKTOP_DIR = "/Users/dhruv/Desktop/Chandrayaan2_Test_Images"

def prepare_real_isro_pair():
    img = cv2.imread(OHRC_STRIP, cv2.IMREAD_GRAYSCALE)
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
    
    p_src = "/Users/dhruv/sih/data/real/real_isro_ohrc_patch_source.png"
    p_ref = "/Users/dhruv/sih/data/real/real_isro_ohrc_patch_reference.png"
    
    cv2.imwrite(p_src, patch)
    cv2.imwrite(p_ref, patch_ref)
    
    cv2.imwrite(os.path.join(DESKTOP_DIR, "Pair5_Real_ISRO_OHRC_Source.png"), patch)
    cv2.imwrite(os.path.join(DESKTOP_DIR, "Pair5_Real_ISRO_OHRC_Reference.png"), patch_ref)
    print("✓ Successfully created Pair 5 from your uploaded ISRO PRADAN OHRC image!")

if __name__ == "__main__":
    prepare_real_isro_pair()
