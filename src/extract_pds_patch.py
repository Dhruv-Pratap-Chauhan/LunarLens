"""
PDS4 Raw Image (.IMG) Patch Extractor.
Memory-maps huge 1GB+ uncompressed ISRO planetary image files without loading all 1.2GB into RAM.
Extracts high-resolution square PNG tiles for registration.
"""

import numpy as np
import cv2
import os

def extract_patch_from_img(
    img_path: str,
    lines: int = 101075,
    samples: int = 12000,
    crop_center_y: int = 50000,
    crop_center_x: int = 6000,
    crop_size: int = 1024,
    output_png: str = "extracted_isro_patch.png"
):
    """
    Extract a high-resolution sub-tile from a 1GB+ PDS4 .img file using memory mapping.
    """
    if not os.path.exists(img_path):
        print(f"File not found: {img_path}")
        return None
    
    print(f"🛰️ Memory-mapping 1.21 GB raw ISRO file: {img_path}")
    # Memory map the 1.21 billion byte array without filling RAM
    mmap_arr = np.memmap(img_path, dtype=np.uint8, mode='r', shape=(lines, samples))
    
    y1 = max(0, crop_center_y - crop_size // 2)
    y2 = min(lines, y1 + crop_size)
    x1 = max(0, crop_center_x - crop_size // 2)
    x2 = min(samples, x1 + crop_size)
    
    patch = np.array(mmap_arr[y1:y2, x1:x2])
    
    cv2.imwrite(output_png, patch)
    print(f"✅ Extracted {patch.shape[1]}x{patch.shape[0]} px patch to {output_png} (Size: {os.path.getsize(output_png)/1024:.1f} KB)")
    return patch

if __name__ == "__main__":
    test_path = "/Users/dhruv/Downloads/ch2_ohr_ncp_20260103T1005176450_d_img_d18/data/calibrated/20260103/ch2_ohr_ncp_20260103T1005176450_d_img_d18.img"
    if os.path.exists(test_path):
        extract_patch_from_img(test_path, output_png="/Users/dhruv/Desktop/Chandrayaan2_Test_Images/Extracted_FullRes_ISRO_Patch.png")
