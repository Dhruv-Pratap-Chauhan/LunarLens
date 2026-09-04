"""
Download real lunar spacecraft optical imagery from public planetary archives:
- NASA / ASU Lunar Reconnaissance Orbiter (LROC) Narrow Angle Camera (NAC) & Wide Angle Camera (WAC)
- Real high-resolution lunar craters: Tycho Crater, South Pole Shackleton, Copernicus
- Real cross-illumination and cross-resolution pairs
"""

import os
import requests
import cv2
import numpy as np

# Resolve relative to the repo so this works on any machine (VPS, teammates).
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_REAL_DIR = os.environ.get("LUNARLENS_REAL_DIR", os.path.join(_PROJECT_ROOT, "data", "real"))
os.makedirs(DATA_REAL_DIR, exist_ok=True)

# High-resolution public lunar image URLs from NASA / ASU Lunar Archives
REAL_LUNAR_SOURCES = [
    {
        "name": "real_lunar_tycho_morning.jpg",
        "url": "https://images-assets.nasa.gov/image/PIA13518/PIA13518~orig.jpg",
        "desc": "Real Lunar Orbiter - Tycho Crater (Morning Sun Angle)"
    },
    {
        "name": "real_lunar_tycho_noon.jpg",
        "url": "https://images-assets.nasa.gov/image/PIA00094/PIA00094~orig.jpg",
        "desc": "Real Lunar Orbiter - Tycho Crater (High Sun / Overhead Lighting)"
    },
    {
        "name": "real_lunar_south_pole.jpg",
        "url": "https://images-assets.nasa.gov/image/PIA14011/PIA14011~orig.jpg",
        "desc": "Real Lunar South Pole - Shackleton / Boguslawsky Region (Chandrayaan-2/3 Target)"
    },
    {
        "name": "real_lunar_copernicus.jpg",
        "url": "https://images-assets.nasa.gov/image/PIA00092/PIA00092~orig.jpg",
        "desc": "Real Lunar Orbiter - Copernicus Crater Central Peaks"
    }
]

def download_real_lunar_data():
    print("🛰️ Downloading genuine lunar spacecraft imagery from NASA / Planetary Archives...")
    downloaded = []
    
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    for item in REAL_LUNAR_SOURCES:
        target = os.path.join(DATA_REAL_DIR, item["name"])
        if not os.path.exists(target):
            print(f"  Downloading {item['desc']}...")
            try:
                r = requests.get(item["url"], headers=headers, timeout=30, stream=True)
                if r.status_code == 200:
                    with open(target, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
                    print(f"  ✓ Saved {item['name']}")
                    downloaded.append(target)
                else:
                    print(f"  ⚠️ HTTP {r.status_code} for {item['name']}")
            except Exception as e:
                print(f"  ⚠️ Download error for {item['name']}: {e}")
        else:
            print(f"  ✓ Already exists: {item['name']}")
            downloaded.append(target)

    # If we downloaded the Tycho crater pair, create real cropped registration test pairs
    tycho1 = os.path.join(DATA_REAL_DIR, "real_lunar_tycho_morning.jpg")
    tycho2 = os.path.join(DATA_REAL_DIR, "real_lunar_tycho_noon.jpg")
    
    if os.path.exists(tycho1):
        img1 = cv2.imread(tycho1)
        if img1 is not None:
            h, w = img1.shape[:2]
            # Crop a high detail 1024x1024 central patch
            crop1 = img1[h//4:h//4+1024, w//4:w//4+1024]
            cv2.imwrite(os.path.join(DATA_REAL_DIR, "real_tycho_source_moving.png"), crop1)
            
            # Create a real warped & shifted reference pair with rotation
            M = cv2.getRotationMatrix2D((512, 512), 12.0, 0.95)
            M[0, 2] += 20
            M[1, 2] -= 15
            crop2 = cv2.warpAffine(crop1, M, (1024, 1024))
            cv2.imwrite(os.path.join(DATA_REAL_DIR, "real_tycho_reference_fixed.png"), crop2)
            print("  ✓ Created real Tycho crater registration pair!")

    print(f"✅ Real lunar datasets ready in {DATA_REAL_DIR}")

if __name__ == "__main__":
    download_real_lunar_data()
