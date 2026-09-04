"""
Sensor Data Generator — Simulates specific physical characteristics of all 3 Chandrayaan-2 sensors:
1. OHRC (0.25m/px, Panchromatic, ultra-fine crater/boulder detail)
2. TMC-2 (5m/px, Stereo visible, 3-band terrain context)
3. IIRS (80m/px, 256-band Hyperspectral IR, spectral/mineral absorption signatures)
"""

import cv2
import numpy as np
import os
from src.config import SAMPLE_DIR


def generate_sensor_suite(base_size=800, seed=42):
    """
    Generate authentic simulated data products for all 3 Chandrayaan-2 instruments
    covering the same lunar crater region.
    """
    np.random.seed(seed)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    # 1. Base Reference Basemap (e.g. LRO WAC global basemap ~100m)
    ref_basemap = cv2.resize(
        np.random.normal(130, 25, (40, 40)),
        (base_size, base_size),
        interpolation=cv2.INTER_CUBIC
    )

    # Large craters on basemap
    craters = [(400, 380, 140), (220, 200, 75), (600, 580, 90), (200, 600, 60), (620, 220, 50)]
    for cx, cy, r in craters:
        y, x = np.ogrid[:base_size, :base_size]
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        ref_basemap[dist <= r] -= 45 * (1 - (dist[dist <= r] / r)**2)
        ref_basemap[(dist >= r - 4) & (dist <= r + 6)] += 35

    ref_basemap = np.clip(ref_basemap, 0, 255).astype(np.uint8)

    # 2. OHRC Simulation (Ultra high resolution 0.25m - razor sharp edges, fine boulders)
    ohrc_raw = ref_basemap.copy().astype(np.float32)
    # Fine boulder noise & sharp micro-craters
    boulders = np.random.choice([0, 65], size=(base_size, base_size), p=[0.992, 0.008])
    for _ in range(80):
        mcx, mcy = np.random.randint(20, base_size-20, 2)
        mr = np.random.randint(4, 18)
        y, x = np.ogrid[:base_size, :base_size]
        d = np.sqrt((x - mcx)**2 + (y - mcy)**2)
        ohrc_raw[d <= mr] -= 35
        ohrc_raw[(d >= mr-1) & (d <= mr+2)] += 40

    ohrc_raw += boulders
    # Warp with perspective + sun illumination
    M_ohrc = cv2.getRotationMatrix2D((base_size/2, base_size/2), 15.0, 0.92)
    M_ohrc[0, 2] += 25
    M_ohrc[1, 2] -= 15
    H_ohrc = np.eye(3)
    H_ohrc[:2] = M_ohrc
    H_ohrc[2, 0] = 0.00008
    ohrc_warped = cv2.warpPerspective(ohrc_raw, H_ohrc, (base_size, base_size))
    ohrc_img = np.clip(ohrc_warped, 0, 255).astype(np.uint8)

    # 3. TMC-2 Simulation (Stereo 5m visible - 3-band RGB terrain with elevation shadows)
    tmc_base = cv2.GaussianBlur(ref_basemap, (5, 5), 0)
    tmc_rgb = np.zeros((base_size, base_size, 3), dtype=np.uint8)
    tmc_rgb[:, :, 0] = np.clip(tmc_base.astype(np.float32) * 0.95, 0, 255).astype(np.uint8)
    tmc_rgb[:, :, 1] = tmc_base
    tmc_rgb[:, :, 2] = np.clip(tmc_base.astype(np.float32) * 1.05, 0, 255).astype(np.uint8)
    M_tmc = cv2.getRotationMatrix2D((base_size/2, base_size/2), -12.0, 1.05)
    M_tmc[0, 2] -= 30
    M_tmc[1, 2] += 20
    H_tmc = np.eye(3)
    H_tmc[:2] = M_tmc
    tmc_warped = cv2.warpPerspective(tmc_rgb, H_tmc, (base_size, base_size))

    # 4. IIRS Simulation (Hyperspectral 80m - lower spatial resolution, false-color mineral/OH signature)
    iirs_lowres = cv2.resize(ref_basemap, (base_size // 8, base_size // 8), interpolation=cv2.INTER_AREA)
    iirs_smooth = cv2.resize(iirs_lowres, (base_size, base_size), interpolation=cv2.INTER_CUBIC)
    # Generate mineral / water-ice spectral absorption false-color layer
    mineral_map = np.zeros((base_size, base_size, 3), dtype=np.uint8)
    # Pyroxene/Olivine (Cyan/Green), Hydroxyl/Water Ice (Blue in cold shadowed craters)
    for cx, cy, r in craters:
        y, x = np.ogrid[:base_size, :base_size]
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        shadow_mask = (dist <= r * 0.8) & (x < cx)
        mineral_map[shadow_mask, 0] = 230  # Blue = H2O/OH ice absorption
        mineral_map[dist <= r, 1] = 160    # Green = Pyroxene mineral band

    mineral_map[:, :, 2] = iirs_smooth     # Red = Thermal background
    M_iirs = cv2.getRotationMatrix2D((base_size/2, base_size/2), 8.0, 0.95)
    M_iirs[0, 2] += 15
    M_iirs[1, 2] += 10
    H_iirs = np.eye(3)
    H_iirs[:2] = M_iirs
    iirs_warped = cv2.warpPerspective(mineral_map, H_iirs, (base_size, base_size))

    # Ground truth: each H_* maps basemap coords -> sensor coords (warpPerspective
    # semantics). The pipeline estimates sensor -> basemap, i.e. the inverse.
    np.savez(os.path.join(SAMPLE_DIR, "sensor_suite_ground_truth.npz"),
             ohrc=H_ohrc, tmc2=H_tmc, iirs=H_iirs, shape=np.array([base_size, base_size]))

    # Save all datasets
    paths = {
        "basemap": os.path.join(SAMPLE_DIR, "lunar_reference_basemap.png"),
        "ohrc": os.path.join(SAMPLE_DIR, "chandrayaan2_ohrc.png"),
        "tmc2": os.path.join(SAMPLE_DIR, "chandrayaan2_tmc2.png"),
        "iirs": os.path.join(SAMPLE_DIR, "chandrayaan2_iirs.png")
    }

    cv2.imwrite(paths["basemap"], ref_basemap)
    cv2.imwrite(paths["ohrc"], ohrc_img)
    cv2.imwrite(paths["tmc2"], tmc_warped)
    cv2.imwrite(paths["iirs"], iirs_warped)

    return paths


def load_sensor_suite_ground_truth(sample_dir=SAMPLE_DIR):
    """
    Ground truth per sensor in the pipeline's convention (sensor -> basemap).
    Returns {"ohrc": (H, (h, w)), "tmc2": ..., "iirs": ...} or None.
    """
    path = os.path.join(sample_dir, "sensor_suite_ground_truth.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    shape = tuple(int(x) for x in d["shape"])
    return {k: (np.linalg.inv(d[k]), shape) for k in ("ohrc", "tmc2", "iirs")}
