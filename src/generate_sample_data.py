"""
Generate realistic synthetic lunar test pairs for immediate testing.
Simulates:
1. Lunar craters, regolith texture, boulder fields
2. Illumination variation (sun angle change with cast shadows)
3. Geometric viewpoint transformations (rotation, scaling, perspective warp)
4. Sensor noise & resolution differences (OHRC vs TMC-2 scale gap)
"""

import os
import cv2
import numpy as np
from src.config import SAMPLE_DIR


def generate_lunar_surface(width=800, height=800, seed=42) -> np.ndarray:
    """Procedurally generate a detailed lunar surface with craters and regolith."""
    np.random.seed(seed)
    # Base regolith texture (Perlin-like smooth noise)
    noise1 = cv2.resize(np.random.normal(120, 20, (50, 50)), (width, height), interpolation=cv2.INTER_CUBIC)
    noise2 = cv2.resize(np.random.normal(0, 10, (200, 200)), (width, height), interpolation=cv2.INTER_CUBIC)
    surface = noise1 + noise2

    # Add craters of various sizes
    num_craters = 60
    for _ in range(num_craters):
        cx = np.random.randint(50, width - 50)
        cy = np.random.randint(50, height - 50)
        radius = int(np.random.exponential(scale=25)) + 8
        if radius > 120:
            radius = 120

        # Draw crater bowl (dark) and raised rim (bright)
        y, x = np.ogrid[:height, :width]
        dist_from_center = np.sqrt((x - cx)**2 + (y - cy)**2)
        
        # Depression
        mask_inner = dist_from_center <= radius
        surface[mask_inner] -= 45 * (1 - (dist_from_center[mask_inner] / radius)**2)

        # Rim
        mask_rim = (dist_from_center >= radius - 3) & (dist_from_center <= radius + 6)
        surface[mask_rim] += 30

    # Fine gravel/boulders
    boulders = np.random.choice([0, 40], size=(height, width), p=[0.997, 0.003])
    surface += boulders

    return np.clip(surface, 0, 255).astype(np.uint8)


def create_lunar_test_pair(
    save_dir: str = SAMPLE_DIR,
    rotation_deg: float = 18.5,
    scale_factor: float = 0.88,
    tx: float = 35.0,
    ty: float = -20.0,
    sun_azimuth_shift: float = 45.0
) -> tuple[str, str]:
    """
    Generate a paired Moving (Source) and Fixed (Reference) lunar image pair.
    Applies known perspective warp + illumination shift.
    """
    os.makedirs(save_dir, exist_ok=True)
    # Distinct filenames so this control pair never collides with a
    # "lunar_reference_basemap.png" from a *different* surface (seed 42), so
    # sharing that name orphaned this pair's source image.
    ref_path = os.path.join(save_dir, "lunar_demo_reference.png")
    src_path = os.path.join(save_dir, "lunar_demo_source.png")

    # Generate base lunar terrain
    ref_img = generate_lunar_surface(width=800, height=800, seed=101)

    # 1. Simulate Illumination / Sun-Angle Variation on moving image
    # Shifting directional lighting gradient
    h, w = ref_img.shape
    y, x = np.mgrid[:h, :w]
    angle_rad = np.radians(sun_azimuth_shift)
    lighting_gradient = (np.cos(angle_rad) * (x - w/2) + np.sin(angle_rad) * (y - h/2)) / (w * 0.8)
    moving_base = np.clip(ref_img.astype(np.float32) * (1.0 + 0.35 * lighting_gradient) - 15, 0, 255).astype(np.uint8)

    # 2. Geometric Transformation (Rotation + Scaling + Translation + slight perspective)
    center = (w / 2, h / 2)
    M_affine = cv2.getRotationMatrix2D(center, rotation_deg, scale_factor)
    M_affine[0, 2] += tx
    M_affine[1, 2] += ty

    # Convert to 3x3 perspective matrix and add small projective tilt
    H_true = np.eye(3, dtype=np.float64)
    H_true[:2, :] = M_affine
    H_true[2, 0] = 0.0001
    H_true[2, 1] = 0.00008

    # Apply warp to create moving source
    src_img = cv2.warpPerspective(moving_base, H_true, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Save to disk, plus the exact warp so the UI can report error vs ground truth.
    # cv2.warpPerspective semantics: H_true maps reference coords -> source coords.
    cv2.imwrite(ref_path, ref_img)
    cv2.imwrite(src_path, src_img)
    np.savez(os.path.join(save_dir, "lunar_demo_ground_truth.npz"),
             H_true=H_true, shape=np.array([h, w]))

    print(f"  ✓ Generated Reference: {ref_path}")
    print(f"  ✓ Generated Source (Rotated {rotation_deg}°, Scale {scale_factor}, Sun Shift {sun_azimuth_shift}°): {src_path}")

    return src_path, ref_path


def load_demo_ground_truth(save_dir: str = SAMPLE_DIR):
    """
    Ground truth for the generated demo pair, in the pipeline's convention
    (source -> reference). Returns (H_src_to_ref, (h, w)) or None.
    """
    path = os.path.join(save_dir, "lunar_demo_ground_truth.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return np.linalg.inv(d["H_true"]), tuple(int(x) for x in d["shape"])


if __name__ == "__main__":
    create_lunar_test_pair()
