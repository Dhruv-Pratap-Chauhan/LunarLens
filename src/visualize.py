"""
Visualization — Plot matches, tie-point distributions, before/after comparisons, and confidence heatmaps.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def draw_matches_side_by_side(
    src_img: np.ndarray,
    ref_img: np.ndarray,
    src_kpts: np.ndarray,
    ref_kpts: np.ndarray,
    inlier_mask: np.ndarray = None,
    max_draw: int = 150,
    save_path: str = None
) -> np.ndarray:
    """
    Draw matching lines between source and reference images side by side.
    Inliers in bright green, outliers in red.
    """
    def to_u8_rgb(img):
        if img.dtype == np.float32 or img.dtype == np.float64:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return img.copy()

    img0 = to_u8_rgb(src_img)
    img1 = to_u8_rgb(ref_img)

    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]

    # Canvas height & width
    H = max(h0, h1)
    W = w0 + w1
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:] = img1

    # Handle 0 matches gracefully
    if len(src_kpts) == 0:
        cv2.putText(canvas, "No matches found", (W // 2 - 120, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        return canvas

    if inlier_mask is None:
        inlier_mask = np.ones(len(src_kpts), dtype=bool)

    # Subsample if too many matches
    indices = np.arange(len(src_kpts))
    if len(indices) > max_draw:
        # Prioritize inliers
        inlier_idx = indices[inlier_mask]
        outlier_idx = indices[~inlier_mask]
        
        n_inliers = min(len(inlier_idx), int(max_draw * 0.8))
        n_outliers = min(len(outlier_idx), max_draw - n_inliers)
        
        sel_in = np.random.choice(inlier_idx, n_inliers, replace=False) if len(inlier_idx) > 0 else []
        sel_out = np.random.choice(outlier_idx, n_outliers, replace=False) if len(outlier_idx) > 0 else []
        indices = np.concatenate([sel_in, sel_out]).astype(int)

    for idx in indices:
        pt0 = (int(round(src_kpts[idx][0])), int(round(src_kpts[idx][1])))
        pt1 = (int(round(ref_kpts[idx][0])) + w0, int(round(ref_kpts[idx][1])))
        
        is_inlier = inlier_mask[idx]
        color = (0, 255, 128) if is_inlier else (0, 64, 255) # BGR: Green vs Red
        cv2.circle(canvas, pt0, 3, color, -1)
        cv2.circle(canvas, pt1, 3, color, -1)
        cv2.line(canvas, pt0, pt1, color, 1, cv2.LINE_AA)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    return canvas


def plot_registration_dashboard(
    source: np.ndarray,
    reference: np.ndarray,
    warped_source: np.ndarray,
    blend: np.ndarray,
    matches_img: np.ndarray,
    report: dict,
    save_path: str = None
):
    """
    Generate an all-in-one visual summary figure for hackathon presentation.
    """
    fig = plt.figure(figsize=(18, 10), facecolor="#040721")
    plt.rcParams["text.color"] = "#FFFFFF"
    plt.rcParams["axes.labelcolor"] = "#B8C5D6"
    plt.rcParams["xtick.color"] = "#B8C5D6"
    plt.rcParams["ytick.color"] = "#B8C5D6"

    # Title
    fig.suptitle(
        "Chandrayaan-2 Multi-Modal Lunar Image Registration Pipeline\n"
        f"RMSE: {report['rmse']:.3f} px | Inlier Ratio: {report['inlier_ratio']*100:.1f}% | Inlier Count: {report['inlier_match_count']}",
        fontsize=16,
        color="#00FFB3",
        fontweight="bold",
        y=0.98
    )

    # 1. Source (Moving)
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title("1. Source Image (Moving)", color="#FF6B00", fontsize=12, fontweight="bold")
    ax1.imshow(source, cmap="gray" if len(source.shape) == 2 else None)
    ax1.axis("off")

    # 2. Reference (Fixed)
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title("2. Reference Image (Fixed)", color="#00C8FF", fontsize=12, fontweight="bold")
    ax2.imshow(reference, cmap="gray" if len(reference.shape) == 2 else None)
    ax2.axis("off")

    # 3. Feature Matches
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title("3. LightGlue Correspondences (Green: Inliers)", color="#00FFB3", fontsize=12, fontweight="bold")
    ax3.imshow(matches_img)
    ax3.axis("off")

    # 4. Warped / Registered
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.set_title("4. Warped Aligned Source", color="#FFD700", fontsize=12, fontweight="bold")
    ax4.imshow(warped_source, cmap="gray" if len(warped_source.shape) == 2 else None)
    ax4.axis("off")

    # 5. Composite Overlay
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.set_title("5. Co-Registered Composite Overlay", color="#00FFB3", fontsize=12, fontweight="bold")
    ax5.imshow(blend)
    ax5.axis("off")

    # 6. Quantitative Metrics Card
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.set_facecolor("#08103E")
    ax6.axis("off")
    
    metrics_text = (
        f"[EVALUATION METRICS]\n"
        f"-----------------------------\n"
        f"- RMSE Accuracy:      {report['rmse']:.4f} px\n"
        f"- Sub-Pixel Status:   {'[ACHIEVED (<0.5px)]' if report['sub_pixel_achieved'] else '[ACCEPTABLE]'}\n"
        f"- Inlier Match Count: {report['inlier_match_count']}\n"
        f"- Total Matches:      {report['total_matches']}\n"
        f"- Inlier Ratio:       {report['inlier_ratio']*100:.1f}%\n"
        f"- Median Reproj Err:  {report['median_error']:.4f} px\n"
        f"- Grid Uniformity:    {'[Uniform]' if report['distribution_uniform'] else '[Clustered]'}\n"
        f"- Surface Coverage:   {report['distribution_coverage']*100:.1f}%\n"
        f"-----------------------------\n"
        f"Engine: SuperPoint + LightGlue + RANSAC\n"
        f"Target: Chandrayaan-2 OHRC / TMC / IIRS"
    )
    ax6.text(
        0.08, 0.5, metrics_text,
        fontsize=11,
        family="monospace",
        color="#FFFFFF",
        verticalalignment="center"
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=180, facecolor=fig.get_facecolor(), edgecolor="none")
        print(f"  ✓ Saved dashboard visualization to {save_path}")

    plt.close()
