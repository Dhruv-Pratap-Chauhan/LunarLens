"""
Dense area-based registration — for pairs where sparse features cannot work.

SuperPoint and LightGlue need repeatable *keypoints*. Two frames of the same
ground taken under very different illumination do not have them: a crater that
appears as a shadow-filled crescent in one image appears as a faint albedo ring
in the other, and the detector fires in different places. Measured on
Chandrayaan-2 OHRC at 84.9 S against LROC controlled polar products, the sparse
path rejected 32 runs out of 32 — four crops, two reference types, two reference
resolutions, both matching modes — never exceeding six geometrically consistent
matches (docs/BENCHMARKS.md).

What survives that gap is *area* correlation. The shared signal is the terrain
itself, spread across every pixel rather than concentrated at interest points,
and a normalised correlation window integrates all of it. On the same pairs this
module recovers the transform to single-digit metres.

The stages are:

  1. Scale normalisation. The finer image is resampled to the coarser image's
     ground scale, from sensor GSD when it is known and by search otherwise.

  2. Coarse search. FFT cross-correlation of high-passed images over a set of
     candidate rotations gives a translation and rotation with no initial guess.
     High-passing first is essential: without it the correlation is dominated by
     the illumination gradient, which is exactly the part that disagrees.

  3. Tie-point extraction. A grid of windows in the source is located
     individually in the reference by normalised cross-correlation, seeded by
     the coarse transform, and each peak is refined to sub-pixel by a parabola
     fit. This is the step that turns a dense estimate into correspondences.

  4. The tie-points then go through exactly the same RANSAC, degeneracy
     rejection and reporting as the sparse path, so a dense result is held to
     the same standard and its inlier RMSE means the same thing.

Step 3 matters for more than tidiness. A dense estimator that returned only a
transform would have no residuals, and so no way to tell a good registration
from a confident wrong one. Extracting real correspondences keeps the existing
verification machinery — minimum inlier count, inlier ratio, degeneracy checks,
distribution coverage — in force.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.geometric_verify import (check_distribution_uniformity,
                                  compute_reprojection_errors,
                                  ransac_homography)

# Coarse stage. The angular search is global: a polar strip can run at any
# bearing relative to the basemap's grid north, and Chandrayaan-2 OHRC over the
# south pole sits close to 180 degrees from it. Assuming a small rotation is the
# single easiest way to make this stage silently fail.
COARSE_SCAN_PX = 384          # canvas for the full-circle sweep
COARSE_MAX_PX = 768           # canvas for the refinement sweep
HIGHPASS_SIGMA = 12.0         # illumination is smoother than terrain, in pixels
ROTATION_SCAN_STEP_DEG = 4.0  # step of the full 360 degree sweep
ROTATION_REFINE_DEG = 5.0     # refined either side of the sweep's best angle
ROTATION_REFINE_STEP_DEG = 0.5

# Tie-point stage. The correlation floor is deliberately low: between a single
# grazing-illumination frame and an illumination-averaged mosaic, an individual
# window peaks around 0.2-0.5, nowhere near the 0.8 typical of same-sensor
# imagery. The peak *margin* and RANSAC downstream are what reject bad windows;
# raising this floor instead simply starves the fit.
GRID = 14                     # GRID x GRID candidate windows over the source
WINDOW_PX = 96                # correlation window, source pixels
SEARCH_PAD_PX = 48            # half-width of the search region in the reference
MIN_PEAK_CORR = 0.18          # reject a window whose best match is this weak
MIN_PEAK_MARGIN = 1.15        # best peak must beat the runner-up by this factor
MIN_TIE_POINTS = 20           # below this the dense estimate is not trustworthy

# Acceptance gates specific to the dense path, tighter than the shared ones in
# geometric_verify. A correlation window that has locked onto real ground agrees
# with its neighbours far more closely than a keypoint match does: on correct
# fits, measured inlier ratios are 0.93-1.00 and tie-point RMSE around 1 px. The
# one wrong-but-accepted fit observed while building this (a 127 px error on a
# 333 m/px spectral pair) scored 0.48 and 3.4 px, so both gates catch it. A
# confident wrong transform is worse than a clean rejection, which is why these
# are strict rather than permissive.
MAX_TIE_RMSE_PX = 2.0
MIN_DENSE_INLIER_RATIO = 0.60
# Windows are laid out on a regular grid over the whole overlap, so a correct
# fit keeps inliers spread across it. Inliers collapsing into a corner is the
# signature of a partial lock onto the wrong ground — the one such case seen
# here held 80 inliers at 1.3 px scatter while being 204 px wrong, and occupied
# a quarter of the frame. Scatter and inlier ratio both miss it; coverage does not.
MIN_DENSE_COVERAGE = 0.50

# Refinement schedule: (downsampling, high-pass sigma, search half-width).
# Early passes see coarse terrain over a wide search; later passes sharpen both.
PASSES = ((4, 24.0, 96), (2, 12.0, 32), (1, 8.0, 12))

# Scale search, used only when the ratio is not supplied.
SCALE_CANDIDATES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
MIN_NORMALISED_PX = 160       # smallest usable side after scale normalisation


def _to_gray(img: np.ndarray) -> np.ndarray:
    """Single-channel view of an image that may arrive as RGB or RGBA."""
    a = np.asarray(img)
    if a.ndim == 3:
        a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2GRAY)
    return a


def _to_u8(img: np.ndarray) -> np.ndarray:
    """Any float or integer image to 8-bit, without assuming an input range."""
    a = _to_gray(img)
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        return np.zeros(a.shape, dtype=np.uint8)
    return (((a - lo) / (hi - lo)) * 255.0).astype(np.uint8)


def _highpass(img: np.ndarray, sigma: float = HIGHPASS_SIGMA) -> np.ndarray:
    """Remove the smooth illumination component, keep terrain-scale detail."""
    a = np.asarray(img, dtype=np.float32)
    return a - cv2.GaussianBlur(a, (0, 0), sigma)


def _fft_shift(moving: np.ndarray, fixed: np.ndarray) -> tuple[float, float, float]:
    """
    Cross-correlate two equal-sized arrays.

    Returns (score, dx, dy): the peak-to-sidelobe ratio, and the offset by which
    `moving` must be translated to land on `fixed`, in pixels.

    The score is a PSR — how many standard deviations the peak stands above the
    rest of the correlation surface — not the raw correlation height. Raw height
    is only comparable between surfaces built from the same number of samples,
    so using it to choose between candidate *scales* always picks the smallest
    source: fewer samples means a noisier surface, and the maximum of a noisier
    surface is higher. Measured against its own surface's noise, a genuine peak
    stands out and a spurious one does not, whatever the source size.
    """
    spectrum = np.fft.rfft2(fixed) * np.conj(np.fft.rfft2(moving))
    corr = np.fft.irfft2(spectrum, fixed.shape)
    peak_idx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = peak_idx[0] - (0 if peak_idx[0] < corr.shape[0] // 2 else corr.shape[0])
    dx = peak_idx[1] - (0 if peak_idx[1] < corr.shape[1] // 2 else corr.shape[1])

    # Exclude a neighbourhood of the peak, then measure it against what is left.
    guard = max(4, min(corr.shape) // 50)
    sidelobe = corr.copy()
    r0, r1 = peak_idx[0] - guard, peak_idx[0] + guard + 1
    c0, c1 = peak_idx[1] - guard, peak_idx[1] + guard + 1
    rows = np.arange(r0, r1) % corr.shape[0]
    cols = np.arange(c0, c1) % corr.shape[1]
    sidelobe[np.ix_(rows, cols)] = np.nan
    mean = np.nanmean(sidelobe)
    std = np.nanstd(sidelobe)
    if not np.isfinite(std) or std < 1e-12:
        return 0.0, float(dx), float(dy)
    return float((corr[peak_idx] - mean) / std), float(dx), float(dy)


def _subpixel(corr: np.ndarray, row: int, col: int) -> tuple[float, float]:
    """Parabola fit through a correlation peak and its four neighbours."""
    dx = dy = 0.0
    if 0 < col < corr.shape[1] - 1:
        a, b, c = corr[row, col - 1], corr[row, col], corr[row, col + 1]
        denom = a - 2 * b + c
        if abs(denom) > 1e-9:
            dx = float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))
    if 0 < row < corr.shape[0] - 1:
        a, b, c = corr[row - 1, col], corr[row, col], corr[row + 1, col]
        denom = a - 2 * b + c
        if abs(denom) > 1e-9:
            dy = float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))
    return dx, dy


def _rotation_matrix(angle_deg: float, w: int, h: int) -> np.ndarray:
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    out = np.eye(3, dtype=np.float64)
    out[:2] = m
    return out


class DenseAreaMatcher:
    """
    Area-correlation registration, shaped like the other matchers in the project.

    `match()` returns the same dict structure as ScalePyramidMatcher: a
    `match_result` carrying correspondences in original source and reference
    pixel coordinates, and a `verify_result` from the shared RANSAC path.
    """

    def __init__(self, grid: int = GRID, window_px: int = WINDOW_PX):
        self.grid = grid
        self.window_px = window_px

    # ── coarse stage ─────────────────────────────────────────────────────

    @staticmethod
    def _sweep(src: np.ndarray, ref: np.ndarray, canvas_px: int,
               angles) -> tuple[float, float, float, float, float]:
        """
        Correlate the source against the reference at each candidate rotation.

        Both images are placed on a common canvas at a reduced working size, so
        the FFT cost depends on `canvas_px` rather than on the input resolution.
        Returns (score, dx, dy, angle, canvas_factor) with the shift in canvas
        pixels.
        """
        f = canvas_px / max(ref.shape[0], ref.shape[1])
        ch, cw = int(round(ref.shape[0] * f)), int(round(ref.shape[1] * f))
        ref_c = cv2.resize(_to_u8(ref), (cw, ch), interpolation=cv2.INTER_AREA)
        sh = max(int(round(src.shape[0] * f)), 8)
        sw = max(int(round(src.shape[1] * f)), 8)
        src_c = cv2.resize(_to_u8(src), (sw, sh), interpolation=cv2.INTER_AREA)

        ref_hp = _highpass(ref_c)
        ref_hp -= ref_hp.mean()

        y0, x0 = (ch - sh) // 2, (cw - sw) // 2
        ys, xs = max(y0, 0), max(x0, 0)
        ye, xe = min(y0 + sh, ch), min(x0 + sw, cw)

        # Pixels that actually carry data, as opposed to the source rectangle.
        # Rotating a cropped image leaves black corners, and a step edge that
        # large is a stronger, more coherent signal than the terrain — left in,
        # it captures the correlation peak and biases both the angle and the
        # shift. Erode so the high-pass ringing along the border is excluded too.
        src_valid = (src_c > 0).astype(np.uint8)
        erode = int(max(3, HIGHPASS_SIGMA)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode, erode))

        best = (-np.inf, 0.0, 0.0, 0.0)
        for angle in angles:
            R = _rotation_matrix(float(angle), sw, sh)
            rot = cv2.warpPerspective(src_c, R, (sw, sh))
            rot_valid = cv2.erode(cv2.warpPerspective(src_valid, R, (sw, sh)), kernel)

            # Pad the source into the reference canvas so the FFT sees equal
            # shapes, then normalise it *within its own valid region* so that
            # angles covering different amounts of ground stay comparable.
            pad = np.zeros_like(ref_hp)
            mask = np.zeros_like(ref_hp)
            pad[ys:ye, xs:xe] = _highpass(
                rot[ys - y0:ye - y0, xs - x0:xe - x0].astype(np.float32))
            mask[ys:ye, xs:xe] = rot_valid[ys - y0:ye - y0, xs - x0:xe - x0]
            n_valid = float(mask.sum())
            if n_valid < 64:
                continue
            pad *= mask
            pad -= (pad.sum() / n_valid) * mask
            rms = np.sqrt((pad ** 2).sum() / n_valid)
            if rms < 1e-6:
                continue
            pad /= rms

            score, dx, dy = _fft_shift(pad, ref_hp)
            if score > best[0]:
                best = (score, dx, dy, float(angle))
        return (*best, f)

    def _coarse(self, src: np.ndarray, ref: np.ndarray,
                verbose: bool) -> tuple[np.ndarray, float]:
        """
        Recover rotation and translation with no initial guess, by correlating
        over the full circle of orientations and then refining the winner.

        The sweep runs on a small canvas because it only has to identify the
        right neighbourhood; the refinement runs larger, where half a degree is
        actually resolvable.
        """
        scan = np.arange(0.0, 360.0, ROTATION_SCAN_STEP_DEG)
        score, _, _, angle0, _ = self._sweep(src, ref, COARSE_SCAN_PX, scan)
        refine = np.arange(angle0 - ROTATION_REFINE_DEG,
                           angle0 + ROTATION_REFINE_DEG + 1e-6,
                           ROTATION_REFINE_STEP_DEG)
        score, dx, dy, angle, f = self._sweep(src, ref, COARSE_MAX_PX, refine)

        ch, cw = int(round(ref.shape[0] * f)), int(round(ref.shape[1] * f))
        sh = max(int(round(src.shape[0] * f)), 8)
        sw = max(int(round(src.shape[1] * f)), 8)
        # Compose: rotate about the source centre, centre it on the reference,
        # then apply the recovered shift — all at canvas scale, then rebase.
        T = np.eye(3)
        T[0, 2] = (cw - sw) / 2.0 + dx
        T[1, 2] = (ch - sh) / 2.0 + dy
        H_canvas = T @ _rotation_matrix(angle, sw, sh)
        S = np.diag([1.0 / f, 1.0 / f, 1.0])
        S_inv = np.diag([f, f, 1.0])
        if verbose:
            print(f"  [Dense] coarse: rotation {angle:.1f} deg, shift "
                  f"({dx / f:+.0f}, {dy / f:+.0f}) px, correlation {score:.3f}")
        return S @ H_canvas @ S_inv, score

    # ── tie-point stage ──────────────────────────────────────────────────

    def _tie_points(self, src: np.ndarray, ref: np.ndarray, H: np.ndarray,
                    search_pad: int, down: int, sigma: float,
                    verbose: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Locate a grid of source windows individually in the reference.

        The source is first warped into the reference frame by `H`, and the
        windows are cut from the *warped* image. That matters more than anything
        else here: template correlation cannot see through a rotation, and a
        polar strip can sit at any bearing relative to the basemap — nearly 180
        degrees, for Chandrayaan-2 over the south pole. Cutting templates from
        the unwarped source makes every window fail, quietly and at every
        window size.

        Only the residual offset from `H` is solved for, so the windows remain
        free to disagree with the seed and with each other; that disagreement is
        what lets the RANSAC fit downstream recover rotation and scale rather
        than merely confirming the seed.

        `down` sets the working resolution and `sigma` the high-pass cut-off.
        Between illumination-mismatched images the shared signal lives at coarse
        spatial scales, so early passes run downsampled with a gentle high-pass
        and later passes sharpen both.
        """
        ref_u8 = _to_u8(ref)
        rh, rw = ref_u8.shape[:2]
        dh, dw = max(rh // down, 1), max(rw // down, 1)
        ref_d = cv2.resize(ref_u8, (dw, dh), interpolation=cv2.INTER_AREA)

        # Warp the source into the (downsampled) reference frame.
        D = np.diag([1.0 / down, 1.0 / down, 1.0])
        warped = cv2.warpPerspective(_to_u8(src), D @ H, (dw, dh))
        valid = cv2.warpPerspective(np.ones(src.shape[:2], np.uint8),
                                    D @ H, (dw, dh)) > 0

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

        half = max(self.window_px // (2 * down), 12)
        pad = max(search_pad // down, 4)
        margin = half + pad + 2
        ys, xs = np.where(valid)
        if len(ys) == 0 or (ys.max() - ys.min()) <= 2 * margin \
                or (xs.max() - xs.min()) <= 2 * margin:
            return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

        grid_y = np.linspace(ys.min() + margin, ys.max() - margin, self.grid)
        grid_x = np.linspace(xs.min() + margin, xs.max() - margin, self.grid)

        src_pts, ref_pts, scores = [], [], []
        for cy in grid_y:
            for cx in grid_x:
                y, x = int(round(cy)), int(round(cx))
                if not valid[y - half:y + half, x - half:x + half].all():
                    continue        # window straddles the edge of the source
                patch = _highpass(
                    warped[y - half:y + half, x - half:x + half].astype(np.float32),
                    sigma)
                if patch.std() < 1e-3:
                    continue        # featureless window: shadow or saturated

                r0, r1 = y - half - pad, y + half + pad
                c0, c1 = x - half - pad, x + half + pad
                if r0 < 0 or c0 < 0 or r1 > dh or c1 > dw:
                    continue
                region = _highpass(ref_d[r0:r1, c0:c1].astype(np.float32), sigma)
                if region.std() < 1e-3:
                    continue

                corr = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
                _, peak, _, loc = cv2.minMaxLoc(corr)
                if peak < MIN_PEAK_CORR:
                    continue

                # A sharp, unambiguous peak: suppress its neighbourhood and
                # require it to beat whatever is left. Repetitive terrain
                # (crater chains, dune fields) fails this and is dropped.
                masked = corr.copy()
                r = max(2, pad // 4)
                mc0, mc1 = max(loc[0] - r, 0), min(loc[0] + r + 1, corr.shape[1])
                mr0, mr1 = max(loc[1] - r, 0), min(loc[1] + r + 1, corr.shape[0])
                masked[mr0:mr1, mc0:mc1] = -1.0
                runner_up = float(masked.max())
                if runner_up > 0 and peak < MIN_PEAK_MARGIN * runner_up:
                    continue

                sub_x, sub_y = _subpixel(corr, loc[1], loc[0])
                # Reference position in full-resolution reference pixels.
                rx = (c0 + loc[0] + half + sub_x) * down
                ry = (r0 + loc[1] + half + sub_y) * down
                # The window's own centre, carried back to source pixels.
                p = H_inv @ np.array([x * down, y * down, 1.0])
                if abs(p[2]) < 1e-9:
                    continue
                src_pts.append([p[0] / p[2], p[1] / p[2]])
                ref_pts.append([rx, ry])
                scores.append(peak)

        if verbose:
            print(f"  [Dense] tie-points at 1/{down} scale: {len(src_pts)} of "
                  f"{self.grid ** 2} windows correlated above {MIN_PEAK_CORR:g}")
        return (np.asarray(src_pts, dtype=np.float64).reshape(-1, 2),
                np.asarray(ref_pts, dtype=np.float64).reshape(-1, 2),
                np.asarray(scores, dtype=np.float64))

    # ── scale ────────────────────────────────────────────────────────────

    def _estimate_scale(self, src: np.ndarray, ref: np.ndarray,
                        verbose: bool) -> float:
        """
        Pick the scale ratio whose coarse correlation peak is most significant.

        Candidates run in both directions, since either image may be the finer
        one, and a ratio that would leave fewer than MIN_NORMALISED_PX across
        the normalised image is skipped — below that there is not enough left to
        correlate, and the resulting surface is noise whose maximum looks
        deceptively good.
        """
        candidates = sorted({r for r in SCALE_CANDIDATES} |
                            {1.0 / r for r in SCALE_CANDIDATES})
        best_ratio, best_score = 1.0, -np.inf
        for ratio in candidates:
            src_n = self._resample(src, max(ratio, 1.0))
            ref_n = self._resample(ref, max(1.0 / ratio, 1.0))
            if min(*src_n.shape[:2], *ref_n.shape[:2]) < MIN_NORMALISED_PX:
                continue
            _, score = self._coarse(src_n, ref_n, verbose=False)
            if score > best_score:
                best_ratio, best_score = ratio, score
        if verbose:
            print(f"  [Dense] scale ratio by correlation search: {best_ratio:.2f}x "
                  f"(peak-to-sidelobe {best_score:.1f})")
        return best_ratio

    @staticmethod
    def _resample(img: np.ndarray, factor: float) -> np.ndarray:
        if factor <= 1.0 + 1e-6:
            return img
        h = max(int(round(img.shape[0] / factor)), 1)
        w = max(int(round(img.shape[1] / factor)), 1)
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    # ── entry point ──────────────────────────────────────────────────────

    def match(self, source: np.ndarray, reference: np.ndarray,
              scale_ratio: float | None = None,
              ransac_threshold: float | None = None,
              verbose: bool = True) -> dict:
        """
        Register `source` onto `reference` by area correlation.

        Args:
            scale_ratio: (source GSD / reference GSD) when known — values above
                1 mean the source is finer and will be shrunk. Recovered by
                correlation search when None.

        Returns a dict shaped like ScalePyramidMatcher.match().
        """
        stages = []
        source = _to_gray(source)
        reference = _to_gray(reference)
        if verbose:
            print("  [Dense] area-correlation registration "
                  "(sparse features unavailable or insufficient)")

        if scale_ratio is None:
            scale_ratio = self._estimate_scale(source, reference, verbose)
        scale_ratio = float(max(scale_ratio, 1e-6))

        # Bring both onto a common ground scale by shrinking whichever image is
        # finer. The coarse stage searches rotation and translation only, so any
        # scale left here is a gap it cannot close — and a reference finer than
        # the source is just as common as the other way round.
        src_n = self._resample(source, max(scale_ratio, 1.0))
        ref_n = self._resample(reference, max(1.0 / scale_ratio, 1.0))
        f_src = source.shape[1] / src_n.shape[1]
        f_ref = reference.shape[1] / ref_n.shape[1]
        stages.append({"stage": "scale normalisation", "ratio": scale_ratio,
                       "source_px": list(src_n.shape[::-1]),
                       "reference_px": list(ref_n.shape[::-1])})
        if verbose and (f_src > 1.01 or f_ref > 1.01):
            print(f"  [Dense] normalised: source /{f_src:.2f} -> "
                  f"{src_n.shape[1]}x{src_n.shape[0]}, reference /{f_ref:.2f} -> "
                  f"{ref_n.shape[1]}x{ref_n.shape[0]}")

        H_coarse, coarse_score = self._coarse(src_n, ref_n, verbose)
        stages.append({"stage": "coarse correlation", "score": round(coarse_score, 4)})

        # Coarse-to-fine in resolution as well as search radius. Each pass
        # re-seeds from the homography the previous one produced, so the search
        # region shrinks as the estimate improves and fewer wrong peaks can get
        # in. A pass that fails to improve on its predecessor is discarded
        # rather than accepted, so refinement can never make the result worse.
        H_best, src_pts, ref_pts, scores, rr = H_coarse, None, None, None, None
        for pass_idx, (down, sigma, pad) in enumerate(PASSES, start=1):
            s_pts, r_pts, sc = self._tie_points(src_n, ref_n, H_best,
                                                pad, down, sigma, verbose)
            if len(s_pts) < MIN_TIE_POINTS:
                stages.append({"stage": f"pass {pass_idx} (1/{down} scale)",
                               "count": int(len(s_pts)), "accepted": False})
                continue
            result = ransac_homography(s_pts, r_pts, threshold=ransac_threshold,
                                       src_shape=src_n.shape,
                                       ref_shape=ref_n.shape)
            accepted = result["homography"] is not None
            stages.append({"stage": f"pass {pass_idx} (1/{down} scale)",
                           "count": int(len(s_pts)),
                           "inliers": result["num_inliers"],
                           "accepted": accepted})
            if not accepted:
                if rr is None:
                    src_pts, ref_pts, scores, rr = s_pts, r_pts, sc, result
                continue
            H_best = result["homography"]
            src_pts, ref_pts, scores, rr = s_pts, r_pts, sc, result

        n = 0 if src_pts is None else len(src_pts)
        # Rebase correspondences from the scale-normalised images back to the
        # caller's pixels, so everything downstream sees original coordinates.
        S_src = np.diag([f_src, f_src, 1.0])
        S_ref = np.diag([f_ref, f_ref, 1.0])
        src_orig = (src_pts * f_src) if n else np.empty((0, 2))
        ref_orig = (ref_pts * f_ref) if n else np.empty((0, 2))
        match_result = {
            "source_keypoints": src_orig,
            "reference_keypoints": ref_orig,
            "confidence": scores if n else np.empty(0),
            "num_matches": n,
            "source_all_keypoints": src_orig,
            "reference_all_keypoints": ref_orig,
            "source_total_keypoints": n,
            "reference_total_keypoints": n,
            "estimator": "dense area correlation",
        }

        # Dense-specific gates. RANSAC has already accepted the fit on the
        # shared criteria; these ask the stricter question appropriate to
        # correlation windows, which agree tightly when the transform is right.
        gate_reason = None
        if rr is not None and rr.get("homography") is not None:
            errs = compute_reprojection_errors(src_pts[rr["inlier_mask"]],
                                               ref_pts[rr["inlier_mask"]],
                                               rr["homography"])
            tie_rmse = float(np.sqrt(np.mean(errs ** 2))) if len(errs) else float("inf")
            cov = check_distribution_uniformity(
                src_pts[rr["inlier_mask"]], src_n.shape)["coverage"]
            if cov < MIN_DENSE_COVERAGE:
                gate_reason = (f"verified windows cover only {cov * 100:.0f}% of the "
                               f"frame (minimum {MIN_DENSE_COVERAGE * 100:.0f}%) — "
                               f"a lock this clustered is not a registration")
            elif rr["inlier_ratio"] < MIN_DENSE_INLIER_RATIO:
                gate_reason = (f"only {rr['inlier_ratio'] * 100:.0f}% of correlation "
                               f"windows agreed on one transform (minimum "
                               f"{MIN_DENSE_INLIER_RATIO * 100:.0f}% for area matching)")
            elif tie_rmse > MAX_TIE_RMSE_PX:
                gate_reason = (f"correlation windows scatter {tie_rmse:.2f} px about "
                               f"the fitted transform (maximum {MAX_TIE_RMSE_PX:g} px "
                               f"for area matching)")
            if gate_reason is not None:
                if verbose:
                    print(f"  [Dense] rejecting: {gate_reason}")
                rr = dict(rr, homography=None, rejection_reason=gate_reason)

        if rr is None or rr.get("homography") is None:
            reason = ((rr or {}).get("rejection_reason")
                      or f"only {n} correlation windows locked on "
                         f"(minimum {MIN_TIE_POINTS}) — the pair has too little "
                         f"shared structure for area matching")
            return {
                "final_homography": None,
                "scale_ratio_used": scale_ratio,
                "coarse_score": coarse_score,
                "stages": stages,
                "match_result": match_result,
                "verify_result": {
                    "homography": None, "num_inliers": 0, "num_total": n,
                    "inlier_ratio": 0.0, "inlier_mask": np.zeros(n, dtype=bool),
                    "inlier_src_pts": np.array([]), "inlier_ref_pts": np.array([]),
                    "reprojection_errors": np.array([]),
                    "mean_reproj_error": float("inf"),
                    "rejection_reason": reason,
                    "distribution": {"is_uniform": False, "coverage": 0.0},
                },
            }

        # H_best maps normalised-source pixels to normalised-reference pixels;
        # express it between the caller's own two images instead.
        H_orig = S_ref @ H_best @ np.linalg.inv(S_src)
        mask = rr["inlier_mask"]
        in_src = src_orig[mask]
        in_ref = ref_orig[mask]
        errors = compute_reprojection_errors(in_src, in_ref, H_orig)
        distribution = (check_distribution_uniformity(in_src, source.shape)
                        if len(in_src) else {"is_uniform": False, "coverage": 0.0})
        if verbose:
            rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else float("inf")
            print(f"  [Dense] {rr['num_inliers']} inliers "
                  f"({rr['inlier_ratio'] * 100:.1f}%), tie-point RMSE {rmse:.3f} px")

        return {
            "final_homography": H_orig,
            "scale_ratio_used": scale_ratio,
            "coarse_score": coarse_score,
            "stages": stages,
            "match_result": match_result,
            "verify_result": {
                **rr,
                "homography": H_orig,
                "inlier_src_pts": in_src,
                "inlier_ref_pts": in_ref,
                "reprojection_errors": errors,
                "mean_reproj_error": float(errors.mean()) if len(errors) else float("inf"),
                "distribution": distribution,
            },
        }
