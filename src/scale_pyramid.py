"""
Scale-bridging matcher — registration across large resolution gaps.

The problem
-----------
Chandrayaan-2 carries sensors whose ground sample distances differ by orders of
magnitude: OHRC 0.25 m, TMC-2 5 m, IIRS 80 m. That is 20x between OHRC and
TMC-2, 16x between TMC-2 and IIRS, and 320x end to end.

Why the earlier hierarchical matcher did not help here: it resized *both*
images to 256, then 512, then 1024 pixels. Scaling both by the same factor
leaves the ratio between them unchanged, so a 20x gap is still a 20x gap at
every level. That ladder buys progressive refinement and tolerance to large
misalignment — both useful — but it does not bridge scale.

What actually bridges scale
---------------------------
Two images can only be matched where they share spatial frequencies. A feature
0.5 m across exists in an OHRC frame and simply does not exist in an IIRS
pixel that averages 80 m of ground. The only way to compare them is to bring
both to a common ground sample distance, which means downsampling the finer
image until its content band overlaps the coarser one's.

So this module:

  1. Determines the scale ratio between the pair — from sensor metadata when
     available, otherwise by searching candidate ratios in log space and
     keeping whichever yields the most geometrically consistent matches. The
     search is cheap because candidates are evaluated on small images.
  2. Resamples the finer image to the coarser image's ground scale, so the
     matcher never sees more than a ~1:1 content gap.
  3. Refines with progressive pre-warped passes, each facing only a small
     residual, and composes every transform back into original coordinates.

Physical limits, worth stating plainly
--------------------------------------
Downsampling costs pixels. A 1024 px source reduced 20x is 51 px, which is
below what a keypoint detector can work with. The usable ratio is therefore
bounded by the source's own size, roughly

    max_ratio ~ min(source_width, source_height) / MIN_NORMALISED_PX

which is why a long OHRC strip registers where a small OHRC frame cannot: at
0.25 m/px a 1024 px frame covers 256 m, and at IIRS's 80 m/px that is 3x3
pixels — nothing left to match. This is an information limit, not an algorithm
limit, and no amount of engineering removes it.

The consequence for a three-sensor stack is that OHRC should be registered to
IIRS *through* TMC-2 (20x then 16x) rather than directly (320x), composing the
two transforms. Each link stays inside the tractable range.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.geometric_verify import (
    ransac_homography, compute_reprojection_errors, check_distribution_uniformity,
)

# A normalised image smaller than this yields too few keypoints to verify.
MIN_NORMALISED_PX = 160
# Working size for the coarse localisation pass.
COARSE_MAX_PX = 640
# If matching at 1:1 already yields this many inliers, the pair is near the same
# ground scale and the search is skipped — it costs a dozen matcher passes and,
# on an already-good pair, can only pick a worse ratio from coarse-stage noise.
CONFIDENT_INLIERS = 40
# A non-unity ratio must beat the 1:1 baseline by this factor to be preferred.
# Without it, coarse-stage noise at a wrong scale occasionally outscores the
# correct answer and the whole registration is thrown off.
SCALE_MARGIN = 1.3
# Candidate ratios for metadata-free search — roughly one per octave, plus the
# half-octave steps that matter for the Chandrayaan-2 sensor pairs (20x, 16x).
DEFAULT_SCALE_CANDIDATES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                            16.0, 20.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0)


def scale_matrix(s: float) -> np.ndarray:
    """3x3 matrix scaling image coordinates by `s` about the origin."""
    return np.array([[s, 0.0, 0.0],
                     [0.0, s, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _resample(img: np.ndarray, factor: float) -> tuple[np.ndarray, float]:
    """
    Resample by `factor` (>1 shrinks). Returns (image, applied_factor).

    INTER_AREA is used when shrinking: it averages over the source footprint,
    which is what physically corresponds to a coarser sensor integrating over a
    larger ground area. Nearest or bilinear would alias instead.
    """
    if factor <= 1.0 + 1e-9:
        return img, 1.0
    h, w = img.shape[:2]
    new_w, new_h = max(1, int(round(w / factor))), max(1, int(round(h / factor)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), factor


def _cap(img: np.ndarray, max_px: int) -> tuple[np.ndarray, float]:
    """Shrink so the longest side is at most max_px. Returns (image, factor)."""
    h, w = img.shape[:2]
    if max(h, w) <= max_px:
        return img, 1.0
    return _resample(img, max(h, w) / max_px)


def usable_scale_ratio(source_shape, ratio: float) -> bool:
    """Whether downsampling the source by `ratio` leaves enough pixels to match."""
    h, w = source_shape[:2]
    return min(h, w) / max(ratio, 1.0) >= MIN_NORMALISED_PX


def max_usable_ratio(source_shape) -> float:
    h, w = source_shape[:2]
    return min(h, w) / float(MIN_NORMALISED_PX)


class ScalePyramidMatcher:
    """
    Registers a pair whose ground scales differ, by normalising scale first and
    refining afterwards.

    `scale_ratio` is defined as (reference GSD) / (source GSD):
        ratio > 1  ->  the source is finer and gets downsampled
        ratio < 1  ->  the reference is finer and gets downsampled
        ratio == 1 ->  equal ground scale, no normalisation needed
    """

    def __init__(self, matcher):
        self.matcher = matcher

    # ── keypoint bookkeeping ────────────────────────────────────────────
    @staticmethod
    def _apply_h(pts, H):
        if pts is None or len(pts) == 0:
            return pts
        p = np.hstack([pts, np.ones((len(pts), 1))])
        proj = (H @ p.T).T
        return proj[:, :2] / proj[:, 2:3]

    def _match_pair(self, src, ref, ransac_threshold):
        """One matching + RANSAC pass. Returns (match, ransac, rmse)."""
        match = self.matcher.match(src, ref)
        if match["num_matches"] < 10:
            return match, None, float("inf")
        rr = ransac_homography(
            match["source_keypoints"], match["reference_keypoints"],
            threshold=ransac_threshold, src_shape=src.shape, ref_shape=ref.shape,
        )
        if rr["homography"] is None:
            return match, rr, float("inf")
        err = compute_reprojection_errors(rr["inlier_src_pts"], rr["inlier_ref_pts"],
                                          rr["homography"])
        rmse = float(np.sqrt(np.mean(err ** 2))) if len(err) else float("inf")
        return match, rr, rmse

    # ── scale estimation ────────────────────────────────────────────────
    def _score_ratio(self, source, reference, r, ransac_threshold):
        """Coarse-match at candidate ratio `r`; return (inliers, rmse)."""
        if not usable_scale_ratio(source.shape, r):
            return 0, float("inf")
        src_n, _ = _resample(source, r)
        src_c, _ = _cap(src_n, COARSE_MAX_PX)
        ref_c, _ = _cap(reference, COARSE_MAX_PX)
        try:
            _, rr, rmse = self._match_pair(src_c, ref_c, ransac_threshold)
        except Exception:  # noqa: BLE001 — a bad candidate must not abort the search
            return 0, float("inf")
        inliers = rr["num_inliers"] if rr and rr["homography"] is not None else 0
        return int(inliers), rmse

    def estimate_scale_ratio(self, source, reference, candidates=None,
                             ransac_threshold=None, verbose=False):
        """
        Recover the scale ratio without metadata.

        Unity is evaluated first and acts as the baseline. If it already matches
        confidently the search stops there — most pairs are near the same ground
        scale, and searching an already-good pair costs a dozen matcher passes
        while risking a worse answer drawn from coarse-stage noise.

        Otherwise every candidate is scored, and a non-unity ratio is adopted
        only if it beats the baseline by SCALE_MARGIN. A wrong ratio leaves the
        two images with non-overlapping content bands and scores poorly, so the
        signal is strong when a real gap exists.

        Returns (best_ratio, trials).
        """
        candidates = candidates or DEFAULT_SCALE_CANDIDATES

        base_inliers, base_rmse = self._score_ratio(source, reference, 1.0, ransac_threshold)
        trials = [{"ratio": 1.0, "inliers": base_inliers,
                   "rmse": float(base_rmse) if np.isfinite(base_rmse) else None,
                   "baseline": True}]
        if verbose:
            print(f"      scale   1.0x -> {base_inliers:4d} inliers (baseline)")

        if base_inliers >= CONFIDENT_INLIERS:
            if verbose:
                print("      confident at 1:1 — skipping scale search")
            return 1.0, trials

        best, best_score = 1.0, base_inliers * SCALE_MARGIN
        for r in candidates:
            if abs(r - 1.0) < 1e-9:
                continue
            inliers, rmse = self._score_ratio(source, reference, r, ransac_threshold)
            trials.append({"ratio": r, "inliers": inliers,
                           "rmse": float(rmse) if np.isfinite(rmse) else None})
            if verbose:
                print(f"      scale {r:6.1f}x -> {inliers:4d} inliers")
            if inliers > best_score:
                best_score, best = inliers, r

        return best, trials

    # ── main entry point ────────────────────────────────────────────────
    def match(self, source, reference, scale_ratio=None,
              ransac_threshold=None, refine_levels=2, verbose=True):
        """
        Register `source` onto `reference` across a scale gap.

        Args:
            scale_ratio: (reference GSD / source GSD) when known from sensor
                metadata. `None` triggers the search described above.
            refine_levels: pre-warped refinement passes after normalisation.

        Returns a dict shaped like the other matchers, plus scale diagnostics.
        """
        stages, trials = [], []

        # 1. Determine the ratio.
        if scale_ratio is None:
            if verbose:
                print("  [Scale] searching for scale ratio...")
            scale_ratio, trials = self.estimate_scale_ratio(
                source, reference, ransac_threshold=ransac_threshold, verbose=verbose)
            if verbose:
                print(f"  [Scale] best ratio: {scale_ratio:.2f}x")
        scale_ratio = float(scale_ratio)

        # 2. Normalise to a common ground scale by shrinking the finer image.
        src_factor = max(scale_ratio, 1.0)
        ref_factor = max(1.0 / scale_ratio, 1.0) if scale_ratio > 0 else 1.0

        capped_ratio = min(src_factor, max_usable_ratio(source.shape))
        if capped_ratio < src_factor and verbose:
            print(f"  [Scale] ratio {src_factor:.1f}x exceeds what this source can "
                  f"support ({max_usable_ratio(source.shape):.1f}x) — clamping.")
        src_factor = capped_ratio

        src_n, f_s = _resample(source, src_factor)
        ref_n, f_r = _resample(reference, ref_factor)
        if verbose:
            print(f"  [Scale] normalised: source {source.shape[1]}x{source.shape[0]} "
                  f"-> {src_n.shape[1]}x{src_n.shape[0]} (/{f_s:.1f}), "
                  f"reference {reference.shape[1]}x{reference.shape[0]} "
                  f"-> {ref_n.shape[1]}x{ref_n.shape[0]} (/{f_r:.1f})")

        # Maps original coordinates into the normalised frames.
        S_src = scale_matrix(1.0 / f_s)
        S_ref = scale_matrix(1.0 / f_r)

        # 3. Coarse localisation at the common scale.
        #
        # Try progressively coarser working sizes. A large initial misalignment
        # (tens of degrees of rotation, a big shift) is easier to capture when
        # both images are small: the residual shrinks with the pixel grid, so a
        # pair that finds nothing at 640 px often locks immediately at 256.
        match_c = rr_c = None
        rmse_c = float("inf")
        C_src = C_ref = None
        for coarse_px in (COARSE_MAX_PX, COARSE_MAX_PX // 2, COARSE_MAX_PX // 4):
            if min(src_n.shape[:2]) < 2 or coarse_px < 96:
                break
            src_c, c_s = _cap(src_n, coarse_px)
            ref_c, c_r = _cap(ref_n, coarse_px)
            m_try, rr_try, rmse_try = self._match_pair(src_c, ref_c, ransac_threshold)
            if match_c is None:
                match_c, C_src, C_ref = m_try, (scale_matrix(1.0 / c_s) @ S_src), \
                                        (scale_matrix(1.0 / c_r) @ S_ref)
            if rr_try is not None and rr_try["homography"] is not None:
                match_c, rr_c, rmse_c = m_try, rr_try, rmse_try
                C_src = scale_matrix(1.0 / c_s) @ S_src
                C_ref = scale_matrix(1.0 / c_r) @ S_ref
                if verbose and coarse_px != COARSE_MAX_PX:
                    print(f"  [Scale] coarse pass succeeded at {coarse_px}px")
                break

        if rr_c is None or rr_c["homography"] is None:
            if verbose:
                print("  [Scale] coarse pass found no valid transform.")
            n = match_c["num_matches"]
            return {
                "final_homography": None,
                "scale_ratio_used": scale_ratio,
                "scale_search": trials,
                "stages": stages,
                "match_result": {
                    **match_c,
                    "source_keypoints": self._apply_h(match_c["source_keypoints"],
                                                      np.linalg.inv(C_src)),
                    "reference_keypoints": self._apply_h(match_c["reference_keypoints"],
                                                         np.linalg.inv(C_ref)),
                },
                "verify_result": {
                    "homography": None, "num_inliers": 0, "num_total": n,
                    "inlier_ratio": 0.0, "inlier_mask": np.zeros(n, dtype=bool),
                    "inlier_src_pts": np.array([]), "inlier_ref_pts": np.array([]),
                    "reprojection_errors": np.array([]),
                    "mean_reproj_error": float("inf"),
                    "rejection_reason": (rr_c or {}).get("rejection_reason")
                                        or "no transform survived the coarse scale-normalised pass",
                    "distribution": {"is_uniform": False, "coverage": 0.0},
                },
            }

        # Compose into original coordinates: original source -> original reference.
        H_orig = np.linalg.inv(C_ref) @ rr_c["homography"] @ C_src
        stages.append({"name": "Scale-normalised", "resolution": f"{src_c.shape[1]}px",
                       "num_matches": match_c["num_matches"],
                       "num_inliers": rr_c["num_inliers"], "rmse": rmse_c,
                       "scale_ratio": scale_ratio})
        if verbose:
            print(f"    ✓ coarse: {rr_c['num_inliers']} inliers, RMSE={rmse_c:.3f}px")

        best = (match_c, rr_c, np.linalg.inv(C_src), np.linalg.inv(C_ref))

        # 4. Refinement. Each pass works at a larger size on the scale-normalised
        #    pair, pre-warping the source by the current estimate so only a small
        #    residual remains to be found.
        size = COARSE_MAX_PX
        for level in range(refine_levels):
            size = min(size * 2, max(ref_n.shape[:2]))
            src_l, l_s = _cap(src_n, size)
            ref_l, l_r = _cap(ref_n, size)
            L_src = scale_matrix(1.0 / l_s) @ S_src
            L_ref = scale_matrix(1.0 / l_r) @ S_ref

            H_level = L_ref @ H_orig @ np.linalg.inv(L_src)
            hh, ww = ref_l.shape[:2]
            warped = cv2.warpPerspective(src_l, H_level, (ww, hh))

            match_l, rr_l, rmse_l = self._match_pair(warped, ref_l, ransac_threshold)
            if rr_l is None or rr_l["homography"] is None:
                if verbose:
                    print(f"    · refine {level + 1}: no improvement, keeping previous")
                continue

            H_combined = rr_l["homography"] @ H_level
            H_orig = np.linalg.inv(L_ref) @ H_combined @ L_src
            best = (match_l, rr_l, np.linalg.inv(H_level @ L_src), np.linalg.inv(L_ref))
            stages.append({"name": f"Refine {level + 1}", "resolution": f"{ref_l.shape[1]}px",
                           "num_matches": match_l["num_matches"],
                           "num_inliers": rr_l["num_inliers"], "rmse": rmse_l})
            if verbose:
                print(f"    ✓ refine {level + 1}: {rr_l['num_inliers']} inliers, "
                      f"RMSE={rmse_l:.3f}px")

        # 5. Independent verification pass.
        #
        # Refinement pre-warps the source by the current estimate, so by the last
        # stage the two images are nearly identical and SuperPoint detects
        # keypoints at coinciding positions. The residual RANSAC then fits is not
        # an independent measurement of the final transform — it is self-
        # consistent with it by construction, and collapses toward zero as the
        # pre-warp improves. Reporting it as reprojection error overstates
        # accuracy badly: on one pair it read 5e-05 px while the transform was
        # genuinely 0.4 px from truth.
        #
        # So correspondences are taken once more from the *un-pre-warped* pair
        # and the final transform is scored against those. One extra matcher
        # pass, and the number means what a reader assumes it means.
        verify_src, v_s = _cap(src_n, min(1024, max(src_n.shape[:2])))
        verify_ref, v_r = _cap(ref_n, min(1024, max(ref_n.shape[:2])))
        V_src = scale_matrix(1.0 / v_s) @ S_src
        V_ref = scale_matrix(1.0 / v_r) @ S_ref
        try:
            v_match = self.matcher.match(verify_src, verify_ref)
            if v_match["num_matches"] >= 10:
                vs = self._apply_h(v_match["source_keypoints"], np.linalg.inv(V_src))
                vr = self._apply_h(v_match["reference_keypoints"], np.linalg.inv(V_ref))
                v_err = compute_reprojection_errors(vs, vr, H_orig)
                keep = v_err <= max(ransac_threshold or 3.0, 3.0)
                if keep.sum() >= 10:
                    best = ({**v_match,
                             "source_keypoints": v_match["source_keypoints"],
                             "reference_keypoints": v_match["reference_keypoints"]},
                            {**rr_c, "inlier_mask": keep,
                             "num_inliers": int(keep.sum()),
                             "num_total": int(len(keep)),
                             "inlier_ratio": float(keep.mean())},
                            np.linalg.inv(V_src), np.linalg.inv(V_ref))
                    if verbose:
                        print(f"    ✓ verification: {int(keep.sum())}/{len(keep)} correspondences "
                              f"within threshold of the final transform "
                              f"(RMSE {float(np.sqrt(np.mean(v_err[keep] ** 2))):.3f}px)")
        except Exception:  # noqa: BLE001 — verification must never lose a good result
            pass

        # 6. Report everything in original source/reference coordinates.
        match, rr, src_to_orig, ref_to_orig = best
        match_orig = dict(match)
        for k in ("source_keypoints", "source_all_keypoints"):
            if k in match_orig:
                match_orig[k] = self._apply_h(match_orig[k], src_to_orig)
        for k in ("reference_keypoints", "reference_all_keypoints"):
            if k in match_orig:
                match_orig[k] = self._apply_h(match_orig[k], ref_to_orig)

        mask = rr["inlier_mask"]
        in_src = match_orig["source_keypoints"][mask]
        in_ref = match_orig["reference_keypoints"][mask]
        errors = compute_reprojection_errors(in_src, in_ref, H_orig)
        distribution = (check_distribution_uniformity(in_src, source.shape)
                        if len(in_src) else {"is_uniform": False, "coverage": 0.0})

        return {
            "final_homography": H_orig,
            "scale_ratio_used": scale_ratio,
            "scale_search": trials,
            "stages": stages,
            "match_result": match_orig,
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
