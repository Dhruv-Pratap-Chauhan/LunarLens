"""
LunarLens benchmark — registration accuracy against ground truth.

Runs every bundled dataset through the pipeline and reports the error between
the recovered transform and the known one. Two error figures matter:

  inlier RMSE       scatter of the verified tie-points about the fitted model.
                    Moves with the RANSAC threshold, so it cannot be compared
                    across settings and says nothing about whether the model is
                    correct — only how tightly the surviving points fit it.

  ground-truth RMSE distance between the recovered transform and the true one,
                    sampled on a grid across the frame. Threshold-independent.
                    This is the number that reflects registration accuracy.

Control pairs (source and reference from the same product) isolate the
pipeline's own accuracy. Cross-mission pairs additionally contain the real
georeferencing disagreement between two independently controlled archives —
see docs/BENCHMARKS.md.

Usage:
    python benchmark.py                 # all datasets, both matching modes
    python benchmark.py --controls      # add same-product control pairs
    python benchmark.py --json out.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from src.build_demo_data import build, georef_homography, make_warp, apply_warp, to_gray_u8
from src.config import REAL_DIR
from src.data_loader import load_image
from src.fetch_lunar_data import SITES, fetch_patch
from src.pipeline import LunarRegistrationPipeline


def ground_truth_error(H_est, H_true, shape, n=25, margin=0.12):
    """RMS and max distance between two transforms over an interior grid."""
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.linspace(w * margin, w * (1 - margin), n),
                         np.linspace(h * margin, h * (1 - margin), n))
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(n * n)], axis=1)

    def project(H):
        a = (H @ pts.T).T
        return a[:, :2] / a[:, 2:3]

    d = np.linalg.norm(project(H_est) - project(H_true), axis=1)
    return float(np.sqrt(np.mean(d ** 2))), float(d.max())


def rebase(H_true, src_size, ref_size, src_shape, ref_shape):
    """Rebase a ground-truth matrix into the resolution the pipeline worked at."""
    sw, sh = src_size
    rw, rh = ref_size
    S_src = np.diag([sw / src_shape[1], sh / src_shape[0], 1.0])
    S_ref = np.diag([ref_shape[1] / rw, ref_shape[0] / rh, 1.0])
    return S_ref @ np.asarray(H_true, dtype=np.float64) @ S_src


class Bench:
    def __init__(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.pipe = LunarRegistrationPipeline()
        self.rows: list[dict] = []

    def run(self, name, src, ref, H_true, src_size, ref_size, hierarchical, kind,
            scale_ratio=None, dense=False):
        src_img = load_image(src) if isinstance(src, str) else src
        ref_img = load_image(ref) if isinstance(ref, str) else ref
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = self.pipe.run(src_img, ref_img, save_visuals=False,
                                    enable_mc_dropout=False,
                                    enable_hierarchical=hierarchical,
                                    force_dense=dense,
                                    scale_ratio=scale_ratio)
        except Exception as e:  # noqa: BLE001
            self.rows.append(dict(name=name, kind=kind, hierarchical=hierarchical,
                                  dense=dense, status=f"error: {type(e).__name__}"))
            return

        rep, H = res["report"], res["homography"]
        row = dict(name=name, kind=kind, hierarchical=hierarchical, dense=dense,
                   ratio_source="metadata" if scale_ratio is not None else "search",
                   seconds=round(time.time() - t0, 2),
                   candidates=rep.get("total_matches", 0),
                   inliers=rep.get("inlier_match_count", 0),
                   inlier_rmse=round(rep.get("rmse", float("nan")), 4),
                   coverage=round(rep.get("distribution_coverage", 0.0), 3))
        if H is None:
            row["status"] = "rejected"
            row["reason"] = res["verify_result"].get("rejection_reason")
        else:
            H_w = rebase(H_true, src_size, ref_size,
                         res["source_raw"].shape, res["reference_raw"].shape)
            g_rmse, g_max = ground_truth_error(H, H_w, res["source_raw"].shape)
            row.update(status="ok", gt_rmse=round(g_rmse, 4), gt_max=round(g_max, 4))
        self.rows.append(row)


def add_controls(bench: Bench, hierarchical: bool):
    """
    Same-product pairs: identical geometry to the Mode 1 dataset, but source and
    reference drawn from one archive. Any residual is the pipeline's own error,
    with no inter-mission georeferencing component.
    """
    warp = dict(rotation_deg=-12.0, scale=0.95, shift_x=16.0, shift_y=-11.0, tilt=0.25)
    site = SITES["tycho"]
    for label, product in (("control: LRO WAC to LRO WAC", "wac_basemap"),
                           ("control: Kaguya TC to Kaguya TC", "kaguya_tc")):
        ref, rm = fetch_patch(product, site.lat, site.lon, 3.2, verbose=False)
        src, sm = fetch_patch(product, site.lat, site.lon, 2.3, zoom=8, verbose=False)
        H_geo = georef_homography(sm, rm)
        W = make_warp(sm["size_px"][0], sm["size_px"][1], **warp)
        bench.run(label, to_gray_u8(apply_warp(src, W)), to_gray_u8(ref),
                  H_geo @ np.linalg.inv(W), sm["size_px"], rm["size_px"],
                  hierarchical, "control")


def scale_sweep(bench: Bench, source_px: int = 1380, rotation_deg: float = 8.0,
                ratios=(2, 4, 8, 12, 16, 24, 32)):
    """
    Scale-gap sweep with scale as the only variable.

    The reference is the source decimated by R and the source is rotated by a
    known angle, so ground truth is exact and nothing but the ratio changes
    between rows. Real Kaguya Terrain Camera imagery over Copernicus.

    The ceiling this exposes is pixel-count, not algorithmic: roughly
    min(source dimension) / MIN_NORMALISED_PX. Run at two source sizes to see
    the limit move with the source.
    """
    import cv2
    site = SITES["copernicus"]
    base, meta = fetch_patch("kaguya_tc", site.lat, site.lon, 1.9, zoom=9, verbose=False)
    base = to_gray_u8(base)
    src_full = cv2.resize(base, (source_px, source_px), interpolation=cv2.INTER_AREA)
    print(f"\n  scale sweep: {source_px}x{source_px} source from real Kaguya TC "
          f"({meta['resolution_m_per_px']:.1f} m/px), {rotation_deg:g} deg rotation")

    for R in ratios:
        rw = max(1, source_px // R)
        ref = cv2.resize(src_full, (rw, rw), interpolation=cv2.INTER_AREA)
        M = cv2.getRotationMatrix2D((source_px / 2, source_px / 2), rotation_deg, 1.0)
        W = np.eye(3); W[:2] = M
        src = cv2.warpPerspective(src_full, W, (source_px, source_px))
        H_true = np.diag([1.0 / R, 1.0 / R, 1.0]) @ np.linalg.inv(W)
        # Flat (no bridge), bridge with the ratio recovered by search, and
        # bridge with the ratio supplied as sensor metadata would supply it.
        bench.run(f"scale {R}x ({source_px}px)", src, ref, H_true,
                  (source_px, source_px), (rw, rw), False, "scale-sweep")
        bench.run(f"scale {R}x ({source_px}px)", src, ref, H_true,
                  (source_px, source_px), (rw, rw), True, "scale-sweep")
        bench.run(f"scale {R}x ({source_px}px) +gsd", src, ref, H_true,
                  (source_px, source_px), (rw, rw), True, "scale-sweep",
                  scale_ratio=float(R))


def dense_pass(bench: Bench, man: dict):
    """
    Every bundled dataset through the dense area estimator instead of sparse
    features, so the two are directly comparable on identical pairs.

    Dense matching is the fallback, not the default: it exists for pairs whose
    illumination difference leaves no repeatable keypoints. Running it on pairs
    that sparse matching handles well is how you find out what it costs.
    """
    m1 = man["mode1"]
    bench.run(f"mode1: {m1['site']}", os.path.join(REAL_DIR, m1["source_image"]),
              os.path.join(REAL_DIR, m1["reference_image"]), m1["H_truth"],
              m1["source_size_px"], m1["reference_size_px"], False,
              "cross-mission", dense=True)
    m2 = man["mode2"]
    for key, sensor in m2["sensors"].items():
        bench.run(f"mode2: {sensor['meta']['instrument']}",
                  os.path.join(REAL_DIR, sensor["image"]),
                  os.path.join(REAL_DIR, m2["basemap_image"]), sensor["H_truth"],
                  sensor["size_px"], m2["basemap"]["size_px"], False,
                  "cross-mission", dense=True)
    for g in man["gallery"]:
        same = g["source"]["layer"] == g["reference"]["layer"]
        bench.run(f"gallery: {g['key']}", os.path.join(REAL_DIR, g["source_image"]),
                  os.path.join(REAL_DIR, g["reference_image"]), g["H_truth"],
                  g["source_size_px"], g["reference_size_px"], False,
                  "same-product" if same else "cross-mission", dense=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls", action="store_true", help="include same-product control pairs")
    ap.add_argument("--json", default=None, help="write full results to this path")
    ap.add_argument("--flat-only", action="store_true", help="skip the hierarchical pass")
    ap.add_argument("--scale-sweep", action="store_true",
                    help="run the scale-gap sweep (scale isolated as the only variable)")
    ap.add_argument("--sweep-only", action="store_true", help="run only the scale sweep")
    ap.add_argument("--dense", action="store_true",
                    help="also run every dataset through the dense area estimator")
    args = ap.parse_args()

    bench = Bench()
    modes = [False] if args.flat_only else [False, True]

    if args.scale_sweep or args.sweep_only:
        for px in (1380, 690):
            scale_sweep(bench, source_px=px)
    if args.sweep_only:
        _report(bench, args)
        return

    man = build(force=False)
    for hier in modes:
        m1 = man["mode1"]
        bench.run(f"mode1: {m1['site']}", os.path.join(REAL_DIR, m1["source_image"]),
                  os.path.join(REAL_DIR, m1["reference_image"]), m1["H_truth"],
                  m1["source_size_px"], m1["reference_size_px"], hier, "cross-mission")

        m2 = man["mode2"]
        base_size = m2["basemap"]["size_px"]
        for key, s in m2["sensors"].items():
            bench.run(f"mode2: {s['meta']['instrument']}", os.path.join(REAL_DIR, s["image"]),
                      os.path.join(REAL_DIR, m2["basemap_image"]), s["H_truth"],
                      s["size_px"], base_size, hier, "cross-mission")

        for g in man["gallery"]:
            same = g["source"]["layer"] == g["reference"]["layer"]
            bench.run(f"gallery: {g['key']}", os.path.join(REAL_DIR, g["source_image"]),
                      os.path.join(REAL_DIR, g["reference_image"]), g["H_truth"],
                      g["source_size_px"], g["reference_size_px"], hier,
                      "same-product" if same else "cross-mission")

        if args.controls:
            add_controls(bench, hier)

    if args.dense:
        dense_pass(bench, man)

    _report(bench, args)


def _report(bench: "Bench", args):
    hdr = (f"{'dataset':40s} {'mode':6s} {'kind':14s} {'cand':>5s} {'inl':>5s} "
           f"{'inlRMSE':>8s} {'GT RMSE':>8s} {'GT max':>8s} {'cov':>5s} {'sec':>5s}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in bench.rows:
        mode = "dense" if r.get("dense") else ("hier" if r["hierarchical"] else "flat")
        if r["status"] != "ok":
            print(f"{r['name'][:40]:40s} {mode:6s} {r.get('kind',''):14s} "
                  f"{r.get('candidates',0):5d} {r.get('inliers',0):5d}  {r['status']}"
                  f"{' — ' + str(r.get('reason'))[:40] if r.get('reason') else ''}")
            continue
        print(f"{r['name'][:40]:40s} {mode:6s} {r['kind']:14s} {r['candidates']:5d} "
              f"{r['inliers']:5d} {r['inlier_rmse']:8.3f} {r['gt_rmse']:8.3f} "
              f"{r['gt_max']:8.3f} {r['coverage']:5.2f} {r['seconds']:5.1f}")

    ok = [r for r in bench.rows if r["status"] == "ok"]
    for kind in ("same-product", "control", "scale-sweep", "cross-mission"):
        sub = [r["gt_rmse"] for r in ok if r["kind"] == kind]
        if sub:
            print(f"\n  {kind:14s} n={len(sub):2d}  median GT RMSE = {np.median(sub):6.3f} px"
                  f"   best = {min(sub):.3f} px")
    print(f"\n  {len(ok)}/{len(bench.rows)} runs produced an accepted transform.")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(bench.rows, fh, indent=2)
        print(f"  wrote {args.json}")


if __name__ == "__main__":
    main()
