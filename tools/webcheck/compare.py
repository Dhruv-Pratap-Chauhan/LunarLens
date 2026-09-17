"""
Compare a web-check screenshot with its baseline.

    python tools/webcheck/compare.py hero            # compare
    python tools/webcheck/compare.py hero --accept   # make the current shot the baseline

Screenshots live in output/webcheck/<name>.png, baselines in
output/webcheck/baseline/<name>.png. Fails when the mean absolute pixel
difference (0-255) exceeds the threshold -- the 3D scene animates, so small
differences are expected and a tight threshold would only produce noise.
"""

import argparse
import os
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "output", "webcheck")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("name")
    ap.add_argument("--threshold", type=float, default=6.0)
    ap.add_argument("--accept", action="store_true")
    args = ap.parse_args()

    current = os.path.join(OUT, f"{args.name}.png")
    baseline = os.path.join(OUT, "baseline", f"{args.name}.png")
    if args.accept:
        os.makedirs(os.path.dirname(baseline), exist_ok=True)
        shutil.copyfile(current, baseline)
        print(f"baseline updated: {os.path.relpath(baseline, ROOT)}")
        return 0
    if not os.path.exists(baseline):
        print(f"no baseline for {args.name}; run with --accept first")
        return 1

    a = np.asarray(Image.open(current).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(baseline).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        print(f"{args.name}: size changed {b.shape[:2]} -> {a.shape[:2]}")
        return 1
    diff = float(np.abs(a - b).mean())
    ok = diff <= args.threshold
    print(f"{args.name}: mean abs diff {diff:.2f} ({'ok' if ok else 'CHANGED'}, threshold {args.threshold})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
