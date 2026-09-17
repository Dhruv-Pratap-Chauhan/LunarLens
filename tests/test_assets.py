"""Baked web assets: shape and content checks that do not need a browser."""

import os

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LUNAR = os.path.join(ROOT, "web", "assets", "lunar")


def _normals(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return rgb / 127.5 - 1.0


def test_moon_normal_map_is_a_unit_normal_field():
    path = os.path.join(LUNAR, "moon_normal_2048.jpg")
    assert os.path.exists(path), "run tools/build_web_assets.py to bake the relief map"
    n = _normals(path)
    assert n.shape == (1024, 2048, 3)
    length = np.linalg.norm(n, axis=-1)
    assert 0.9 <= float(np.median(length)) <= 1.1
    assert float(np.median(n[..., 2])) > 0.85            # mostly facing out of the surface
    # Relief is only baked inside the DEM's 60N-60S coverage and fades out before
    # its edge, so the polar caps must be flat rather than carrying seams.
    row = lambda lat: int(round((90 - lat) / 180 * 1024))  # noqa: E731
    caps = np.concatenate([n[: row(62)], n[row(-62):]])
    assert float(np.median(caps[..., 2])) > 0.97
    # And the equatorial band must actually carry relief.
    band = n[row(40): row(-40)]
    assert float(np.percentile(np.abs(band[..., 0]), 95)) > 0.08


def test_gallery_manifest_matches_files_and_has_no_isro_imagery():
    root = os.path.join(ROOT, "web", "assets", "gallery")
    path = os.path.join(root, "gallery.json")
    assert os.path.exists(path), "run tools/build_web_assets.py to bake the gallery"
    import json
    entries = json.load(open(path))["pairs"]
    assert len(entries) >= 4
    for e in entries:
        for key in ("before", "after"):
            f = os.path.join(root, e[key])
            assert os.path.exists(f), f
            w, h = Image.open(f).size
            assert max(w, h) <= 900
        assert e["gt_rmse"] is None or np.isfinite(e["gt_rmse"])
        assert e["inliers"] > 0 and e["candidates"] >= e["inliers"]
        # PRADAN products may not be redistributed: no Chandrayaan-2 product feeds
        # the gallery. (Descriptions may still name OHRC as a comparison.)
        text = " ".join([e["slug"], e["before"], e["after"], e.get("source_instrument", "")]).lower()
        for banned in ("ohrc", "tmc", "iirs", "isro", "pradan", "chandrayaan"):
            assert banned not in text, (banned, e["slug"])
