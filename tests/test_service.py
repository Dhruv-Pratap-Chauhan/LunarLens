from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src import service


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ── upload validation ───────────────────────────────────────────────────────

def test_prep_upload_matches_streamlit_on_every_branch(app_helpers):
    rng = np.random.default_rng(0)
    cases = [
        rng.integers(0, 255, (300, 400), dtype=np.uint8),                # plain gray
        rng.integers(0, 255, (300, 400, 4), dtype=np.uint8),             # RGBA
        rng.integers(0, 65535, (300, 400), dtype=np.uint16),             # 16-bit
        rng.integers(0, 255, (2600, 1300), dtype=np.uint8),              # oversized
        np.full((400, 400), 5, dtype=np.uint8),                          # very dark
        np.full((400, 400), 12, dtype=np.uint8),                         # dark, near the threshold
    ]
    for arr in cases:
        ours, w_ours = service.prep_upload(arr.copy(), label="Source")
        theirs, w_theirs = app_helpers["prep_upload"](arr.copy(), label="Source")
        assert ours.dtype == theirs.dtype and ours.shape == theirs.shape
        assert np.array_equal(ours, theirs)
        assert w_ours == w_theirs


def test_prep_upload_rejects_small_images_with_streamlits_message(app_helpers):
    small = np.zeros((150, 400), dtype=np.uint8)
    with pytest.raises(ValueError) as ours:
        service.prep_upload(small, label="Reference")
    with pytest.raises(ValueError) as theirs:
        app_helpers["prep_upload"](small, label="Reference")
    assert str(ours.value) == str(theirs.value)


def test_decode_upload_turns_a_decompression_bomb_into_a_readable_error(monkeypatch):
    monkeypatch.setattr(service, "MAX_UPLOAD_PIXELS", 1000)
    with pytest.raises(ValueError, match="too large to decode safely"):
        service.decode_upload(_png(np.zeros((300, 300), dtype=np.uint8)), "Source")


def test_decode_upload_rejects_non_images():
    with pytest.raises(ValueError, match="Could not read"):
        service.decode_upload(b"not an image at all", "Source")


def test_aspect_warning_fires_only_past_a_factor_of_two():
    a = np.zeros((200, 200), np.uint8)
    assert service.aspect_warning(a, np.zeros((200, 390), np.uint8)) is None
    msg = service.aspect_warning(a, np.zeros((200, 450), np.uint8))
    assert msg and "Aspect ratios differ a lot" in msg


# ── ground truth ────────────────────────────────────────────────────────────

def test_ground_truth_error_matches_streamlit(app_helpers):
    H1 = np.array([[1.01, 0.02, 3.0], [-0.01, 0.99, -2.0], [1e-5, 0, 1.0]])
    H2 = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, -1.5], [0, 0, 1.0]])
    assert service.ground_truth_error(H1, H2, (512, 640)) == \
        app_helpers["ground_truth_error"](H1, H2, (512, 640))


def test_attach_ground_truth_rebases_into_the_working_frame(app_helpers):
    H = np.array([[0.9, 0.1, 12.0], [-0.1, 0.9, 7.0], [0, 0, 1.0]])
    gt = {"H": H, "src_size": (2000, 1500), "ref_size": (1000, 1000)}
    def results():
        return {"homography": H, "source_raw": np.zeros((768, 1024)),
                "reference_raw": np.zeros((1024, 1024)), "report": {}}
    ours = service.attach_ground_truth(results(), gt)["report"]
    theirs = app_helpers["attach_ground_truth"](results(), gt)["report"]
    assert ours == theirs and "gt_rmse" in ours


def test_attach_ground_truth_is_a_no_op_without_a_transform():
    r = {"homography": None, "report": {}}
    assert service.attach_ground_truth(r, {"H": np.eye(3)}) is r and r["report"] == {}


# ── settings ────────────────────────────────────────────────────────────────

def test_default_settings_turn_mc_dropout_off_on_cpu_only():
    assert service.default_settings("cpu")["enable_mc_dropout"] is False
    assert service.default_settings("cuda")["enable_mc_dropout"] is True
    assert service.default_settings("mps")["enable_mc_dropout"] is True
    d = service.default_settings("cpu")
    assert (d["clahe_clip"], d["ransac_thresh"], d["enable_hierarchical"],
            d["enable_dense_fallback"]) == (3.0, 3.0, False, True)


def test_normalise_settings_snaps_to_the_slider_grid_and_rejects_nonsense():
    s = service.normalise_settings({"clahe_clip": 3.26, "ransac_thresh": 9,
                                    "enable_mc_dropout": "true"}, device="cpu")
    assert s["clahe_clip"] == 3.5 and s["ransac_thresh"] == 8.0
    assert s["enable_mc_dropout"] is True and s["enable_dense_fallback"] is True
    with pytest.raises(ValueError):
        service.normalise_settings({"clahe_clip": "lots"}, device="cpu")


@pytest.mark.parametrize("gsd", [None, {"source_gsd": 1.0, "reference_gsd": 1.2},
                                 {"source_gsd": 1.0, "reference_gsd": 1.45},
                                 {"source_gsd": 1.0, "reference_gsd": 4.0},
                                 {"source_gsd": 4.0, "reference_gsd": 1.0}])
def test_effective_settings_matches_streamlits_scale_bridge_rule(app_helpers, gsd):
    base = service.default_settings("cpu")
    theirs_fn = app_helpers["effective_settings"]
    theirs_fn.__globals__["current_settings"] = lambda: dict(base)
    theirs, t_ratio = theirs_fn(gsd)
    ours, o_ratio, auto = service.effective_settings(dict(base), gsd)
    assert (ours, o_ratio) == (theirs, t_ratio)
    assert auto == (theirs["enable_hierarchical"] and not base["enable_hierarchical"])


@pytest.mark.parametrize("rmse", [0.2, 0.7, 1.4])
def test_rmse_tier_matches_streamlit(app_helpers, rmse):
    label, _, tier = app_helpers["rmse_tier"](rmse)
    assert service.rmse_tier(rmse) == {"label": label.replace(" ✓", ""), "tier": tier}


# ── basemap advisory ────────────────────────────────────────────────────────

@pytest.mark.parametrize("margin,expect_warn,overlap", [
    (2.0, True, 0.23), (3.0, False, 0.73), (4.0, False, 1.0), (5.0, False, 1.0)])
def test_margin_advisory_reproduces_the_measured_thresholds(margin, expect_warn, overlap):
    a = service.margin_advisory(1052.0, margin)
    assert a["warn"] is expect_warn
    assert a["overlap"] == pytest.approx(overlap, abs=0.01)
    assert a["tolerance_m"] == pytest.approx(1052.0 * (margin - 1) / 2)


# ── visuals ─────────────────────────────────────────────────────────────────

def test_similarity_heatmap_matches_streamlit(app_helpers):
    rng = np.random.default_rng(1)
    sim = rng.random((16, 16)).astype(np.float32)
    base = rng.random((96, 128)).astype(np.float32)
    assert np.allclose(service.similarity_heatmap(sim, base),
                       app_helpers["similarity_heatmap"](sim, base))


def test_web_heatmap_ramp_runs_grey_to_amber_without_purple():
    lut = service.amber_ramp()[:, 0, ::-1].astype(int)       # BGR -> RGB
    assert lut.shape == (256, 3)
    luminance = lut @ np.array([0.299, 0.587, 0.114])
    assert np.all(np.diff(luminance) >= -1e-9)                 # brightness never dips
    assert np.all(lut[:, 0] >= lut[:, 2])                      # red never below blue: no purple
    rng = np.random.default_rng(2)
    sim, base = rng.random((16, 16)).astype(np.float32), rng.random((96, 128)).astype(np.float32)
    assert not np.allclose(service.similarity_heatmap(sim, base, service.amber_ramp()),
                           service.similarity_heatmap(sim, base))


def test_serialise_report_is_json_safe_and_keeps_every_metric():
    import json
    results = {
        "homography": np.eye(3),
        "report": {"rmse": np.float64(0.4), "inlier_match_count": np.int64(12),
                   "total_matches": 20, "inlier_ratio": 0.6, "elapsed_time_sec": 1.2,
                   "distribution_coverage": 0.75, "max_error": float("inf"),
                   "hierarchical_stages": [{"name": "coarse", "rmse": float("nan")}]},
        "uncertainty_result": {"per_point_confidence": np.array([0.9, 0.5])},
        "verify_result": {"distribution": {"grid": np.ones((4, 4))}},
        "match_result": {},
    }
    out = service.serialise_report(results, device="cpu")
    json.dumps(out, allow_nan=False)
    assert out["metrics"]["inlier_match_count"] == 12
    assert out["metrics"]["max_error"] is None
    assert out["homography"] == np.eye(3).tolist()
    assert out["confidence"] == [0.9, 0.5] and len(out["coverage_grid"]) == 4
    assert out["tier"]["tier"] == "sub-pixel" and out["ok"] is True
