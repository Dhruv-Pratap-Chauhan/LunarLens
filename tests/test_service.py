from __future__ import annotations

import hashlib
import io
import json
import os

import numpy as np
import pytest
from PIL import Image

from src import service

# The web service was first written as a copy of the Streamlit dashboard's
# helpers, and tested against them. The dashboard has been retired; its outputs
# on these exact inputs are recorded here so the behaviour stays pinned.
GOLDEN = json.load(open(os.path.join(os.path.dirname(__file__), "golden", "streamlit_parity.json")))


def _digest(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    if a.dtype.kind == "f":
        a = np.round(a.astype(np.float64), 6)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ── upload validation ───────────────────────────────────────────────────────

def test_prep_upload_matches_the_recorded_behaviour_on_every_branch():
    rng = np.random.default_rng(0)
    cases = [
        rng.integers(0, 255, (300, 400), dtype=np.uint8),                # plain gray
        rng.integers(0, 255, (300, 400, 4), dtype=np.uint8),             # RGBA
        rng.integers(0, 65535, (300, 400), dtype=np.uint16),             # 16-bit
        rng.integers(0, 255, (2600, 1300), dtype=np.uint8),              # oversized
        np.full((400, 400), 5, dtype=np.uint8),                          # very dark
        np.full((400, 400), 12, dtype=np.uint8),                         # dark, near the threshold
    ]
    assert len(cases) == len(GOLDEN["prep_upload"])
    for arr, expected in zip(cases, GOLDEN["prep_upload"]):
        ours, warnings = service.prep_upload(arr.copy(), label="Source")
        assert {**_digest(ours), "warnings": warnings} == expected


def test_prep_upload_rejects_small_images_with_the_recorded_message():
    small = np.zeros((150, 400), dtype=np.uint8)
    with pytest.raises(ValueError) as ours:
        service.prep_upload(small, label="Reference")
    assert str(ours.value) == GOLDEN["prep_upload_small_message"]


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

def test_ground_truth_error_matches_the_recorded_values():
    H1 = np.array([[1.01, 0.02, 3.0], [-0.01, 0.99, -2.0], [1e-5, 0, 1.0]])
    H2 = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, -1.5], [0, 0, 1.0]])
    assert list(map(float, service.ground_truth_error(H1, H2, (512, 640)))) == \
        pytest.approx(GOLDEN["ground_truth_error"], rel=1e-12)


def test_attach_ground_truth_rebases_into_the_working_frame():
    H = np.array([[0.9, 0.1, 12.0], [-0.1, 0.9, 7.0], [0, 0, 1.0]])
    gt = {"H": H, "src_size": (2000, 1500), "ref_size": (1000, 1000)}
    def results():
        return {"homography": H, "source_raw": np.zeros((768, 1024)),
                "reference_raw": np.zeros((1024, 1024)), "report": {}}
    ours = service.attach_ground_truth(results(), gt)["report"]
    assert "gt_rmse" in ours
    assert {k: float(v) for k, v in ours.items()} == pytest.approx(GOLDEN["attach_ground_truth_report"], rel=1e-12)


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


@pytest.mark.parametrize("case", GOLDEN["effective_settings"], ids=lambda c: str(c["gsd"]))
def test_effective_settings_keeps_the_scale_bridge_rule(case):
    base = service.default_settings("cpu")
    ours, ratio, auto = service.effective_settings(dict(base), case["gsd"])
    assert (ours, ratio) == (case["settings"], case["ratio"])
    assert auto == (case["settings"]["enable_hierarchical"] and not base["enable_hierarchical"])


@pytest.mark.parametrize("rmse", [0.2, 0.7, 1.4])
def test_rmse_tier_matches_the_recorded_tiers(rmse):
    label, _, tier = GOLDEN["rmse_tier"][str(rmse)]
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

def test_similarity_heatmap_matches_the_recorded_output():
    rng = np.random.default_rng(1)
    sim = rng.random((16, 16)).astype(np.float32)
    base = rng.random((96, 128)).astype(np.float32)
    assert _digest(service.similarity_heatmap(sim, base)) == GOLDEN["similarity_heatmap"]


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
