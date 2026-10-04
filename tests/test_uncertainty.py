import cv2
import numpy as np
import torch

from src.uncertainty import estimate_uncertainty, mc_dropout


def _match_scores(matcher, src, ref):
    with torch.no_grad():
        f0 = matcher.extractor.extract(matcher._prepare_image(src))
        f1 = matcher.extractor.extract(matcher._prepare_image(ref))
        out = matcher.matcher({"image0": f0, "image1": f1})
    return out["matching_scores0"][0].cpu().numpy()


def test_mc_dropout_makes_lightglue_forward_passes_stochastic(matcher, lunar_pair):
    src, ref = lunar_pair
    torch.manual_seed(0)
    with mc_dropout(matcher.matcher, p=0.1):
        a = _match_scores(matcher, src, ref)
        b = _match_scores(matcher, src, ref)
    assert not np.allclose(a, b), "dropout active: two passes on identical input must differ"


def test_mc_dropout_is_removed_after_the_context_exits(matcher, lunar_pair):
    src, ref = lunar_pair
    with mc_dropout(matcher.matcher, p=0.1):
        _match_scores(matcher, src, ref)
    a = _match_scores(matcher, src, ref)
    b = _match_scores(matcher, src, ref)
    np.testing.assert_array_equal(a, b)  # normal matching must stay deterministic


def test_uncertainty_is_zero_without_dropout_and_positive_with_it(matcher, lunar_pair):
    src, ref = lunar_pair
    torch.manual_seed(0)
    off = estimate_uncertainty(matcher, src, ref, n_passes=6, dropout_p=0.0)
    on = estimate_uncertainty(matcher, src, ref, n_passes=6, dropout_p=0.02)

    assert len(off["per_point_uncertainty"]) > 0
    assert off["unstable_point_count"] == 0
    assert np.all(off["per_point_match_rate"] == 1.0)
    assert on["unstable_point_count"] > 0


def test_points_matched_in_only_some_passes_get_lower_confidence(matcher, lunar_pair):
    src, ref = lunar_pair
    torch.manual_seed(0)
    res = estimate_uncertainty(matcher, src, ref, n_passes=6, dropout_p=0.02)

    rate = res["per_point_match_rate"]
    conf = res["per_point_confidence"]
    sigma = res["per_point_uncertainty"]
    stable = (rate == 1.0) & (sigma == 0.0)
    flicker = (rate < 1.0) & (sigma == 0.0)
    assert stable.any() and flicker.any()
    assert conf[flicker].max() < conf[stable].min()


def test_light_dropout_keeps_most_matches(matcher, lunar_pair):
    # Injected dropout must perturb LightGlue, not destroy it: at the configured
    # rate the mean number of matches per pass stays close to the deterministic count.
    from src.config import get_model_config
    src, ref = lunar_pair
    p = get_model_config()["mc_dropout_p"]
    base = estimate_uncertainty(matcher, src, ref, n_passes=2, dropout_p=0.0)
    res = estimate_uncertainty(matcher, src, ref, n_passes=6, dropout_p=p)
    assert res["mean_matches_per_pass"] >= 0.9 * base["mean_matches_per_pass"]


def test_low_confidence_tie_points_are_the_wrong_ones(matcher, lunar_pair, lunar_pair_truth):
    # The point of the confidence score: matches far from the true position
    # should concentrate in the low-confidence half.
    from src.config import get_model_config
    src, ref = lunar_pair
    torch.manual_seed(0)
    res = estimate_uncertainty(matcher, src, ref, n_passes=10,
                               dropout_p=get_model_config()["mc_dropout_p"],
                               confidence_threshold=float("inf"))
    sp = res["source_keypoints"].reshape(-1, 1, 2).astype(np.float64)
    truth = cv2.perspectiveTransform(sp, np.linalg.inv(lunar_pair_truth)).reshape(-1, 2)
    err = np.linalg.norm(truth - res["reference_keypoints"], axis=1)

    conf = res["per_point_confidence"]
    high = conf >= np.median(conf)
    outliers_high = np.mean(err[high] > 5.0)
    outliers_low = np.mean(err[~high] > 5.0)
    assert outliers_low > 3 * outliers_high
