import numpy as np
import pytest


@pytest.fixture(scope="session")
def pipeline(matcher):
    from src.hierarchical import HierarchicalMatcher
    from src.pipeline import LunarRegistrationPipeline
    p = LunarRegistrationPipeline.__new__(LunarRegistrationPipeline)  # reuse the session matcher
    from src.config import get_model_config
    p.matcher, p.hierarchical, p.cfg = matcher, HierarchicalMatcher(matcher), get_model_config()
    return p


def test_hierarchical_report_has_finite_rmse_and_coverage(pipeline, lunar_pair):
    src, ref = lunar_pair
    r = pipeline.run(src, ref, save_visuals=False, enable_mc_dropout=False, enable_hierarchical=True)
    report = r["report"]
    assert report["inlier_match_count"] > 0
    assert np.isfinite(report["rmse"])
    assert np.isclose(report["rmse"], report["hierarchical_stages"][-1]["rmse"])
    assert report["distribution_coverage"] > 0


def test_hierarchical_respects_the_ransac_threshold(pipeline, lunar_pair):
    src, ref = lunar_pair
    tight = pipeline.run(src, ref, save_visuals=False, enable_mc_dropout=False,
                         enable_hierarchical=True, ransac_thresh=0.5)
    loose = pipeline.run(src, ref, save_visuals=False, enable_mc_dropout=False,
                         enable_hierarchical=True, ransac_thresh=8.0)
    assert tight["report"]["inlier_match_count"] < loose["report"]["inlier_match_count"]
