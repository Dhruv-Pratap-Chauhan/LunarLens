import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def matcher():
    """Real SuperPoint + LightGlue + DINOv2 matcher, loaded once per test session."""
    from src.matcher import LunarMatcher
    return LunarMatcher()


@pytest.fixture(scope="session")
def lunar_pair(tmp_path_factory):
    """Synthetic lunar pair with a known rotation/scale/illumination change (float32, [0, 1])."""
    from src.generate_sample_data import create_lunar_test_pair
    out = tmp_path_factory.mktemp("pair")
    src_path, ref_path = create_lunar_test_pair(save_dir=str(out))
    src = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE).astype("float32") / 255.0
    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE).astype("float32") / 255.0
    return src, ref


@pytest.fixture(scope="session")
def lunar_pair_truth():
    """Ground-truth reference->source homography for lunar_pair, rebuilt independently
    from create_lunar_test_pair's default parameters."""
    M = cv2.getRotationMatrix2D((400, 400), 18.5, 0.88)
    M[0, 2] += 35.0
    M[1, 2] += -20.0
    H = np.eye(3)
    H[:2] = M
    H[2, 0], H[2, 1] = 0.0001, 0.00008
    return H
