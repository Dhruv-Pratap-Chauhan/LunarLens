from __future__ import annotations

import ast
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def app_helpers():
    """
    Functions lifted from app.py's source, without importing app.py.

    Importing app.py would start Streamlit and load the models. Extracting the
    function definitions and executing them in a small namespace gives the
    parity tests the real Streamlit logic to compare the service against.
    """
    import cv2

    src = open(os.path.join(ROOT, "app.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    wanted = {"prep_upload", "ground_truth_error", "attach_ground_truth",
              "effective_settings", "rmse_tier", "similarity_heatmap"}
    ns: dict = {"np": np, "cv2": cv2, "MIN_UPLOAD_DIM": 200, "MAX_UPLOAD_DIM": 2048}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "app.py", "exec"), ns)
    missing = wanted - set(ns)
    assert not missing, f"app.py no longer defines {missing}"
    return ns
