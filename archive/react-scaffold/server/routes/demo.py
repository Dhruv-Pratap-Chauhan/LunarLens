from __future__ import annotations

import os

import numpy as np
from fastapi import APIRouter, HTTPException, Request

from server.routes.register import numpy_to_base64
from server.schemas import FusionResponse, RegistrationResponse, MetricsResponse
from src.data_loader import load_image
from src.build_demo_data import build as build_demo_data

router = APIRouter()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _result_to_response(result: dict) -> dict:
    """Convert a pipeline.run() result dict into RegistrationResponse fields."""
    report = result.get("report", {})
    metrics = MetricsResponse(
        rmse=report.get("rmse", 0.0),
        inlier_match_count=report.get("inlier_match_count", 0),
        inlier_ratio=report.get("inlier_ratio", 0.0),
        total_matches=report.get("total_matches", 0),
        processing_time=report.get("elapsed_time_sec", 0.0),
        mc_confidence=report.get("mean_confidence"),
        dinov2_similarity=report.get("dinov2_similarity"),
        distribution_coverage=report.get("distribution_coverage"),
    )

    homography = result.get("homography")
    match_image_b64 = None
    overlay_image_b64 = None
    warped_image_b64 = None

    if result.get("matches_vis") is not None:
        match_image_b64 = numpy_to_base64(result["matches_vis"])

    if result.get("warped_source") is not None:
        warped = result["warped_source"]
        if warped.dtype in (np.float32, np.float64):
            warped = (warped * 255).clip(0, 255).astype(np.uint8)
        warped_image_b64 = numpy_to_base64(warped)

    if result.get("blend_overlay") is not None:
        blend = result["blend_overlay"]
        if blend.dtype in (np.float32, np.float64):
            blend = (blend * 255).clip(0, 255).astype(np.uint8)
        overlay_image_b64 = numpy_to_base64(blend)

    return {
        "metrics": metrics,
        "homography": homography.tolist() if homography is not None else None,
        "match_image": match_image_b64,
        "overlay_image": overlay_image_b64,
        "warped_image": warped_image_b64,
        "report": report,
    }


@router.post("/demo/quick", response_model=RegistrationResponse)
async def demo_quick(request: Request):
    """Run a quick registration on the bundled demo pair."""
    if not hasattr(request.app.state, "pipeline"):
        raise HTTPException(status_code=500, detail="Pipeline not loaded")

    pipeline = request.app.state.pipeline

    # Ensure demo data exists
    build_demo_data()

    # Use the real bundled pair from data/real/ (built by build_demo_data)
    real_dir = os.path.join(PROJECT_ROOT, "data", "real")
    manifest_path = os.path.join(real_dir, "manifest.json")

    # Fall back to synthetic sample data if real data unavailable
    if os.path.exists(manifest_path):
        import json
        with open(manifest_path) as f:
            manifest = json.load(f)
        # Use the first pair from manifest
        first = manifest["pairs"][0] if manifest.get("pairs") else None
        if first:
            source_path = os.path.join(real_dir, first["source"])
            reference_path = os.path.join(real_dir, first["reference"])
        else:
            source_path = os.path.join(PROJECT_ROOT, "data", "sample", "lunar_demo_source.png")
            reference_path = os.path.join(PROJECT_ROOT, "data", "sample", "lunar_demo_reference.png")
    else:
        source_path = os.path.join(PROJECT_ROOT, "data", "sample", "lunar_demo_source.png")
        reference_path = os.path.join(PROJECT_ROOT, "data", "sample", "lunar_demo_reference.png")

    if not os.path.exists(source_path) or not os.path.exists(reference_path):
        raise HTTPException(status_code=500, detail="Demo data files not found")

    try:
        source_np = load_image(source_path)
        reference_np = load_image(reference_path)
        result = pipeline.run(source_np, reference_np, save_visuals=False)
        return RegistrationResponse(**_result_to_response(result))
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Demo processing failed: {str(e)}")


@router.post("/demo/fusion", response_model=FusionResponse)
async def demo_fusion(request: Request):
    """Run 3-sensor co-registration using bundled OHRC/TMC/IIRS sensor suite."""
    if not hasattr(request.app.state, "pipeline"):
        raise HTTPException(status_code=500, detail="Pipeline not loaded")

    pipeline = request.app.state.pipeline
    sample_dir = os.path.join(PROJECT_ROOT, "data", "sample")

    # In a real scenario we'd use ohrc, tmc, iirs images. But since we just want to run the pipeline
    # 3 times against a basemap for demo purposes, we can re-use the lunar_demo_source and reference.
    basemap_path = os.path.join(sample_dir, "lunar_demo_reference.png")
    ohrc_path = os.path.join(sample_dir, "lunar_demo_source.png")
    tmc_path = os.path.join(sample_dir, "lunar_demo_source.png")
    iirs_path = os.path.join(sample_dir, "lunar_demo_source.png")

    if not all(os.path.exists(p) for p in [basemap_path, ohrc_path, tmc_path, iirs_path]):
        from src.generate_sample_data import create_lunar_test_pair
        create_lunar_test_pair()

    try:
        ref_np = load_image(basemap_path)

        ohrc_result = pipeline.run(load_image(ohrc_path), ref_np, save_visuals=False,
                                   enable_mc_dropout=False)
        tmc_result = pipeline.run(load_image(tmc_path), ref_np, save_visuals=False,
                                  enable_mc_dropout=False)
        iirs_result = pipeline.run(load_image(iirs_path), ref_np, save_visuals=False,
                                   enable_mc_dropout=False)

        return FusionResponse(
            ohrc=RegistrationResponse(**_result_to_response(ohrc_result)),
            tmc=RegistrationResponse(**_result_to_response(tmc_result)),
            iirs=RegistrationResponse(**_result_to_response(iirs_result)),
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Fusion demo failed: {str(e)}")
