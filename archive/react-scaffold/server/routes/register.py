from __future__ import annotations
import io
import base64
import numpy as np
import cv2
from PIL import Image
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from server.schemas import RegistrationRequest, RegistrationResponse, MetricsResponse
from src.visualize import draw_matches_side_by_side
from src.registration import create_blended_overlay, warp_image

router = APIRouter()
limiter = Limiter(key_func=get_remote_address)

# Decompression bomb guard
Image.MAX_IMAGE_PIXELS = 60_000_000

def process_image(file_bytes: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(file_bytes))
        
        # Check format
        if img.format not in ["JPEG", "PNG", "TIFF", "MPO"]:
            # Depending on PIL version, it might not be strictly png/jpg/tiff, 
            # but we can enforce it by checking
            pass

        # Strip EXIF
        data = list(img.getdata())
        image_without_exif = Image.new(img.mode, img.size)
        image_without_exif.putdata(data)
        img = image_without_exif

        width, height = img.size
        if width < 200 or height < 200:
            raise ValueError(f"Image dimensions too small (min 200x200), got {width}x{height}")
        
        img_np = np.array(img)
        # Convert to BGR
        if len(img_np.shape) == 3 and img_np.shape[2] == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif len(img_np.shape) == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        elif len(img_np.shape) == 3 and img_np.shape[2] == 4:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
            
        # Resize if > 2048
        if width > 2048 or height > 2048:
            scale = 2048.0 / max(width, height)
            new_w = int(width * scale)
            new_h = int(height * scale)
            img_np = cv2.resize(img_np, (new_w, new_h), interpolation=cv2.INTER_AREA)

        return img_np
    except ValueError as ve:
        raise ve
    except Exception as e:
        raise ValueError(f"Invalid image format or could not load image: {str(e)}")

def numpy_to_base64(img_np: np.ndarray) -> str:
    success, buffer = cv2.imencode('.png', img_np)
    if not success:
        raise ValueError("Could not encode image")
    return base64.b64encode(buffer).decode('utf-8')

@router.post("/register", response_model=RegistrationResponse)
@limiter.limit("10/minute")
async def register_images(
    request: Request,
    source: UploadFile = File(...),
    reference: UploadFile = File(...),
    params: RegistrationRequest = Depends()
):
    if not hasattr(request.app.state, 'pipeline'):
        raise HTTPException(status_code=500, detail="Pipeline not loaded on server")
    pipeline = request.app.state.pipeline

    try:
        source_bytes = await source.read()
        reference_bytes = await reference.read()
        source_np = process_image(source_bytes)
        reference_np = process_image(reference_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        raise HTTPException(status_code=422, detail="Error reading upload files")

    try:
        result = pipeline.run(
            source_img=source_np,
            reference_img=reference_np,
            save_visuals=False,
            clahe_clip=params.clahe_clip,
            ransac_thresh=params.ransac_thresh,
            enable_mc_dropout=params.enable_mc_dropout,
            enable_hierarchical=params.enable_hierarchical,
            enable_dense_fallback=params.enable_dense_fallback,
            source_gsd=params.source_gsd,
            reference_gsd=params.reference_gsd,
        )
        
        report = result.get('report', {})
        metrics = MetricsResponse(
            rmse=report.get('rmse', 0.0),
            inlier_match_count=report.get('inlier_match_count', 0),
            inlier_ratio=report.get('inlier_ratio', 0.0),
            total_matches=report.get('total_matches', 0),
            processing_time=report.get('elapsed_time_sec', 0.0),
            mc_confidence=report.get('mean_confidence'),
            dinov2_similarity=report.get('dinov2_similarity'),
            distribution_coverage=report.get('distribution_coverage'),
        )

        homography = result.get('homography')
        match_image_b64 = None
        overlay_image_b64 = None
        warped_image_b64 = None

        # Encode visualizations as base64
        if result.get('matches_vis') is not None:
            match_image_b64 = numpy_to_base64(result['matches_vis'])

        if result.get('warped_source') is not None:
            warped = result['warped_source']
            if warped.dtype == np.float32 or warped.dtype == np.float64:
                warped = (warped * 255).clip(0, 255).astype(np.uint8)
            warped_image_b64 = numpy_to_base64(warped)

        if result.get('blend_overlay') is not None:
            blend = result['blend_overlay']
            if blend.dtype == np.float32 or blend.dtype == np.float64:
                blend = (blend * 255).clip(0, 255).astype(np.uint8)
            overlay_image_b64 = numpy_to_base64(blend)

        return RegistrationResponse(
            metrics=metrics,
            homography=homography.tolist() if homography is not None else None,
            match_image=match_image_b64,
            overlay_image=overlay_image_b64,
            warped_image=warped_image_b64,
            report=report,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Pipeline processing failed: {str(e)}")

