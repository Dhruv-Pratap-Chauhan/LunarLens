from __future__ import annotations
import time
from fastapi import APIRouter, Request
from src.config import DEVICE, MODEL_SIZE
from server.schemas import HealthResponse

router = APIRouter()
START_TIME = time.time()

@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    pipeline_loaded = hasattr(request.app.state, "pipeline") and request.app.state.pipeline is not None
    return HealthResponse(
        status="ok" if pipeline_loaded else "pipeline_not_loaded",
        device=DEVICE,
        model_size=MODEL_SIZE,
        uptime_seconds=time.time() - START_TIME
    )
