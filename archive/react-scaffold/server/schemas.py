from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class RegistrationRequest(BaseModel):
    clahe_clip: float = Field(default=3.0)
    ransac_thresh: float = Field(default=3.0)
    enable_mc_dropout: bool = Field(default=False)
    enable_hierarchical: bool = Field(default=False)
    enable_dense_fallback: bool = Field(default=True)
    source_gsd: Optional[float] = None
    reference_gsd: Optional[float] = None

class MetricsResponse(BaseModel):
    rmse: float
    inlier_match_count: int
    inlier_ratio: float
    total_matches: int
    processing_time: float
    mc_confidence: Optional[float] = None
    dinov2_similarity: Optional[float] = None
    distribution_coverage: Optional[float] = None

class RegistrationResponse(BaseModel):
    metrics: MetricsResponse
    homography: Optional[List[List[float]]]
    match_image: Optional[str] = None
    overlay_image: Optional[str] = None
    warped_image: Optional[str] = None
    report: Dict[str, Any]

class FusionResponse(BaseModel):
    ohrc: RegistrationResponse
    tmc: RegistrationResponse
    iirs: RegistrationResponse

class HealthResponse(BaseModel):
    status: str
    device: str
    model_size: str
    uptime_seconds: float
