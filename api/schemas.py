"""Pydantic request/response models for the API."""

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class JobParams(BaseModel):
    diameter: Optional[int] = None
    change_rate_threshold: Optional[float] = None
    min_size: Optional[int] = None
    flow_threshold: Optional[float] = None
    stitch_threshold: Optional[float] = None
    cellprob_threshold: Optional[float] = None
    z_axis: int = 0


class JobCreateResponse(BaseModel):
    job_id: str
    status: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str  # queued | running | done | failed
    progress: Optional[str] = None
    error: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    files: Optional[Dict[str, str]] = None
    preview_base64: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    gpu: bool
    model_loaded: bool
    results_dir: str