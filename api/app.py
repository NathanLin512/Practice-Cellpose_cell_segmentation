"""FastAPI application exposing the Cellpose pipeline."""

import os
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from src.config import RESULTS_DIR, UPLOADS_DIR
from src.io_utils import make_zip
from api.jobs import JOB_MANAGER
from api.schemas import HealthResponse, JobCreateResponse, JobStatusResponse

app = FastAPI(title="Cellpose Chloroplast Segmentation API", version="0.1.0")


def _to_optional_int(v):
    if v is None or v == "":
        return None
    return int(v)


def _to_optional_float(v):
    if v is None or v == "":
        return None
    return float(v)


@app.get("/health", response_model=HealthResponse)
def health():
    gpu = False
    try:
        import torch

        gpu = bool(torch.cuda.is_available())
    except Exception:
        gpu = False
    try:
        from src.segmentation import _MODEL_CACHE

        model_loaded = len(_MODEL_CACHE) > 0
    except Exception:
        model_loaded = False
    return HealthResponse(
        status="ok",
        gpu=gpu,
        model_loaded=model_loaded,
        results_dir=str(RESULTS_DIR),
    )


@app.post("/jobs", response_model=JobCreateResponse)
async def create_job(
    file: UploadFile = File(...),
    diameter: Optional[str] = Form(None),
    change_rate_threshold: Optional[str] = Form(None),
    min_size: Optional[str] = Form(None),
    flow_threshold: Optional[str] = Form(None),
    stitch_threshold: Optional[str] = Form(None),
    cellprob_threshold: Optional[str] = Form(None),
    z_axis: int = Form(0),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少上傳檔案")
    suffix = Path(file.filename).suffix or ".tif"
    tmp_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOADS_DIR / tmp_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    input_path = upload_dir / f"input{suffix}"
    content = await file.read()
    with open(input_path, "wb") as f:
        f.write(content)

    params = {
        "diameter": _to_optional_int(diameter),
        "change_rate_threshold": _to_optional_float(change_rate_threshold),
        "min_size": _to_optional_int(min_size),
        "flow_threshold": _to_optional_float(flow_threshold),
        "stitch_threshold": _to_optional_float(stitch_threshold),
        "cellprob_threshold": _to_optional_float(cellprob_threshold),
    }
    # drop Nones so defaults apply
    params = {k: v for k, v in params.items() if v is not None}

    job_id = JOB_MANAGER.submit(input_path, params, z_axis=int(z_axis))
    return JobCreateResponse(job_id=job_id, status="queued")


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str):
    job = JOB_MANAGER.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job 不存在")
    resp = JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        progress=job.get("progress"),
        error=job.get("error"),
    )
    if job["status"] == "done" and job.get("result"):
        r = job["result"]
        resp.summary = r.get("summary")
        resp.files = r.get("files")
        resp.preview_base64 = r.get("preview_base64")
    return resp


@app.get("/jobs/{job_id}/result")
def download_result(job_id: str):
    job = JOB_MANAGER.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job 不存在")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"job 狀態為 {job['status']}")
    result_dir = Path(job["result_dir"])
    zip_path = result_dir / "results.zip"
    files = []
    for name, p in (job["result"]["files"] or {}).items():
        if p:
            files.append((Path(p).name, p))
    make_zip(zip_path, files)
    return FileResponse(str(zip_path), filename=f"{job_id}_results.zip", media_type="application/zip")


@app.get("/jobs/{job_id}/files/{filename}")
def download_file(job_id: str, filename: str):
    job = JOB_MANAGER.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job 不存在")
    result_dir = Path(job["result_dir"])
    target = (result_dir / Path(filename).name).resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="檔案不存在")
    # safety: ensure within result_dir
    if result_dir.resolve() not in target.parents and target != result_dir:
        raise HTTPException(status_code=400, detail="非法路徑")
    return FileResponse(str(target), filename=target.name)