"""In-memory job queue (serial execution for a single GPU)."""

import queue
import threading
import uuid
from pathlib import Path

from src.config import UPLOADS_DIR, RESULTS_DIR
from src.pipeline import run_pipeline
from src.visualize import make_thumbnail_base64


class JobManager:
    def __init__(self):
        self._jobs = {}
        self._lock = threading.Lock()
        self._queue = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def submit(self, input_path, params, z_axis=0):
        job_id = uuid.uuid4().hex[:12]
        upload_dir = UPLOADS_DIR / job_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        result_dir = RESULTS_DIR / job_id
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress": "排隊中",
                "input_path": str(input_path),
                "params": params,
                "z_axis": z_axis,
                "result_dir": str(result_dir),
                "error": None,
                "result": None,
            }
        self._queue.put(job_id)
        return job_id

    def get(self, job_id):
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def _worker_loop(self):
        while True:
            job_id = self._queue.get()
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "running"
                job["progress"] = "執行中"
            try:
                result = run_pipeline(
                    job["input_path"],
                    job["result_dir"],
                    params=job["params"],
                    z_axis=job["z_axis"],
                    generate_preview=True,
                )
                preview_b64 = None
                preview_path = result["files"].get("preview")
                if preview_path:
                    preview_b64 = make_thumbnail_base64(preview_path)
                with self._lock:
                    job["status"] = "done"
                    job["progress"] = "完成"
                    job["result"] = {
                        "summary": result["summary"],
                        "files": result["files"],
                        "preview_base64": preview_b64,
                    }
            except Exception as e:
                with self._lock:
                    job["status"] = "failed"
                    job["progress"] = "失敗"
                    job["error"] = str(e)
            finally:
                self._queue.task_done()

    def list_jobs(self):
        with self._lock:
            return list(self._jobs.keys())


# Module-level singleton
JOB_MANAGER = JobManager()