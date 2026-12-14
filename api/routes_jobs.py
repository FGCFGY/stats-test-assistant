"""任务进度路由：前端轮询计算进度。"""

from __future__ import annotations

from fastapi import APIRouter

from . import jobs
from .envelope import ApiError, ok

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.get("/{job_id}")
def read_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise ApiError("JOB_NOT_FOUND", "任务不存在或已过期，请重新计算。", 404)
    if job["status"] == "error":
        error = job["error"]
        raise ApiError(error["code"], error["message"], error["status"])
    return ok(jobs.public(job))
