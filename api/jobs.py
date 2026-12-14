"""计算任务的进度表（内存态，单进程有效）。"""

from __future__ import annotations

import threading
import time
import uuid

STAGE_WINDOW: dict[str, tuple[float, float]] = {
    "prepare": (0.0, 8.0),
    "permutation": (8.0, 70.0),
    "bootstrap": (70.0, 96.0),
    "finalize": (96.0, 100.0),
}

STAGE_LABEL = {
    "prepare": "准备数据与前提",
    "permutation": "置换重采样",
    "bootstrap": "Bootstrap 重采样",
    "finalize": "写入证据与历史",
}

MAX_JOBS = 40

_LOCK = threading.Lock()
_JOBS: dict[str, dict] = {}


def _percent(stage: str, done: int, total: int) -> float:
    low, high = STAGE_WINDOW.get(stage, (0.0, 100.0))
    if not total:
        return low
    ratio = min(1.0, max(0.0, done / total))
    return round(low + (high - low) * ratio, 1)


def create() -> dict:
    job = {
        "job_id": uuid.uuid4().hex,
        "status": "running",
        "stage": "prepare",
        "stage_label": STAGE_LABEL["prepare"],
        "done": 0,
        "total": 0,
        "percent": 0.0,
        "result": None,
        "error": None,
        "created_at": time.time(),
    }
    with _LOCK:
        _JOBS[job["job_id"]] = job
        _prune_locked()
    return dict(job)


def report(job_id: str, stage: str, done: int = 0, total: int = 0) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None or job["status"] != "running":
            return
        job["stage"] = stage
        job["stage_label"] = STAGE_LABEL.get(stage, stage)
        job["done"] = done
        job["total"] = total
        job["percent"] = _percent(stage, done, total)


def finish(job_id: str, result: dict) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        job["status"] = "done"
        job["stage"] = "finalize"
        job["stage_label"] = STAGE_LABEL["finalize"]
        job["percent"] = 100.0
        job["result"] = result


def fail(job_id: str, code: str, message: str, status_code: int = 500) -> None:
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return
        job["status"] = "error"
        job["error"] = {"code": code, "message": message, "status": status_code}


def get(job_id: str) -> dict | None:
    with _LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def public(job: dict) -> dict:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "stage_label": job["stage_label"],
        "done": job["done"],
        "total": job["total"],
        "percent": job["percent"],
        "result": job["result"],
    }


def _prune_locked() -> None:
    if len(_JOBS) <= MAX_JOBS:
        return
    finished = sorted(
        (job for job in _JOBS.values() if job["status"] != "running"),
        key=lambda job: job["created_at"],
    )
    for job in finished[: len(_JOBS) - MAX_JOBS]:
        _JOBS.pop(job["job_id"], None)
