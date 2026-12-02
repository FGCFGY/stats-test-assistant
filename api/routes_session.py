# -*- coding: utf-8 -*-
"""会话路由：示例载入、CSV 上传与 A 摘要。文件契约与 A 的判定仍在 data_layer。"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, Query, UploadFile

from stat_agent.data_layer import (
    DataLayerError,
    build_context,
    count_duplicate_rows,
    load_csv,
)
from stat_agent.models import AnalysisContext

from .datasets import get_dataset
from .envelope import ApiError, ok
from .serializers import context_summary
from .session import create_session, get_session

router = APIRouter(prefix="/api/sessions", tags=["sessions"])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def _load_and_build(path: Path) -> tuple[pd.DataFrame, str, AnalysisContext]:
    """读 CSV 并建立默认 A；文件契约 / 目标契约失败都转成用户可读错误。"""
    try:
        df, encoding = load_csv(path)
    except DataLayerError as exc:
        raise ApiError("FILE_CONTRACT_FAILED", str(exc), 400) from exc
    try:
        context = build_context(df, path)
    except DataLayerError as exc:
        raise ApiError("TARGET_CONTRACT_FAILED", str(exc), 400) from exc
    return df, encoding, context


def _new_session(
    df: pd.DataFrame, path: Path, encoding: str, context: AnalysisContext
) -> dict:
    session = create_session(df, df.copy(), path, encoding, context)
    session.duplicate_count = count_duplicate_rows(df)
    return {
        "session_id": session.session_id,
        "context": context_summary(context, encoding),
    }


@router.post("/demo")
def load_demo(dataset: str | None = Query(default=None, description="示例数据集 id，缺省为默认项")) -> dict:
    """载入示例数据；不传 dataset 时用清单里的第一项。"""
    item = get_dataset(dataset)
    if item is None:
        raise ApiError("DATASET_NOT_FOUND", f"没有这个示例数据集：{dataset}", 404)
    if not item.path.exists():
        raise ApiError("DEMO_MISSING", f"示例文件缺失：{item.path.name}", 500)
    df, encoding, context = _load_and_build(item.path)
    payload = _new_session(df, item.path, encoding, context)
    payload["dataset"] = {"id": item.id, "label": item.label, "kind": item.kind}
    return ok(payload)


@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict:
    """接收单表 CSV（≤ 20 MB），落临时目录后按同一入口建立 A。"""
    name = Path(file.filename or "").name
    if not name.lower().endswith(".csv"):
        raise ApiError("FILE_TYPE_UNSUPPORTED", "只支持 CSV 文件（.csv）。", 400)

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise ApiError("FILE_EMPTY", "文件为空，请重新选择。", 400)
    if len(content) > MAX_UPLOAD_BYTES:
        raise ApiError("FILE_TOO_LARGE", "文件超过 20 MB 上限。", 413)

    target_dir = Path(tempfile.gettempdir()) / "stat_agent_api" / uuid.uuid4().hex[:12]
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / name
    path.write_bytes(content)

    df, encoding, context = _load_and_build(path)
    return ok(_new_session(df, path, encoding, context))


@router.get("/{session_id}/context")
def read_context(session_id: str) -> dict:
    """返回当前会话的 A 摘要；会话不存在返回 404 信封。"""
    session = get_session(session_id)
    return ok({
        "session_id": session.session_id,
        "context": context_summary(session.context, session.encoding),
    })
