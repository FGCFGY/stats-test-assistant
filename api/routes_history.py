# -*- coding: utf-8 -*-
"""历史检验记录 API：列表与详情。

历史是跨会话的，不需要 session_id；只读，不提供创建/删除。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from stat_agent import llm_client

from .envelope import ApiError, ok
from .history_interpret import interpret_history
from .history_store import HistoryStore, HistoryStoreError
from .session import PROJECT_ROOT

router = APIRouter(prefix="/api/history", tags=["history"])

HISTORY_ROOT = PROJECT_ROOT / "output" / "history"


class InterpretPayload(BaseModel):
    record_ids: list[str] = Field(default_factory=list)

_ERROR_STATUS = {
    "HISTORY_INVALID_PAGE": 400,
    "HISTORY_INVALID_ID": 400,
    "HISTORY_INDEX_BROKEN": 500,
    "HISTORY_RECORD_BROKEN": 500,
}


def _store() -> HistoryStore:
    return HistoryStore(HISTORY_ROOT)


def _raise(exc: HistoryStoreError) -> None:
    raise ApiError(
        exc.code,
        exc.message,
        _ERROR_STATUS.get(exc.code, 400),
    ) from exc


@router.get("")
def list_history(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    grouped: bool = Query(default=False),
) -> dict:
    """按时间倒序返回历史索引；grouped=true 时按数据实例 A_i 分组。"""
    try:
        store = _store()
        if grouped:
            return ok(store.grouped(limit=limit, offset=offset))
        return ok(store.list(limit=limit, offset=offset))
    except HistoryStoreError as exc:
        _raise(exc)


@router.post("/interpret")
def interpret(payload: InterpretPayload) -> dict:
    """历史解读：1–5 条同一数据集；AI 失败回 503，不伪造文本。"""
    try:
        return ok(interpret_history(payload.record_ids, _store()))
    except HistoryStoreError as exc:
        _raise(exc)
    except llm_client.LLMError as exc:
        raise ApiError("AI_UNAVAILABLE", str(exc), 503) from exc


@router.get("/{record_id}")
def get_history(record_id: str) -> dict:
    """返回单条历史记录；不存在 404。"""
    try:
        record = _store().get(record_id)
    except HistoryStoreError as exc:
        _raise(exc)
    if record is None:
        raise ApiError("HISTORY_NOT_FOUND", "没有这条历史记录。", 404)
    return ok(record)
