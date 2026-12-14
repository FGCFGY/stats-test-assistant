# -*- coding: utf-8 -*-
"""进程内会话：单表数据、文件路径、当前 A 与下游产物。

进程重启即失效，不落盘；统计口径仍由 stat_agent 决定，本模块只保存状态。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from stat_agent.models import AnalysisContext, SentinelConfig

from .envelope import ApiError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 进程内会话的保留策略：过期或过多的会话先清理，避免长时间运行越积越多
SESSION_TTL = timedelta(hours=2)
MAX_SESSIONS = 50


@dataclass
class Session:
    """一次会话：raw_df 只读，df 是按已应用去重口径处理后的工作数据。"""

    session_id: str
    raw_df: pd.DataFrame
    df: pd.DataFrame
    path: Path
    encoding: str
    context: AnalysisContext
    created_at: datetime = field(default_factory=datetime.now)

    # 已应用的 A 配置（与 context.preprocess_config 同步，便于生成完整入参）
    target: str | None = None
    positive: Any = None
    sentinel_config: SentinelConfig = field(default_factory=SentinelConfig)
    type_overrides: dict[str, str] = field(default_factory=dict)
    type_override_sources: dict[str, str] = field(default_factory=dict)
    type_suggestions: dict[str, str] = field(default_factory=dict)

    # 去重口径
    dedup_mode: str = "keep"
    duplicate_id_column: str | None = None
    duplicate_count: int = 0
    duplicate_removed: int = 0
    excluded_duplicates: int = 0

    # 分析选择（不属于 A）
    intent: str | None = None
    group: str | None = None
    variable: str | None = None
    analysis_request: Any = None

    # 下游产物：A 一变就清空
    prepared: Any = None
    analysis_response: Any = None
    result: Any = None
    panel: Any = None
    evidence_paths: dict[str, Path] = field(default_factory=dict)
    evidence_error: str = ""
    prepared_corr: Any = None
    corr_run: Any = None
    prepared_prop: Any = None
    prop_run: Any = None
    prop_panel: Any = None
    prepared_missing: Any = None
    missing_run: Any = None

    def reset_downstream(self) -> None:
        """A 变更后调用：旧方案、结果、面板与证据全部失效。"""
        self.prepared = None
        self.analysis_response = None
        self.result = None
        self.panel = None
        self.evidence_paths = {}
        self.evidence_error = ""
        self.prepared_corr = None
        self.corr_run = None
        self.prepared_prop = None
        self.prop_run = None
        self.prop_panel = None
        self.prepared_missing = None
        self.missing_run = None


_SESSIONS: dict[str, Session] = {}


def _purge_sessions(now: datetime) -> None:
    """删除过期会话；超过上限时按创建时间淘汰最旧的。"""
    for key, item in list(_SESSIONS.items()):
        if now - item.created_at > SESSION_TTL:
            _SESSIONS.pop(key, None)
    overflow = len(_SESSIONS) - MAX_SESSIONS + 1
    if overflow > 0:
        oldest = sorted(_SESSIONS.values(), key=lambda item: item.created_at)[:overflow]
        for item in oldest:
            _SESSIONS.pop(item.session_id, None)


def create_session(
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
    path: Path,
    encoding: str,
    context: AnalysisContext,
) -> Session:
    now = datetime.now()
    _purge_sessions(now)
    session_id = uuid.uuid4().hex[:12]
    session = Session(
        session_id=session_id,
        raw_df=raw_df,
        df=df,
        path=Path(path),
        encoding=encoding,
        context=context,
        created_at=now,
    )
    _SESSIONS[session_id] = session
    return session


def get_session(session_id: str) -> Session:
    session = _SESSIONS.get(session_id)
    if session is None:
        raise ApiError(
            "SESSION_NOT_FOUND",
            f"会话不存在或已失效，请重新上传数据：{session_id}",
            404,
        )
    return session


def clear_sessions() -> None:
    """测试用：清空所有会话。"""
    _SESSIONS.clear()
