# -*- coding: utf-8 -*-
"""数据与口径页路由：预览、应用 A（settings）、AI 类型建议。

编排顺序与 Streamlit 数据页一致：先去重得到工作数据，再用 build_context 生成 A；
类型建议只回传、不写入 A，应用时按“建议值是否一致”标记来源。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query

from stat_agent import stats
from stat_agent.agents import ALLOWED_COLUMN_TYPES, agent_type_suggest
from stat_agent.data_layer import (
    DataLayerError,
    apply_sentinel_to_missing,
    build_context,
    build_target,
    count_duplicate_rows,
    drop_duplicate_rows,
)
from stat_agent.llm_client import is_configured
from stat_agent.models import SentinelConfig, to_jsonable

from .envelope import ApiError, ok
from .schemas import SettingsPayload
from .serializers import context_summary
from .session import Session, get_session

router = APIRouter(prefix="/api/sessions", tags=["data"])

PAIR_LIMIT = 800


@router.get("/{session_id}/pair")
def read_pair(
    session_id: str,
    x: str = Query(..., description="横轴变量"),
    y: str = Query(..., description="纵轴变量"),
    limit: int = Query(PAIR_LIMIT, ge=50, le=2000),
) -> dict:
    """散点取数：成对完整 + 当前 A，超过上限按等距抽样，保证图与数字同源。"""
    session = get_session(session_id)
    _require_column(session, x, "变量 X")
    _require_column(session, y, "变量 Y")
    if x == y:
        raise ApiError("INVALID_SELECTION", "两个变量不能是同一列。", 400)

    types = {profile.name: profile.inferred_type for profile in session.context.columns}
    for name in (x, y):
        if types.get(name) not in {"continuous", "count"}:
            raise ApiError(
                "TYPE_UNSUPPORTED", f"{name} 不是连续或计数变量，本期不参与相关。", 400
            )

    analysis_df, _ = apply_sentinel_to_missing(
        session.df, session.sentinel_config, [x, y]
    )
    native_missing = session.df[x].isna() | session.df[y].isna()
    missing_after = analysis_df[x].isna() | analysis_df[y].isna()
    sentinel_missing = missing_after & ~native_missing
    a, b = stats.pair_arrays(analysis_df[x].to_numpy(), analysis_df[y].to_numpy())
    n_pairs = int(len(a))
    sampled = n_pairs > limit
    if sampled:
        index = np.linspace(0, n_pairs - 1, limit).round().astype(int)
        a, b = a[index], b[index]
    return ok({
        "x": x,
        "y": y,
        "n_total": int(len(session.df)),
        "n_pairs": n_pairs,
        "excluded_pair_missing": int(missing_after.sum()),
        "excluded_pair_missing_native": int(native_missing.sum()),
        "excluded_pair_missing_sentinel": int(sentinel_missing.sum()),
        "sampled": sampled,
        "n_points": int(len(a)),
        "points": [[float(left), float(right)] for left, right in zip(a, b)],
    })


def _require_column(
    session: Session, name: str | None, label: str, code: str = "INVALID_COLUMN"
) -> None:
    if name is not None and name not in set(str(col) for col in session.raw_df.columns):
        raise ApiError(code, f"{label}的列不存在：{name}", 400)


def _type_payload(df: pd.DataFrame, profiles) -> list[dict]:
    """给类型识别模型的最小信息：只发样例和统计量，不发全量数据。"""
    payload: list[dict] = []
    for item in profiles:
        samples = [str(value)[:40] for value in df[item.name].dropna().unique()[:5]]
        payload.append({
            "column": item.name,
            "dtype": item.dtype_raw,
            "auto_type": item.auto_type,
            "n_unique": item.n_unique,
            "missing_rate": item.missing_rate,
            "sample_values": samples,
        })
    return payload


@router.get("/{session_id}/preview")
def preview(session_id: str, limit: int = 20, ignore_column: str | None = None) -> dict:
    """原始数据预览与重复行计数；预览取原始表，不随去重口径变化。"""
    session = get_session(session_id)
    _require_column(session, ignore_column, "重复判断依据")
    limit = max(1, min(int(limit), 100))

    frame = session.raw_df.head(limit)
    records = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
    return ok({
        "n_total_raw": len(session.raw_df),
        "n_working": len(session.df),
        "limit": limit,
        "columns": [item.name for item in session.context.columns],
        "rows": to_jsonable(records),
        "dtypes": {item.name: item.dtype_raw for item in session.context.columns},
        "duplicates": {
            "full": count_duplicate_rows(session.raw_df),
            "with_ignore": (
                count_duplicate_rows(session.raw_df, [ignore_column])
                if ignore_column
                else None
            ),
            "ignore_column": ignore_column,
        },
    })


@router.get("/{session_id}/targets")
def read_targets(session_id: str) -> dict:
    """二分类目标候选：取值、正负类默认与完整程度，供应用 A 前选择。"""
    session = get_session(session_id)
    df = session.df
    candidates = []
    for profile in session.context.columns:
        if profile.inferred_type in {"id", "datetime", "text", "constant"}:
            continue
        if profile.n_unique != 2:
            continue
        try:
            info = build_target(df, profile.name)
        except DataLayerError:
            continue
        candidates.append({
            "column": profile.name,
            "type": profile.inferred_type,
            "n_total": int(len(df)),
            "n_missing": info.n_missing,
            "positive": {
                "value": info.positive_value,
                "label": info.positive_label,
                "n": info.n_positive,
            },
            "negative": {
                "value": info.negative_value,
                "label": info.negative_label,
                "n": info.n_negative,
            },
        })

    current = session.context.target.column
    candidates.sort(key=lambda item: (item["column"] != current, item["column"]))
    return ok({
        "candidates": candidates,
        "current": {
            "column": current,
            "positive": session.context.target.positive_value,
            "positive_label": session.context.target.positive_label,
            "negative_label": session.context.target.negative_label,
            "n_positive": session.context.target.n_positive,
            "n_negative": session.context.target.n_negative,
            "n_missing": session.context.target.n_missing,
            "confirmed": session.context.target_confirmed,
        },
    })


@router.put("/{session_id}/settings")
def apply_settings(session_id: str, payload: SettingsPayload) -> dict:
    """应用一次完整 A 配置；A 变化时清空下游方案 / 结果 / 面板 / 证据。"""
    session = get_session(session_id)
    raw_df = session.raw_df

    _require_column(session, payload.duplicate_id_column, "重复判断依据")
    _require_column(session, payload.target, "目标列", "TARGET_INVALID")
    for name in list(payload.type_overrides) + list(payload.sentinel_overrides):
        _require_column(session, name, "配置")

    invalid = {
        name: value
        for name, value in payload.type_overrides.items()
        if value not in ALLOWED_COLUMN_TYPES
    }
    if invalid:
        name, value = next(iter(invalid.items()))
        allowed = " / ".join(ALLOWED_COLUMN_TYPES)
        raise ApiError(
            "INVALID_TYPE_OVERRIDE",
            f"列 {name} 的类型 “{value}” 不在允许范围：{allowed}",
            400,
        )

    if payload.target is None and payload.positive is not None:
        raise ApiError("TARGET_INVALID", "指定正类时必须同时指定目标列。", 400)

    ignore = [payload.duplicate_id_column] if payload.duplicate_id_column else None
    duplicate_count = count_duplicate_rows(raw_df, ignore)
    if payload.dedup_mode == "drop":
        working_df, removed = drop_duplicate_rows(raw_df, ignore)
    else:
        working_df, removed = raw_df.copy(), 0

    if payload.sentinel_enabled:
        codes = tuple(payload.sentinel_codes)
        overrides = {
            name: list(value) for name, value in payload.sentinel_overrides.items()
        }
    else:
        codes, overrides = (), {}
    sentinel = SentinelConfig(global_codes=codes, overrides=overrides, enabled=payload.sentinel_enabled)

    type_overrides = dict(payload.type_overrides)
    sources = {
        name: ("llm" if session.type_suggestions.get(name) == value else "user")
        for name, value in type_overrides.items()
    }

    excluded = duplicate_count if payload.dedup_mode == "drop" else 0
    try:
        context = build_context(
            working_df,
            session.path,
            payload.target,
            payload.positive,
            sentinel,
            target_confirmed=payload.target is not None,
            type_overrides=type_overrides,
            type_override_sources=sources,
            dedup_mode=payload.dedup_mode,
            duplicate_id_column=payload.duplicate_id_column,
            excluded_duplicates=excluded,
            n_total_raw=len(raw_df),
        )
    except DataLayerError as exc:
        raise ApiError("TARGET_INVALID", str(exc), 400) from exc

    a_changed = context.dataset_instance_id != session.context.dataset_instance_id
    if a_changed:
        session.reset_downstream()

    session.df = working_df
    session.context = context
    session.target = payload.target
    session.positive = payload.positive
    session.sentinel_config = sentinel
    session.type_overrides = type_overrides
    session.type_override_sources = sources
    session.dedup_mode = payload.dedup_mode
    session.duplicate_id_column = payload.duplicate_id_column
    session.duplicate_count = duplicate_count
    session.duplicate_removed = removed
    session.excluded_duplicates = excluded

    return ok({
        "a_changed": a_changed,
        "context": context_summary(context, session.encoding),
        "dedup": {
            "mode": payload.dedup_mode,
            "duplicate_id_column": payload.duplicate_id_column,
            "duplicate_count": duplicate_count,
            "duplicate_removed": removed,
            "excluded_duplicates": excluded,
            "n_total_raw": len(raw_df),
            "n_working": len(working_df),
        },
    })


@router.post("/{session_id}/types/suggest")
def suggest_types(session_id: str) -> dict:
    """AI 类型建议：只建议，不写入 A；来源在应用时由前端回传后标记。"""
    session = get_session(session_id)
    if not is_configured():
        raise ApiError(
            "LLM_NOT_CONFIGURED",
            "未配置模型 Key：类型识别不可用，可直接手动修改。",
            400,
        )

    suggestions = agent_type_suggest(_type_payload(session.df, session.context.columns))
    if suggestions is None:
        raise ApiError(
            "LLM_FAILED",
            "AI 识别失败，已保留自动类型；可以再试或手动修改。",
            502,
        )

    auto_types = {item.name: item.auto_type for item in session.context.columns}
    changes = {
        name: value
        for name, value in suggestions.items()
        if auto_types.get(name) != value
    }
    session.type_suggestions = changes
    message = (
        f"AI 建议修改 {len(changes)} 列，核对后随「应用数据口径」生效。"
        if changes
        else "AI 认为当前自动类型都合适。"
    )
    return ok({"suggestions": changes, "message": message})
