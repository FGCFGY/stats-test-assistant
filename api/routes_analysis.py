# -*- coding: utf-8 -*-
"""意图与方案路由：只做选择与编排，事实、前提、方法选择仍由 stat_agent 决定。"""

from __future__ import annotations

from fastapi import APIRouter

from stat_agent.cards.corr_two_vars.card import CorrOptions, prepare_corr
from stat_agent.data_layer import (
    DataLayerError,
    apply_sentinel_to_missing,
    detect_independence,
)
from stat_agent.llm_client import is_configured
from stat_agent.models import AnalysisContext, ColumnProfile
from stat_agent.service import AnalysisRequest, prepare_analysis

from .envelope import ApiError, ok
from .schemas import IntentPayload, PreparePayload
from .serializers import prepared_corr_summary, prepared_summary
from .session import get_session

router = APIRouter(prefix="/api/sessions", tags=["analysis"])

SUPPORTED_INTENTS = ("compare", "relation")


def _group_candidates(context: AnalysisContext) -> list[dict]:
    return [item for item in context.group_candidates if item["allowed_for_mean"]]


def _variable_candidates(context: AnalysisContext) -> list[ColumnProfile]:
    target = context.target.column
    return [
        profile for profile in context.columns
        if profile.inferred_type in {"continuous", "count"}
        and not profile.is_id_candidate
        and not profile.is_constant
        and profile.name != target
    ]


@router.post("/{session_id}/intent")
def choose_intent(session_id: str, payload: IntentPayload) -> dict:
    """选择分析意图；本期只开放「两组比较」。"""
    session = get_session(session_id)
    if payload.intent not in SUPPORTED_INTENTS:
        raise ApiError(
            "INTENT_UNSUPPORTED",
            "当前只开放「两组比较」；关系、比例与风险、质量将在后续开放。",
            400,
        )
    if session.intent != payload.intent:
        session.reset_downstream()
    session.intent = payload.intent
    return ok({"intent": payload.intent})


@router.get("/{session_id}/variables")
def read_variables(session_id: str) -> dict:
    """按意图返回候选：比较卡给分组 + 变量，关系卡给两列变量。"""
    session = get_session(session_id)
    if session.intent == "relation":
        pairs = _variable_candidates(session.context)
        if len(pairs) < 2:
            raise ApiError("NO_PAIR_CANDIDATE", "至少需要两个连续或计数列才能做相关。", 400)
        payload = [
            {
                "name": profile.name,
                "type": profile.inferred_type,
                "missing_rate": profile.missing_rate,
                "n_unique": profile.n_unique,
            }
            for profile in pairs
        ]
        return ok({
            "intent": "relation",
            "x_candidates": payload,
            "y_candidates": payload,
            "default_x": pairs[0].name,
            "default_y": pairs[1].name,
        })

    groups = _group_candidates(session.context)
    if not groups:
        raise ApiError("NO_GROUP_CANDIDATE", "没有可用的二分类分组列。", 400)
    variables = _variable_candidates(session.context)
    if not variables:
        raise ApiError("NO_VARIABLE_CANDIDATE", "没有可用的连续变量。", 400)

    target = session.context.target.column
    default_group = next(
        (item["column"] for item in groups if item["column"] == target),
        groups[0]["column"],
    )
    return ok({
        "intent": session.intent,
        "group_candidates": groups,
        "variable_candidates": [
            {
                "name": profile.name,
                "type": profile.inferred_type,
                "missing_rate": profile.missing_rate,
                "n_unique": profile.n_unique,
            }
            for profile in variables
        ],
        "default_group": default_group,
        "default_variable": variables[0].name,
    })


@router.post("/{session_id}/prepare")
def prepare(session_id: str, payload: PreparePayload) -> dict:
    """快阶段：样本流、独立性信号、前提检查、方法选择与 B。"""
    session = get_session(session_id)
    if session.intent is None:
        raise ApiError("INTENT_REQUIRED", "请先选择分析意图。", 400)
    if session.intent not in SUPPORTED_INTENTS:
        raise ApiError("INTENT_UNSUPPORTED", "当前意图暂不支持。", 400)
    if session.intent == "relation":
        return _prepare_corr(session, payload)

    group_names = {item["column"] for item in _group_candidates(session.context)}
    if payload.group not in group_names:
        raise ApiError("INVALID_SELECTION", f"分组列 {payload.group} 不在候选里。", 400)
    variable_names = {profile.name for profile in _variable_candidates(session.context)}
    if payload.variable not in variable_names:
        raise ApiError("INVALID_SELECTION", f"被检验变量 {payload.variable} 不在候选里。", 400)

    if payload.use_llm and not is_configured():
        raise ApiError(
            "LLM_NOT_CONFIGURED",
            "未配置模型 Key：请关闭 AI 选方法，改用规则推荐。",
            400,
        )

    request = AnalysisRequest(
        df=session.df,
        context=session.context,
        target=session.context.target.column,
        group=payload.group,
        variable=payload.variable,
        sentinel_config=session.sentinel_config,
        dedup_mode=session.dedup_mode,
        duplicate_id_column=session.duplicate_id_column,
        excluded_duplicates=session.excluded_duplicates,
        n_total_raw=session.context.n_total_raw,
        use_llm=payload.use_llm,
        seed=42,
    )
    try:
        prepared = prepare_analysis(request)
    except (DataLayerError, ValueError) as exc:
        raise ApiError("SELECTION_INVALID", str(exc), 400) from exc

    session.prepared = prepared
    session.analysis_request = request
    session.group = payload.group
    session.variable = payload.variable
    session.result = None
    session.panel = None
    session.evidence_paths = {}

    return ok(prepared_summary(prepared))


@router.get("/{session_id}/prepared")
def read_prepared(session_id: str) -> dict:
    """返回当前方案摘要；方案被 A 变更清空后返回 404。"""
    session = get_session(session_id)
    if session.intent == "relation":
        if session.prepared_corr is None:
            raise ApiError("PREPARED_NOT_FOUND", "还没有生成方案，请先选择变量。", 404)
        return ok(prepared_corr_summary(session.prepared_corr))
    if session.prepared is None:
        raise ApiError("PREPARED_NOT_FOUND", "还没有生成方案，请先选择变量。", 404)
    return ok(prepared_summary(session.prepared))


def _prepare_corr(session, payload: PreparePayload) -> dict:
    """关系卡方案：两列校验 → 独立性证据 → 事实 / 前提 / 推荐方法。"""
    pairs = {profile.name for profile in _variable_candidates(session.context)}
    if not payload.x or not payload.y:
        raise ApiError("INVALID_SELECTION", "请选择两个变量。", 400)
    for name in (payload.x, payload.y):
        if name not in pairs:
            raise ApiError("INVALID_SELECTION", f"变量 {name} 不在候选里。", 400)

    if payload.use_llm and not is_configured():
        raise ApiError(
            "LLM_NOT_CONFIGURED",
            "未配置模型 Key：请关闭 AI 选方法，改用规则推荐。",
            400,
        )

    signals = detect_independence(session.df, session.context)
    independence = {
        "id_duplicate_rate": signals.id_duplicate_rate,
        "has_datetime": bool(signals.time_column_candidates),
    }
    analysis_df, sentinel_converted = apply_sentinel_to_missing(
        session.df, session.sentinel_config, [payload.x, payload.y]
    )
    native_missing = (
        session.df[payload.x].isna() | session.df[payload.y].isna()
    )
    missing_after = (
        analysis_df[payload.x].isna() | analysis_df[payload.y].isna()
    )
    sentinel_missing = missing_after & ~native_missing
    sample_extra = {
        "excluded_pair_missing_native": int(native_missing.sum()),
        "excluded_pair_missing_sentinel": int(sentinel_missing.sum()),
        "sentinel_converted": sentinel_converted,
    }
    try:
        prepared = prepare_corr(
            analysis_df,
            session.context,
            payload.x,
            payload.y,
            CorrOptions(method=payload.method, use_llm=payload.use_llm),
            independence,
            sample_extra=sample_extra,
        )
    except ValueError as exc:
        raise ApiError("SELECTION_INVALID", str(exc), 400) from exc

    session.prepared_corr = prepared
    session.corr_run = None
    session.evidence_paths = {}
    session.evidence_error = ""
    return ok(prepared_corr_summary(prepared))
