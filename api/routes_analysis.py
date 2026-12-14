# -*- coding: utf-8 -*-
"""意图与方案路由：只做选择与编排，事实、前提、方法选择仍由 stat_agent 决定。"""

from __future__ import annotations

from fastapi import APIRouter

from stat_agent.cards.corr_two_vars.card import CorrOptions, prepare_corr
from stat_agent.cards.missing_profile.facts import compute_missing_facts
from stat_agent.cards.prop_one_group.card import PropOptions, prepare_prop
from stat_agent.cards.prop_one_group.facts import build_levels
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
from .serializers import (
    prepared_corr_summary,
    prepared_missing_summary,
    prepared_prop_summary,
    prepared_summary,
)
from .session import get_session

router = APIRouter(prefix="/api/sessions", tags=["analysis"])

SUPPORTED_INTENTS = ("compare", "relation", "risk", "quality")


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


def _is_zero_one(value) -> bool:
    try:
        return float(value) in (0.0, 1.0)
    except (TypeError, ValueError):
        return False


def _binary_candidates(session) -> list[dict]:
    """单组比例候选：binary，或 constant 且唯一值为 0/1。"""
    context = session.context
    profiles = [
        profile for profile in context.columns
        if profile.inferred_type in {"binary", "constant"}
    ]
    if not profiles:
        return []
    names = [profile.name for profile in profiles]
    analysis_df, _ = apply_sentinel_to_missing(
        session.df, session.sentinel_config, names
    )
    target_column = context.target.column
    positive = context.target.positive_value
    candidates: list[dict] = []
    for profile in profiles:
        series = analysis_df[profile.name]
        valid = series.dropna()
        if valid.empty:
            continue
        if profile.inferred_type == "constant":
            if not all(_is_zero_one(value) for value in valid.unique()):
                continue
        levels = build_levels(series, binary_domain=True)
        if not levels:
            continue
        default_index = None
        if profile.name == target_column:
            for item in levels:
                if str(item["value"]) == str(positive):
                    default_index = item["index"]
                    break
        else:
            for item in levels:
                if item["value"] in (1, True) or str(item["value"]) == "1":
                    default_index = item["index"]
                    break
        candidates.append({
            "name": profile.name,
            "type": profile.inferred_type,
            "levels": levels,
            "default_event_level_index": default_index,
            "missing_rate": float(series.isna().mean()),
            "n_unique": int(valid.nunique()),
            "is_target": profile.name == target_column,
            "is_constant": profile.inferred_type == "constant" or valid.nunique() <= 1,
        })
    return candidates


def _quality_columns(session) -> list[dict]:
    """质量卡候选：全部列；缺失率按哨兵转换后的工作数据计算。"""
    context = session.context
    profiles = list(context.columns)
    if not profiles:
        return []
    names = [profile.name for profile in profiles]
    analysis_df, _ = apply_sentinel_to_missing(
        session.df, session.sentinel_config, names
    )
    n_after = len(analysis_df)
    target = context.target.column
    rows: list[dict] = []
    for profile in profiles:
        series = analysis_df[profile.name]
        n_missing = int(series.isna().sum())
        rows.append({
            "name": profile.name,
            "type": profile.inferred_type,
            "missing_rate": n_missing / n_after if n_after else 0.0,
            "n_missing": n_missing,
            "n_unique": int(series.dropna().nunique()),
            "is_target": profile.name == target,
            "is_id": bool(profile.is_id_candidate),
            "is_constant": (
                profile.inferred_type == "constant" or bool(profile.is_constant)
            ),
            "default_selected": True,
        })
    return rows


@router.post("/{session_id}/intent")
def choose_intent(session_id: str, payload: IntentPayload) -> dict:
    """选择分析意图；本期只开放「两组比较」。"""
    session = get_session(session_id)
    if payload.intent not in SUPPORTED_INTENTS:
        raise ApiError(
            "INTENT_UNSUPPORTED",
            "当前已开放「比较」「关系」「比例与风险」「质量」；后续任务卡按清单逐步增加。",
            400,
        )
    if session.intent != payload.intent:
        session.reset_downstream()
    session.intent = payload.intent
    return ok({"intent": payload.intent})


@router.get("/{session_id}/variables")
def read_variables(session_id: str) -> dict:
    """按意图返回候选：比较卡给分组 + 变量，关系卡给两列变量，比例卡给二分类列。"""
    session = get_session(session_id)
    if session.intent == "quality":
        columns = _quality_columns(session)
        if not columns:
            raise ApiError(
                "NO_QUALITY_COLUMN",
                "当前表没有可检查的列。",
                400,
            )
        return ok({
            "intent": "quality",
            "quality_columns": columns,
            "default_columns": [item["name"] for item in columns],
            "target": session.context.target.column,
        })
    if session.intent == "risk":
        candidates = _binary_candidates(session)
        if not candidates:
            raise ApiError(
                "NO_BINARY_CANDIDATE",
                "没有可用的二分类列；请回数据页把目标列或事件列改为 binary。",
                400,
            )
        default_column = next(
            (item["name"] for item in candidates if item["is_target"]),
            candidates[0]["name"],
        )
        return ok({
            "intent": "risk",
            "binary_candidates": candidates,
            "default_column": default_column,
        })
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
    if session.intent == "quality":
        return _prepare_missing(session, payload)
    if session.intent == "risk":
        return _prepare_prop(session, payload)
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
    if session.intent == "quality":
        if session.prepared_missing is None:
            raise ApiError("PREPARED_NOT_FOUND", "还没有生成方案，请先选择检查列。", 404)
        return ok(prepared_missing_summary(session.prepared_missing))
    if session.intent == "risk":
        if session.prepared_prop is None:
            raise ApiError("PREPARED_NOT_FOUND", "还没有生成方案，请先选择事件列。", 404)
        return ok(prepared_prop_summary(session.prepared_prop))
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


def _prepare_missing(session, payload: PreparePayload) -> dict:
    """质量卡方案：选中列 → 哨兵/缺失事实 → 行模式 / complete-case。"""
    columns = [str(item) for item in (payload.columns or [])]
    columns = list(dict.fromkeys(columns))
    if not columns:
        raise ApiError("INVALID_SELECTION", "至少选择 1 列。", 400)
    known = {profile.name for profile in session.context.columns}
    unknown = [name for name in columns if name not in known]
    if unknown:
        raise ApiError(
            "INVALID_SELECTION",
            f"未知列：{', '.join(unknown)}",
            400,
        )

    analysis_df, _ = apply_sentinel_to_missing(
        session.df, session.sentinel_config, columns
    )
    native_missing = {
        name: int(session.df[name].isna().sum()) for name in columns
    }
    types = {
        profile.name: profile.inferred_type
        for profile in session.context.columns
    }
    id_columns = {
        profile.name
        for profile in session.context.columns
        if profile.is_id_candidate
    }
    constant_columns = {
        profile.name
        for profile in session.context.columns
        if profile.is_constant or profile.inferred_type == "constant"
    }
    try:
        facts = compute_missing_facts(
            analysis_df,
            columns,
            column_types=types,
            target=session.context.target.column,
            id_columns=id_columns,
            constant_columns=constant_columns,
            native_missing=native_missing,
            n_total_raw=len(session.raw_df),
            excluded_duplicates=session.excluded_duplicates,
            top_k=10,
        )
    except ValueError as exc:
        raise ApiError("INVALID_SELECTION", str(exc), 400) from exc

    session.prepared_missing = facts
    session.missing_run = None
    session.evidence_paths = {}
    session.evidence_error = ""
    return ok(prepared_missing_summary(facts))


def _prepare_prop(session, payload: PreparePayload) -> dict:
    """比例卡方案：二分类列 → 哨兵/缺失拆分 → 事实 / 前提 / 固定 Wilson。"""
    if not payload.column:
        raise ApiError("INVALID_SELECTION", "请选择事件列。", 400)
    candidates = {item["name"] for item in _binary_candidates(session)}
    if payload.column not in candidates:
        raise ApiError(
            "INVALID_SELECTION",
            f"事件列 {payload.column} 不在候选里。",
            400,
        )
    if payload.event_level_index is None:
        raise ApiError("INVALID_SELECTION", "请选择事件水平。", 400)

    analysis_df, sentinel_converted = apply_sentinel_to_missing(
        session.df, session.sentinel_config, [payload.column]
    )
    native_missing = session.df[payload.column].isna()
    missing_after = analysis_df[payload.column].isna()
    sentinel_missing = missing_after & ~native_missing
    sample_extra = {
        "missing_native": int(native_missing.sum()),
        "missing_sentinel": int(sentinel_missing.sum()),
        "sentinel_converted": sentinel_converted,
    }
    signals = detect_independence(session.df, session.context)
    independence = {
        "id_duplicate_rate": signals.id_duplicate_rate,
        "has_datetime": bool(signals.time_column_candidates),
    }
    try:
        prepared = prepare_prop(
            analysis_df,
            session.context,
            payload.column,
            payload.event_level_index,
            PropOptions(),
            independence,
            sample_extra,
        )
    except ValueError as exc:
        raise ApiError("INVALID_SELECTION", str(exc), 400) from exc

    session.prepared_prop = prepared
    session.prop_run = None
    session.prop_panel = None
    session.evidence_paths = {}
    session.evidence_error = ""
    return ok(prepared_prop_summary(prepared))
