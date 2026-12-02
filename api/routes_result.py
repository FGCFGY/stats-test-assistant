# -*- coding: utf-8 -*-
"""结果路由：执行检验、写证据包、稳健性面板与证据下载。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from stat_agent.cards.corr_two_vars.card import (
    ALPHA_GRID,
    OUTLIER_MODES,
    PANEL_METHODS,
    build_corr_panel,
    run_corr,
    write_corr_evidence,
)
from stat_agent.evidence import write_evidence
from stat_agent.fragility import evaluate_at_alpha
from stat_agent.panel import MEAN_DIFF_PANEL_SPEC, PanelCaliber
from stat_agent.service import run_analysis, run_panel

from .envelope import ApiError, ok
from .schemas import AlphaPayload, PanelPayload, RunPayload
from .serializers import (
    alpha_evaluation_summary,
    corr_result_summary,
    panel_options_summary,
    panel_summary,
    result_summary,
)
from .session import PROJECT_ROOT, get_session

router = APIRouter(prefix="/api/sessions", tags=["result"])

OUTPUT_ROOT = PROJECT_ROOT / "output" / "api_runs"


def _evidence_dir() -> Path:
    """每次运行一个新目录；历史证据只增不删。"""
    return OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S_%f}_mean_diff"


@router.post("/{session_id}/run")
def run(session_id: str, payload: RunPayload) -> dict:
    """慢阶段：执行检验；只有 verified 才写正式证据包。"""
    session = get_session(session_id)
    if session.intent == "relation":
        return _run_corr(session, payload)

    prepared = session.prepared
    if prepared is None or session.analysis_request is None:
        raise ApiError("PREPARED_REQUIRED", "请先生成方案再计算。", 400)

    if prepared.block_reason or prepared.method is None:
        return ok({
            "status": None,
            "run_status": "blocked",
            "block_reason": prepared.block_reason or "当前方案被阻断",
            "evidence": {"available": False, "files": []},
        })

    response = run_analysis(
        session.analysis_request,
        prepared=prepared,
        user_choices=payload.user_choices or None,
        give_up_permutation=payload.give_up_permutation,
    )
    result = response.result
    status = result.status if result is not None else "failed"

    if status not in {"verified", "experimental"}:
        session.analysis_response = response
        return ok({
            "status": status,
            "run_status": status,
            "message": "本次计算失败，请重试或修改方案。",
            "evidence": {"available": False, "files": []},
        })

    evidence_paths: dict[str, Path] = {}
    evidence_error = ""
    if status == "verified":
        try:
            evidence_paths = write_evidence(result, _evidence_dir())
        except Exception as exc:  # 证据写不进去不能把已算出的结论一起废掉
            evidence_error = f"证据写入失败：{exc}"
    response.evidence_paths = evidence_paths
    session.analysis_response = response
    session.evidence_paths = evidence_paths
    session.evidence_error = evidence_error
    return ok(result_summary(response, evidence_paths, evidence_error))


@router.get("/{session_id}/result")
def read_result(session_id: str) -> dict:
    """刷新结果页用：返回最近一次结果；方案被 A 变更清空后 404。"""
    session = get_session(session_id)
    if session.intent == "relation":
        if session.corr_run is None:
            raise ApiError("RESULT_NOT_FOUND", "还没有可展示的结果，请先计算。", 404)
        return ok(
            corr_result_summary(
                session.corr_run, session.evidence_paths, session.evidence_error
            )
        )
    response = session.analysis_response
    if response is None or response.result is None:
        raise ApiError("RESULT_NOT_FOUND", "还没有可展示的结果，请先计算。", 404)
    return ok(result_summary(response, session.evidence_paths, session.evidence_error))


@router.get("/{session_id}/panel/options")
def panel_options(session_id: str) -> dict:
    """面板口径选项与默认值，全部来自 PanelSpec。"""
    session = get_session(session_id)
    if session.intent == "relation":
        return ok({
            "alpha_grid": list(ALPHA_GRID),
            "methods": [{"method": key, "label": label} for key, label in PANEL_METHODS],
            "outlier_options": [
                {"value": "keep", "label": "保留离群"},
                {"value": "iqr", "label": "IQR 剔除"},
                {"value": "winsorize", "label": "1%–99% 缩尾"},
            ],
        })
    _require_compare(session)
    return ok(panel_options_summary(MEAN_DIFF_PANEL_SPEC))


def _require_compare(session) -> None:
    """该操作只服务均值卡；关系卡请走探索性面板的 α 网格。"""
    if session.intent == "relation":
        raise ApiError(
            "PANEL_UNAVAILABLE", "关系卡请使用探索性面板的 α 网格，不使用该接口。", 400
        )


def _run_corr(session, payload: RunPayload) -> dict:
    """关系卡执行：方案 → run_corr（含解释）→ 写证据（仅 verified）。"""
    prepared = session.prepared_corr
    if prepared is None:
        raise ApiError("PREPARED_REQUIRED", "请先生成方案再计算。", 400)
    if prepared.blocked:
        return ok({
            "status": None,
            "run_status": "blocked",
            "block_reason": prepared.block_reason or "当前方案被阻断",
            "evidence": {"available": False, "files": []},
        })

    run = run_corr(prepared, user_choices=payload.user_choices or None)
    evidence_paths: dict[str, Path] = {}
    evidence_error = ""
    if run.status == "verified":
        try:
            evidence_paths = write_corr_evidence(run, prepared, _evidence_dir())
        except Exception as exc:  # 证据写不进去不能把已算出的结论一起废掉
            evidence_error = f"证据写入失败：{exc}"
    session.corr_run = run
    session.evidence_paths = evidence_paths
    session.evidence_error = evidence_error
    return ok(corr_result_summary(run, evidence_paths, evidence_error))


@router.post("/{session_id}/panel")
def panel(session_id: str, payload: PanelPayload) -> dict:
    """按 C 口径重算稳健性面板；不进正式证据包。"""
    session = get_session(session_id)
    if session.intent == "relation":
        prepared = session.prepared_corr
        if prepared is None or prepared.method is None:
            raise ApiError("PREPARED_REQUIRED", "请先生成方案。", 400)
        if prepared.blocked:
            raise ApiError("PANEL_UNAVAILABLE", "方案被阻断，无法生成探索性面板。", 400)
        x_mode = payload.x_outlier or "keep"
        y_mode = payload.y_outlier or "keep"
        for mode in (x_mode, y_mode):
            if mode not in OUTLIER_MODES:
                raise ApiError("PANEL_CALIBER_INVALID", f"未知离群口径：{mode}", 400)
        return ok(build_corr_panel(prepared, x_mode, y_mode))
    _require_compare(session)
    prepared = session.prepared
    if prepared is None or session.analysis_request is None:
        raise ApiError("PREPARED_REQUIRED", "请先生成方案。", 400)
    if prepared.block_reason or prepared.method is None:
        raise ApiError("PANEL_UNAVAILABLE", "方案被阻断，无法生成稳健性面板。", 400)

    default = MEAN_DIFF_PANEL_SPEC.default_caliber
    caliber = PanelCaliber(
        missing=payload.missing or default.missing,
        outlier=payload.outlier or default.outlier,
        seed=default.seed,
    )
    try:
        caliber.validate()
    except ValueError as exc:
        raise ApiError("PANEL_CALIBER_INVALID", str(exc), 400) from exc

    response = run_panel(
        session.analysis_request,
        prepared,
        caliber=caliber,
        spec=MEAN_DIFF_PANEL_SPEC,
    )
    session.panel = response
    summary = panel_summary(response, MEAN_DIFF_PANEL_SPEC)
    summary["run"]["methods"] = _attach_crit(summary["run"]["methods"], response.run)
    return ok(summary)


def _attach_crit(methods: list[dict], report) -> list[dict]:
    """给每个方法附上 α 细网格的临界值，前端拖滑轨时无需等待接口即可更新拒绝域。"""
    grid = {method["method_id"]: {} for method in methods}
    for alpha in (round(0.01 * step, 2) for step in range(1, 21)):
        evaluation = evaluate_at_alpha(report, alpha)
        for item in evaluation.methods:
            grid.setdefault(item.method_id, {})[f"{alpha:.2f}"] = {
                "low": item.critical_low,
                "high": item.critical_high,
            }
    for method in methods:
        method["crit"] = grid.get(method["method_id"], {})
    return methods


@router.post("/{session_id}/panel/evaluate")
def evaluate_alpha(session_id: str, payload: AlphaPayload) -> dict:
    """在指定 α 下重判结论；只换拒绝域，不重算 p 值与估计值。"""
    session = get_session(session_id)
    _require_compare(session)
    if session.panel is None:
        raise ApiError("PANEL_REQUIRED", "请先生成稳健性面板。", 400)
    try:
        evaluation = evaluate_at_alpha(session.panel.run, payload.alpha)
    except ValueError as exc:
        raise ApiError("ALPHA_INVALID", str(exc), 400) from exc
    return ok(alpha_evaluation_summary(evaluation))


@router.get("/{session_id}/evidence/{kind}")
def download_evidence(session_id: str, kind: str) -> FileResponse:
    """下载证据文件：report / evidence / data_profile。"""
    session = get_session(session_id)
    path = session.evidence_paths.get(kind)
    if path is None or not Path(path).exists():
        raise ApiError("EVIDENCE_NOT_AVAILABLE", "当前结果没有可下载的证据包。", 404)
    media = "text/markdown" if str(path).endswith(".md") else "application/json"
    return FileResponse(path=path, media_type=media, filename=Path(path).name)
