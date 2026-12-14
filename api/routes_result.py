# -*- coding: utf-8 -*-
"""结果路由：执行检验、写证据包、稳健性面板与证据下载。"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import threading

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
from stat_agent.cards.missing_profile.card import (
    run_missing_profile,
    write_missing_evidence,
)
from stat_agent.cards.prop_one_group.card import (
    build_prop_panel,
    run_prop,
    write_prop_evidence,
)
from stat_agent.evidence import write_evidence
from stat_agent.fragility import evaluate_at_alpha
from stat_agent.panel import MEAN_DIFF_PANEL_SPEC, PanelCaliber
from stat_agent.service import run_analysis, run_panel

from . import jobs
from .envelope import ApiError, ok
from .history_records import save_history
from .history_store import HistoryStore
from .schemas import AlphaPayload, PanelPayload, RunPayload
from .serializers import (
    alpha_evaluation_summary,
    corr_result_summary,
    missing_result_summary,
    panel_options_summary,
    panel_summary,
    prop_result_summary,
    result_summary,
)
from .session import PROJECT_ROOT, get_session

router = APIRouter(prefix="/api/sessions", tags=["result"])

OUTPUT_ROOT = PROJECT_ROOT / "output" / "api_runs"


def _evidence_dir(suffix: str = "mean_diff") -> Path:
    """每次运行一个新目录；历史证据只增不删。"""
    return OUTPUT_ROOT / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{suffix}"


def _history_store() -> HistoryStore:
    """历史目录与证据目录同级：output/history。"""
    return HistoryStore(OUTPUT_ROOT.parent / "history")


def _mean_panel_snapshot(session, prepared) -> tuple[dict | None, str | None]:
    if session.analysis_request is None:
        return None, "缺少分析请求，无法生成面板快照"
    try:
        default = MEAN_DIFF_PANEL_SPEC.default_caliber
        response = run_panel(
            session.analysis_request,
            prepared,
            caliber=default,
            spec=MEAN_DIFF_PANEL_SPEC,
        )
        summary = panel_summary(response, MEAN_DIFF_PANEL_SPEC)
        summary["run"]["methods"] = _attach_crit(
            summary["run"]["methods"], response.run
        )
        return summary, None
    except Exception as exc:
        return None, f"面板快照失败：{exc}"


def _corr_panel_snapshot(prepared) -> tuple[dict | None, str | None]:
    try:
        return build_corr_panel(prepared, "keep", "keep"), None
    except Exception as exc:
        return None, f"面板快照失败：{exc}"


def _prop_panel_snapshot(prepared) -> tuple[dict | None, str | None]:
    try:
        return {
            "precision": build_prop_panel(prepared, mode="precision"),
            "coverage": build_prop_panel(prepared, mode="coverage"),
        }, None
    except Exception as exc:
        return None, f"面板快照失败：{exc}"


@router.post("/{session_id}/run")
def run(session_id: str, payload: RunPayload) -> dict:
    """慢阶段：执行检验；只有 verified 才写正式证据包。"""
    return _execute_run(session_id, payload)


@router.post("/{session_id}/run/jobs")
def start_run_job(session_id: str, payload: RunPayload) -> dict:
    """异步版：立即返回 job_id，前端轮询 /api/jobs/{job_id} 拿真实进度。"""
    get_session(session_id)
    job = jobs.create()
    worker = threading.Thread(
        target=_run_job_worker,
        args=(job["job_id"], session_id, payload),
        daemon=True,
    )
    worker.start()
    return ok({"job_id": job["job_id"]})


def _run_job_worker(job_id: str, session_id: str, payload: RunPayload) -> None:
    def progress_callback(stage: str, done: int, total: int) -> None:
        jobs.report(job_id, stage, done, total)

    jobs.report(job_id, "prepare", 0, 1)
    try:
        data = _execute_run(session_id, payload, progress_callback)
    except ApiError as exc:
        jobs.fail(job_id, exc.code, exc.message, exc.status_code)
    except Exception as exc:  # noqa: BLE001
        jobs.fail(job_id, "JOB_FAILED", f"计算失败：{exc}", 500)
    else:
        # _execute_run 返回统一信封；任务里只存内层 data，避免前端拿到嵌套信封
        payload_data = data.get("data") if isinstance(data, dict) and data.get("ok") else data
        jobs.finish(job_id, payload_data)


def _execute_run(session_id: str, payload: RunPayload, progress_callback=None) -> dict:
    session = get_session(session_id)
    if session.intent == "quality":
        return _run_missing(session, payload)
    if session.intent == "risk":
        return _run_prop(session, payload)
    if session.intent == "relation":
        return _run_corr(session, payload, progress_callback)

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
        progress_callback=progress_callback,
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
    summary = result_summary(response, evidence_paths, evidence_error)
    if status == "verified":
        panel_snapshot, panel_error = _mean_panel_snapshot(session, prepared)
        summary["history"] = save_history(
            session,
            summary,
            result.card_id,
            panel_snapshot=panel_snapshot,
            panel_error=panel_error,
            store=_history_store(),
        )
    return ok(summary)


@router.get("/{session_id}/result")
def read_result(session_id: str) -> dict:
    """刷新结果页用：返回最近一次结果；方案被 A 变更清空后 404。"""
    session = get_session(session_id)
    if session.intent == "quality":
        if session.missing_run is None:
            raise ApiError("RESULT_NOT_FOUND", "还没有可展示的结果，请先计算。", 404)
        return ok(
            missing_result_summary(
                session.missing_run, session.evidence_paths, session.evidence_error
            )
        )
    if session.intent == "risk":
        if session.prop_run is None:
            raise ApiError("RESULT_NOT_FOUND", "还没有可展示的结果，请先计算。", 404)
        return ok(
            prop_result_summary(
                session.prop_run, session.evidence_paths, session.evidence_error
            )
        )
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
    if session.intent == "quality":
        raise ApiError(
            "PANEL_UNAVAILABLE",
            "缺失率与模式卡没有探索性面板。",
            400,
        )
    if session.intent == "risk":
        return ok({
            "modes": [
                {"value": "precision", "label": "精度曲线"},
                {"value": "coverage", "label": "覆盖模拟（原理演示）"},
            ],
            "default": {
                "mode": "precision",
                "sim_n": 100,
                "seed": 42,
                "replicates": 100,
            },
            "ranges": {
                "sim_n": [10, 500],
                "true_p": [0.001, 0.999],
            },
            "help": "面板只做展示与教学，不改变主结论，不进入正式证据包。",
        })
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


def _run_corr(session, payload: RunPayload, progress_callback=None) -> dict:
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

    run = run_corr(prepared, user_choices=payload.user_choices or None, progress_callback=progress_callback)
    evidence_paths: dict[str, Path] = {}
    evidence_error = ""
    if run.status == "verified":
        try:
            evidence_paths = write_corr_evidence(
                run, prepared, _evidence_dir("corr_two_vars")
            )
        except Exception as exc:  # 证据写不进去不能把已算出的结论一起废掉
            evidence_error = f"证据写入失败：{exc}"
    session.corr_run = run
    session.evidence_paths = evidence_paths
    session.evidence_error = evidence_error
    summary = corr_result_summary(run, evidence_paths, evidence_error)
    if run.status == "verified":
        panel_snapshot, panel_error = _corr_panel_snapshot(prepared)
        summary["history"] = save_history(
            session,
            summary,
            "corr_two_vars",
            panel_snapshot=panel_snapshot,
            panel_error=panel_error,
            store=_history_store(),
        )
    return ok(summary)


def _missing_context(session) -> dict:
    try:
        context = asdict(session.context)
    except TypeError:
        context = {}
    try:
        sentinel = asdict(session.sentinel_config)
    except TypeError:
        sentinel = {}
    context.update({
        "dedup_mode": session.dedup_mode,
        "excluded_duplicates": session.excluded_duplicates,
        "n_total_raw": len(session.raw_df),
        "sentinel_enabled": bool(session.sentinel_config.enabled),
        "sentinel_config": sentinel,
    })
    return context


def _run_missing(session, payload: RunPayload) -> dict:
    """质量卡执行：run_missing_profile → 写证据（仅 verified）。"""
    facts = session.prepared_missing
    if facts is None:
        raise ApiError("PREPARED_REQUIRED", "请先生成方案再计算。", 400)
    run = run_missing_profile(
        facts,
        _missing_context(session),
        payload.user_choices or None,
    )
    if run.run_status == "blocked":
        session.missing_run = None
        session.evidence_paths = {}
        session.evidence_error = ""
        return ok({
            "status": None,
            "run_status": "blocked",
            "block_reason": run.block_reason,
            "evidence": {"available": False, "files": []},
        })

    evidence_paths: dict[str, Path] = {}
    evidence_error = ""
    if run.status == "verified":
        try:
            evidence_paths = write_missing_evidence(
                run, _evidence_dir("missing_profile")
            )
        except Exception as exc:
            evidence_error = f"证据写入失败：{exc}"
    session.missing_run = run
    session.evidence_paths = evidence_paths
    session.evidence_error = evidence_error
    summary = missing_result_summary(run, evidence_paths, evidence_error)
    if run.status == "verified":
        summary["history"] = save_history(
            session,
            summary,
            "missing_profile",
            panel_snapshot=None,
            panel_error=None,
            store=_history_store(),
        )
    return ok(summary)


def _run_prop(session, payload: RunPayload) -> dict:
    """比例卡执行：run_prop → 写证据（仅 verified）。"""
    prepared = session.prepared_prop
    if prepared is None:
        raise ApiError("PREPARED_REQUIRED", "请先生成方案再计算。", 400)
    if prepared.blocked:
        return ok({
            "status": None,
            "run_status": "blocked",
            "block_reason": prepared.block_reason or "当前方案被阻断",
            "evidence": {"available": False, "files": []},
        })

    try:
        run = run_prop(prepared, user_choices=payload.user_choices or None)
    except ValueError as exc:
        raise ApiError("RUN_INVALID", str(exc), 400) from exc

    evidence_paths: dict[str, Path] = {}
    evidence_error = ""
    if run.status == "verified":
        try:
            evidence_paths = write_prop_evidence(
                run, prepared, _evidence_dir("prop_one_group")
            )
        except Exception as exc:  # 证据写不进去不能把已算出的结论一起废掉
            evidence_error = f"证据写入失败：{exc}"
    session.prop_run = run
    session.evidence_paths = evidence_paths
    session.evidence_error = evidence_error
    summary = prop_result_summary(run, evidence_paths, evidence_error)
    if run.status == "verified":
        panel_snapshot, panel_error = _prop_panel_snapshot(prepared)
        summary["history"] = save_history(
            session,
            summary,
            "prop_one_group",
            panel_snapshot=panel_snapshot,
            panel_error=panel_error,
            store=_history_store(),
        )
    return ok(summary)


def _panel_prop(session, payload: PanelPayload) -> dict:
    prepared = session.prepared_prop
    if prepared is None:
        raise ApiError("PREPARED_REQUIRED", "请先生成方案。", 400)
    if prepared.blocked:
        raise ApiError("PANEL_UNAVAILABLE", "方案被阻断，无法生成稳健性面板。", 400)
    try:
        panel = build_prop_panel(
            prepared,
            mode=payload.mode or "precision",
            true_p=payload.true_p,
            sim_n=payload.sim_n if payload.sim_n is not None else 100,
            seed=payload.seed if payload.seed is not None else 42,
            replicates=(
                payload.replicates if payload.replicates is not None else 100
            ),
            hypothetical_n=payload.hypothetical_n,
        )
    except ValueError as exc:
        raise ApiError("PANEL_PARAM_INVALID", str(exc), 400) from exc
    session.prop_panel = panel
    return ok(panel)


@router.post("/{session_id}/panel")
def panel(session_id: str, payload: PanelPayload) -> dict:
    """按 C 口径重算稳健性面板；不进正式证据包。"""
    session = get_session(session_id)
    if session.intent == "quality":
        raise ApiError(
            "PANEL_UNAVAILABLE",
            "缺失率与模式卡没有探索性面板。",
            400,
        )
    if session.intent == "risk":
        return _panel_prop(session, payload)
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
