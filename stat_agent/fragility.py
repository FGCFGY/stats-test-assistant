# -*- coding: utf-8 -*-
"""稳健性面板的显著性水平评估与翻转矩阵。"""

from __future__ import annotations

from . import stats
from .models import (
    AlphaEvaluation,
    AlphaMethodDecision,
    FlipMatrix,
    FlipMatrixRow,
    FragilityReport,
    MethodRun,
)

DECISION_REJECT = "reject"
DECISION_NOT_REJECT = "not_reject"
DECISION_UNAVAILABLE = "unavailable"

DECISION_LABELS = {
    DECISION_REJECT: "拒绝 H0",
    DECISION_NOT_REJECT: "不拒绝 H0",
    DECISION_UNAVAILABLE: "无法判定",
}

DEFAULT_ALPHA_GRID = (0.01, 0.05, 0.10, 0.15, 0.20)


def _validate_alpha(alpha: float) -> float:
    value = float(alpha)
    if not 0 < value < 1:
        raise ValueError("显著性水平必须在 0 与 1 之间")
    return value


def _decision(p_value: float | None, alpha: float) -> str:
    if p_value is None:
        return DECISION_UNAVAILABLE
    return DECISION_REJECT if p_value < alpha else DECISION_NOT_REJECT


def _critical_values(
    method: MethodRun, alpha: float
) -> tuple[float | None, float | None]:
    if method.null_kind == "t":
        return stats.t_critical_values(method.df, alpha, method.standard_error)
    if method.null_kind == "permutation" and method.null_values:
        return stats.percentile_interval(method.null_values, alpha)
    return None, None


def evaluate_at_alpha(report: FragilityReport, alpha: float) -> AlphaEvaluation:
    """在某个显著性水平下重新判定结论；不重算 p 值或估计值。"""
    value = _validate_alpha(alpha)
    decisions: list[AlphaMethodDecision] = []
    for method in report.methods:
        critical_low, critical_high = _critical_values(method, value)
        decisions.append(
            AlphaMethodDecision(
                method_id=method.method_id,
                label=method.label,
                alpha=value,
                estimate=method.estimate,
                p_value=method.p_value,
                critical_low=critical_low,
                critical_high=critical_high,
                decision=_decision(method.p_value, value),
            )
        )

    valid = [item for item in decisions if item.decision != DECISION_UNAVAILABLE]
    reject_count = sum(1 for item in valid if item.decision == DECISION_REJECT)
    not_reject_count = len(valid) - reject_count
    if not valid:
        status = "blocked"
        summary = "当前没有可判定的方法结果。"
    elif reject_count == 0 or reject_count == len(valid):
        status = "stable"
        summary = (
            f"α={value:.2f}：{reject_count} 个方法拒绝 H0，"
            f"{not_reject_count} 个不拒绝；方法之间结论一致。"
        )
    else:
        status = "fragile"
        summary = (
            f"α={value:.2f}：{reject_count} 个方法拒绝 H0，"
            f"{not_reject_count} 个不拒绝；结论对方法选择敏感。"
        )
    return AlphaEvaluation(
        alpha=value,
        methods=decisions,
        reject_count=reject_count,
        not_reject_count=not_reject_count,
        status=status,
        summary=summary,
    )


def build_flip_matrix(
    report: FragilityReport, alpha_grid: list[float] | tuple[float, ...] | None = None
) -> FlipMatrix:
    """生成方法 × 显著性水平的翻转矩阵。"""
    grid = [_validate_alpha(item) for item in (alpha_grid or DEFAULT_ALPHA_GRID)]
    rows: list[FlipMatrixRow] = []
    for method in report.methods:
        rows.append(
            FlipMatrixRow(
                method_id=method.method_id,
                label=method.label,
                flip_point=method.p_value,
                decisions=[_decision(method.p_value, alpha) for alpha in grid],
            )
        )
    flip_points = [row.flip_point for row in rows if row.flip_point is not None]
    if len(set(round(item, 12) for item in flip_points)) <= 1:
        summary = "各方法的翻转点接近，结论对方法选择不敏感。"
    else:
        summary = "各方法的翻转点不同，结论对方法选择敏感。"
    return FlipMatrix(alpha_grid=grid, rows=rows, summary=summary)
