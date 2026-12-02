# -*- coding: utf-8 -*-
"""两变量相关卡的事实层：成对样本、两列描述统计、前提所需事实与两个相关系数。

只做计算，不判定、不选方法；判定在 `rules.py`，结果块在后续模块。
契约：`docs/01_contracts/任务卡契约/两变量相关.md`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ... import stats


@dataclass
class CorrFacts:
    """一张关系卡方案所需的全部事实；数字都来自成对完整样本。"""

    x_name: str
    y_name: str
    x_type: str
    y_type: str
    n_total: int
    n_pairs: int
    excluded_pair_missing: int
    missing_pair_rate: float
    x: dict
    y: dict
    skew_x: float
    skew_y: float
    outlier_x: float
    outlier_y: float
    outlier_rule_x: str
    outlier_rule_y: str
    normality_x: float | None
    normality_y: float | None
    normality_test_x: str
    normality_test_y: str
    ties_x: float
    ties_y: float
    r_pearson: float | None
    r_spearman: float | None
    linearity_gap: float | None
    notes: list[str] = field(default_factory=list)
    excluded_pair_missing_native: int = 0
    excluded_pair_missing_sentinel: int = 0
    sentinel_converted: dict[str, int] = field(default_factory=dict)

    @property
    def max_abs_skew(self) -> float:
        return max(abs(self.skew_x), abs(self.skew_y))

    @property
    def max_outlier_rate(self) -> float:
        return max(self.outlier_x, self.outlier_y)

    @property
    def has_count_column(self) -> bool:
        return "count" in (self.x_type, self.y_type)

    def as_dict(self) -> dict:
        return {
            "x": self.x_name,
            "y": self.y_name,
            "x_type": self.x_type,
            "y_type": self.y_type,
            "n_total": self.n_total,
            "n_pairs": self.n_pairs,
            "excluded_pair_missing": self.excluded_pair_missing,
            "excluded_pair_missing_native": self.excluded_pair_missing_native,
            "excluded_pair_missing_sentinel": self.excluded_pair_missing_sentinel,
            "sentinel_converted": dict(self.sentinel_converted),
            "missing_pair_rate": self.missing_pair_rate,
            "skew_x": self.skew_x,
            "skew_y": self.skew_y,
            "outlier_x": self.outlier_x,
            "outlier_y": self.outlier_y,
            "outlier_rule_x": self.outlier_rule_x,
            "outlier_rule_y": self.outlier_rule_y,
            "normality_x": self.normality_x,
            "normality_y": self.normality_y,
            "normality_test_x": self.normality_test_x,
            "normality_test_y": self.normality_test_y,
            "ties_x": self.ties_x,
            "ties_y": self.ties_y,
            "r_pearson": self.r_pearson,
            "r_spearman": self.r_spearman,
            "linearity_gap": self.linearity_gap,
            "descriptive_x": self.x,
            "descriptive_y": self.y,
            "notes": list(self.notes),
        }


def _ties_ratio(values: np.ndarray) -> float:
    """并列比例 = 1 − 唯一值数 / 样本量。"""
    if len(values) == 0:
        return 0.0
    return float(1 - np.unique(values).size / len(values))


def build_corr_facts(
    x_values,
    y_values,
    *,
    x_name: str,
    y_name: str,
    x_type: str,
    y_type: str,
    n_total: int | None = None,
    excluded_pair_missing_native: int | None = None,
    excluded_pair_missing_sentinel: int = 0,
    sentinel_converted: dict[str, int] | None = None,
) -> CorrFacts:
    """成对完整取样并计算事实；不抛异常，退化场景写进 notes。

    A 阶段已把 x/y 的哨兵码转成 NaN，调用方把原生/哨兵拆分传入；
    不传时按“全部是原生缺失”处理，保持旧的直接调用行为。
    """
    a, b = stats.pair_arrays(x_values, y_values)
    total = int(n_total) if n_total is not None else int(len(a))
    n_pairs = int(len(a))
    notes: list[str] = []
    excluded = max(total - n_pairs, 0)
    native_missing = (
        excluded if excluded_pair_missing_native is None
        else int(excluded_pair_missing_native)
    )
    sentinel_missing = int(excluded_pair_missing_sentinel)

    desc_x = stats.descriptive(a)
    desc_y = stats.descriptive(b)
    out_x, rule_x, _ = stats.outlier_rate(a)
    out_y, rule_y, _ = stats.outlier_rate(b)
    norm_x, test_x = stats.normality_p(a)
    norm_y, test_y = stats.normality_p(b)

    r_pearson = stats.pearson_corr(a, b)["estimate"]
    r_spearman = stats.spearman_corr(a, b)["estimate"]
    gap = (
        abs(float(r_pearson) - float(r_spearman))
        if r_pearson is not None and r_spearman is not None
        else None
    )

    if n_pairs < 3:
        notes.append("成对样本少于 3 对，无法计算相关")
    if n_pairs < total:
        notes.append(f"成对缺失 {total - n_pairs} 对")
    if sentinel_missing:
        notes.append(f"其中哨兵转缺失 {sentinel_missing} 对")

    return CorrFacts(
        x_name=x_name,
        y_name=y_name,
        x_type=x_type,
        y_type=y_type,
        n_total=total,
        n_pairs=n_pairs,
        excluded_pair_missing=excluded,
        excluded_pair_missing_native=native_missing,
        excluded_pair_missing_sentinel=sentinel_missing,
        sentinel_converted=dict(sentinel_converted or {}),
        missing_pair_rate=((total - n_pairs) / total) if total else 0.0,
        x=desc_x,
        y=desc_y,
        skew_x=float(desc_x.get("skewness") or 0.0),
        skew_y=float(desc_y.get("skewness") or 0.0),
        outlier_x=float(out_x),
        outlier_y=float(out_y),
        outlier_rule_x=rule_x,
        outlier_rule_y=rule_y,
        normality_x=norm_x,
        normality_y=norm_y,
        normality_test_x=test_x,
        normality_test_y=test_y,
        ties_x=_ties_ratio(a),
        ties_y=_ties_ratio(b),
        r_pearson=float(r_pearson) if r_pearson is not None else None,
        r_spearman=float(r_spearman) if r_spearman is not None else None,
        linearity_gap=gap,
        notes=notes,
    )
