# -*- coding: utf-8 -*-
"""稳健性面板的样本层：目前只做均值卡的 C 口径（默认 C = B）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import hashlib
import json

import numpy as np
import pandas as pd

from . import stats
from .data_layer import analysis_mask, apply_sentinel_to_missing, resolve_group_pair
from .mean_card import build_method_runs
from .models import AnalysisContext, FragilityReport

MISSING_OPTIONS = ("remove", "mean", "median", "empirical")
OUTLIER_OPTIONS = ("keep", "iqr", "winsorize")


@dataclass(frozen=True)
class PanelCaliber:
    """均值卡的数据轴口径；一次只应该改一个维度。"""

    missing: str = "remove"
    outlier: str = "keep"
    seed: int = 42

    def validate(
        self,
        missing_options: tuple[str, ...] = MISSING_OPTIONS,
        outlier_options: tuple[str, ...] = OUTLIER_OPTIONS,
    ) -> None:
        if self.missing not in missing_options:
            raise ValueError(f"未知缺失口径：{self.missing}")
        if self.outlier not in outlier_options:
            raise ValueError(f"未知离群口径：{self.outlier}")

    def as_dict(self) -> dict:
        return {
            "missing": self.missing,
            "outlier": self.outlier,
            "seed": int(self.seed),
        }


DEFAULT_CALIBER = PanelCaliber()


@dataclass(frozen=True)
class PanelOption:
    value: str
    label: str


@dataclass(frozen=True)
class PanelSpec:
    """一张卡自己的面板配置；方法轴和数据轴都由卡定义。"""

    card_id: str
    method_ids: tuple[str, ...]
    missing_options: tuple[PanelOption, ...]
    outlier_options: tuple[PanelOption, ...]
    default_caliber: PanelCaliber
    iqr_multiplier: float = 1.5
    winsorize_lower: float = 1.0
    winsorize_upper: float = 99.0
    empirical_draws: int = 1
    caliber_help: str = ""

    def validate_caliber(self, caliber: PanelCaliber) -> None:
        missing_values = tuple(item.value for item in self.missing_options)
        outlier_values = tuple(item.value for item in self.outlier_options)
        caliber.validate(missing_values, outlier_values)

    def signature(self) -> dict:
        return {
            "card_id": self.card_id,
            "method_ids": list(self.method_ids),
            "iqr_multiplier": float(self.iqr_multiplier),
            "winsorize_lower": float(self.winsorize_lower),
            "winsorize_upper": float(self.winsorize_upper),
            "empirical_draws": int(self.empirical_draws),
        }


MEAN_DIFF_PANEL_SPEC = PanelSpec(
    card_id="mean_diff_2group",
    method_ids=("welch_t", "student_t", "permutation_mean"),
    missing_options=(
        PanelOption("remove", "移除缺失"),
        PanelOption("mean", "组内均值填充"),
        PanelOption("median", "组内中位数填充"),
        PanelOption("empirical", "组内经验分布填充"),
    ),
    outlier_options=(
        PanelOption("keep", "保留离群"),
        PanelOption("iqr", "IQR 剔除"),
        PanelOption("winsorize", "1%–99% 缩尾"),
    ),
    default_caliber=DEFAULT_CALIBER,
    caliber_help=(
        "模型允许同时改缺失和离群，但 UI 第一版会限制为“一次只改一个维度”；"
        "组合口径留给演示模式。"
    ),
)

PANEL_SPECS = {MEAN_DIFF_PANEL_SPEC.card_id: MEAN_DIFF_PANEL_SPEC}


def get_panel_spec(card_id: str) -> PanelSpec:
    if card_id not in PANEL_SPECS:
        raise ValueError(f"未注册的面板卡：{card_id}")
    return PANEL_SPECS[card_id]


@dataclass
class PanelSample:
    """C 口径下的面板样本。"""

    panel_sample_id: str
    dataset_instance_id: str
    card_id: str
    group1_value: Any
    group2_value: Any
    group1_label: str
    group2_label: str
    a: np.ndarray
    b: np.ndarray
    n_before: int
    n_after: int
    excluded_missing: int
    imputed: int
    outliers_removed: int
    outliers_winsorized: int
    caliber: dict
    is_default: bool = True
    sentinel_converted: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PanelFacts:
    """面板样本上的前提事实；和正式 facts 分开，避免复用旧值。"""

    group1: dict
    group2: dict
    variance_ratio: float | None
    max_abs_skew: float
    max_outlier_rate: float
    any_small_sample_non_normal: bool
    target_missing_rate: float
    minority_n: int
    minority_share: float

    def as_dict(self) -> dict:
        return {
            "group1": self.group1,
            "group2": self.group2,
            "variance_ratio": self.variance_ratio,
            "max_abs_skew": self.max_abs_skew,
            "max_outlier_rate": self.max_outlier_rate,
            "any_small_sample_non_normal": self.any_small_sample_non_normal,
            "target_missing_rate": self.target_missing_rate,
            "minority_n": self.minority_n,
            "minority_share": self.minority_share,
        }


def build_panel_facts(sample: PanelSample, prepared: Any) -> PanelFacts:
    """在 C 样本上重算偏度、方差比、正态性、离群率。"""
    desc1 = stats.descriptive(sample.a)
    desc2 = stats.descriptive(sample.b)
    out1_rate, out1_method, out1_count = stats.outlier_rate(sample.a)
    out2_rate, out2_method, out2_count = stats.outlier_rate(sample.b)
    norm1_p, norm1_name = stats.normality_p(sample.a)
    norm2_p, norm2_name = stats.normality_p(sample.b)
    var1 = float(np.var(sample.a, ddof=1)) if len(sample.a) > 1 else 0.0
    var2 = float(np.var(sample.b, ddof=1)) if len(sample.b) > 1 else 0.0
    variance_ratio = var1 / var2 if var2 > 0 else None
    n1, n2 = len(sample.a), len(sample.b)
    minority_n = min(n1, n2)
    minority_share = minority_n / (n1 + n2) if (n1 + n2) else 0.0
    max_abs_skew = max(
        abs(desc1.get("skewness") or 0.0),
        abs(desc2.get("skewness") or 0.0),
    )
    max_outlier_rate = max(out1_rate, out2_rate)
    any_small_sample_non_normal = (
        min(n1, n2) < 30
        and any(p is not None and p < 0.05 for p in (norm1_p, norm2_p))
    )
    return PanelFacts(
        group1={
            "label": sample.group1_label,
            **desc1,
            "outlier_rate": out1_rate,
            "outlier_method": out1_method,
            "outlier_count": out1_count,
            "normality_p": norm1_p,
            "normality_test": norm1_name,
        },
        group2={
            "label": sample.group2_label,
            **desc2,
            "outlier_rate": out2_rate,
            "outlier_method": out2_method,
            "outlier_count": out2_count,
            "normality_p": norm2_p,
            "normality_test": norm2_name,
        },
        variance_ratio=variance_ratio,
        max_abs_skew=max_abs_skew,
        max_outlier_rate=max_outlier_rate,
        any_small_sample_non_normal=any_small_sample_non_normal,
        target_missing_rate=float(prepared.facts.get("target_missing_rate") or 0.0),
        minority_n=minority_n,
        minority_share=minority_share,
    )


def build_panel_run(
    sample: PanelSample | None,
    prepared: Any,
    facts: PanelFacts | None = None,
) -> FragilityReport:
    """在当前 C 样本上跑三方法；默认 C 样本和正式样本一致。"""
    if sample is None:
        return FragilityReport(
            main_method_id=None,
            methods=[],
            alpha=prepared.options.alpha,
            status="blocked",
            summary="当前面板样本不可用，无法生成方法对比。",
            flip_points={},
            caveats=["正式结果不可用时，不生成面板对照。"],
        )
    panel_facts = facts or build_panel_facts(sample, prepared)
    shim = type("PanelPrepared", (), {})()
    shim.a = sample.a
    shim.b = sample.b
    shim.facts = panel_facts.as_dict()
    shim.independence = prepared.independence
    shim.options = prepared.options
    shim.method = prepared.method
    shim.bootstrap_B = prepared.bootstrap_B
    shim.block_reason = None
    return build_method_runs(shim)


def _panel_sample_id(
    dataset_instance_id: str,
    card_id: str,
    group: str,
    variable: str,
    caliber: dict,
) -> str:
    payload = json.dumps(
        {
            "dataset_instance_id": dataset_instance_id,
            "card_id": str(card_id),
            "group": str(group),
            "variable": str(variable),
            "caliber": caliber,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _apply_caliber(
    base: pd.DataFrame,
    group: str,
    variable: str,
    group1: Any,
    group2: Any,
    caliber: PanelCaliber,
    iqr_multiplier: float = 1.5,
    winsorize_lower: float = 1.0,
    winsorize_upper: float = 99.0,
    empirical_draws: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """在已排除目标/分组缺失的 base 上，按组执行离群 + 缺失口径。"""
    rng = np.random.default_rng(caliber.seed)
    arrays: list[np.ndarray] = []
    excluded_missing = 0
    imputed = 0
    outliers_removed = 0
    outliers_winsorized = 0
    warnings: list[str] = []

    for group_value in (group1, group2):
        series = base.loc[base[group] == group_value, variable].astype(float).copy()
        observed = series.dropna()

        if caliber.outlier == "iqr":
            if len(observed) >= 4:
                q1, q3 = np.percentile(observed, [25, 75])
                iqr = q3 - q1
                mask = (
                    (series < q1 - iqr_multiplier * iqr)
                    | (series > q3 + iqr_multiplier * iqr)
                )
                outliers_removed += int(mask.sum())
                series = series[~mask]
                observed = series.dropna()
            elif len(observed) > 0:
                warnings.append(f"组 {group_value} 样本不足 4 行，IQR 未执行")
        elif caliber.outlier == "winsorize":
            if len(observed) >= 2:
                low, high = np.percentile(
                    observed, [winsorize_lower, winsorize_upper]
                )
                changed = ((series < low) | (series > high)).sum()
                outliers_winsorized += int(changed)
                series = series.clip(lower=low, upper=high)
                observed = series.dropna()
            elif len(observed) > 0:
                warnings.append(f"组 {group_value} 样本不足 2 行，缩尾未执行")

        missing_count = int(series.isna().sum())
        if caliber.missing == "remove":
            excluded_missing += missing_count
            series = series.dropna()
        elif missing_count:
            if caliber.missing == "mean":
                fill_value = float(observed.mean()) if len(observed) else np.nan
            elif caliber.missing == "median":
                fill_value = float(observed.median()) if len(observed) else np.nan
            else:  # empirical
                fill_value = np.nan
                if len(observed):
                    if empirical_draws <= 1:
                        fills = rng.choice(
                            observed.to_numpy(dtype=float),
                            size=missing_count,
                            replace=True,
                        )
                    else:
                        draws = rng.choice(
                            observed.to_numpy(dtype=float),
                            size=(missing_count, empirical_draws),
                            replace=True,
                        )
                        fills = draws.mean(axis=1)
                    missing_index = series[series.isna()].index
                    series.loc[missing_index] = fills
                    imputed += missing_count
                else:
                    warnings.append(f"组 {group_value} 没有可用的经验分布，未填充")
            if caliber.missing in ("mean", "median") and np.isfinite(fill_value):
                series = series.fillna(fill_value)
                imputed += missing_count
            elif caliber.missing in ("mean", "median"):
                warnings.append(f"组 {group_value} 没有观测值，无法{caliber.missing}填充")

        arrays.append(series.to_numpy(dtype=float))

    return arrays[0], arrays[1], {
        "excluded_missing": excluded_missing,
        "imputed": imputed,
        "outliers_removed": outliers_removed,
        "outliers_winsorized": outliers_winsorized,
        "warnings": warnings,
    }


def build_panel_sample(
    df,
    context: AnalysisContext,
    group: str,
    variable: str,
    prepared: Any,
    caliber: PanelCaliber | None = None,
    spec: PanelSpec | None = None,
    card_id: str | None = None,
) -> PanelSample | None:
    """构造 C 样本；默认 C 会断言与正式样本完全一致。"""
    if prepared is None or prepared.block_reason or prepared.method is None:
        return None

    spec = spec or MEAN_DIFF_PANEL_SPEC
    card_id = card_id or spec.card_id
    caliber = caliber or spec.default_caliber
    spec.validate_caliber(caliber)
    is_default = caliber == spec.default_caliber
    caliber_dict = {
        **caliber.as_dict(),
        "source": "formal_default" if is_default else "panel",
        "spec": spec.signature(),
    }

    a_df, sentinel_converted = apply_sentinel_to_missing(
        df, context.sentinel_config, [variable]
    )
    if group == context.target.column:
        base_mask = a_df[context.target.column].notna()
    else:
        base_mask = (
            a_df[context.target.column].notna() & a_df[group].notna()
        )
    base = a_df[base_mask]
    g1_value, g2_value, g1_label, g2_label = resolve_group_pair(
        a_df, context.target.column, group, context
    )
    a, b, counts = _apply_caliber(
        base,
        group,
        variable,
        g1_value,
        g2_value,
        caliber,
        iqr_multiplier=spec.iqr_multiplier,
        winsorize_lower=spec.winsorize_lower,
        winsorize_upper=spec.winsorize_upper,
        empirical_draws=spec.empirical_draws,
    )

    if is_default and not (
        np.array_equal(a, prepared.a) and np.array_equal(b, prepared.b)
    ):
        raise ValueError("默认面板样本与正式样本不一致；请检查 A/B 口径")

    n_before = int(len(df))
    n_after = int(len(a) + len(b))
    target_group_missing = int(len(df) - len(base))
    excluded_missing = target_group_missing + counts["excluded_missing"]

    return PanelSample(
        panel_sample_id=_panel_sample_id(
            context.dataset_instance_id, card_id, group, variable, caliber_dict
        ),
        dataset_instance_id=context.dataset_instance_id,
        card_id=card_id,
        group1_value=g1_value,
        group2_value=g2_value,
        group1_label=g1_label,
        group2_label=g2_label,
        a=a,
        b=b,
        n_before=n_before,
        n_after=n_after,
        excluded_missing=excluded_missing,
        imputed=counts["imputed"],
        outliers_removed=counts["outliers_removed"],
        outliers_winsorized=counts["outliers_winsorized"],
        caliber=caliber_dict,
        is_default=is_default,
        sentinel_converted=sentinel_converted,
        warnings=counts["warnings"],
    )
