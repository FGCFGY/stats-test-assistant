# -*- coding: utf-8 -*-
"""第一张切片：两组均值差异（mean_diff_2group）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from . import __version__, agents, llm_client, stats
from .data_layer import (
    _sentinel_mask,
    build_sample_flow,
    build_target,
    detect_independence,
    group_candidates,
    profile_column,
)
from .models import (
    AnalysisContext,
    EffectSize,
    IndependenceSignals,
    InvariantCheck,
    MethodSelection,
    Precondition,
    ResultView,
    SampleFlow,
    SentinelConfig,
    TestResult,
    dataclass_to_dict,
)

CARD_ID = "mean_diff_2group"
CARD_VERSION = "v0.2"
ALPHA = 0.05


@dataclass
class MeanOptions:
    method: str = "auto"  # auto / welch / permutation
    bootstrap: int | None = None  # None=自动；显式数字=用户指定
    bootstrap_default: int = 1000
    bootstrap_large_n: int = 500
    bootstrap_large_n_threshold: int = 50_000
    seed: int = 42
    alpha: float = 0.05
    independence_confirmation: str = "assumed"
    use_llm: bool = False


def resolve_bootstrap(options: MeanOptions, n_analysis: int) -> tuple[int, str]:
    """确定性 B 策略：默认 1000；大样本 500；显式指定优先。"""
    if options.bootstrap is not None:
        value = int(options.bootstrap)
        if not 200 <= value <= 5000:
            raise ValueError("bootstrap 次数必须在 200–5000 之间")
        return value, "user"
    if n_analysis > options.bootstrap_large_n_threshold:
        return int(options.bootstrap_large_n), "capped_large_n"
    return int(options.bootstrap_default), "default"


METHOD_LABELS = {
    "welch_t": "Welch t",
    "student_t": "Student t",
    "permutation_mean": "置换均值检验",
}


@dataclass
class PreparedMean:
    context: AnalysisContext
    sample_flow: SampleFlow
    independence: IndependenceSignals
    facts: dict
    preconditions: list[Precondition]
    method: MethodSelection | None
    bootstrap_B: int | None
    bootstrap_source: str | None
    a: np.ndarray
    b: np.ndarray
    options: MeanOptions
    block_reason: str | None = None


def apply_permutation_choice(prepared: PreparedMean, give_up: bool) -> MethodSelection:
    """用户是否放弃置换：放弃则用 Welch，否则保持置换。"""
    if prepared.method is None:
        raise ValueError("当前检验已被阻断，不能选择方法")
    if prepared.method.method != "permutation_mean" or not give_up:
        return prepared.method
    return MethodSelection(
        method="welch_t",
        params={"alpha": prepared.options.alpha, "tail": "two-sided"},
        why=f"用户放弃置换以快速查看结果；原推荐：{prepared.method.why}",
        fact_refs=["group_n", "skewness", "variance_ratio", "outlier_rate", "normality_p"],
        source="user",
        deviation_reason="用户放弃置换以快速查看结果；偏度/离群风险仍在",
    )


def boundary_preview(facts: dict, method_id: str | None) -> list[str]:
    """确认页用的结论边界，执行前先让用户看到。"""
    boundary = [
        "不能说明因果。",
        "均值差与中位数差不是同一个概念。",
        "AUC 表示分离程度，不等于预测能力。",
        "p 值受样本量影响；显著不代表效应大。",
    ]
    if method_id == "welch_t":
        boundary.append("Welch t 不要求两组方差相等；若方差不同，解释组内变异时需注意。")
    elif method_id == "permutation_mean":
        boundary.append("置换检验不依赖正态近似，但结论仍是关于均值差的。")
    if facts.get("max_abs_skew", 0) > 1:
        boundary.append("数据存在明显偏态，均值可能不是最佳概括，建议同时看中位数和分布图。")
    if (facts.get("missing_rates") or {}):
        max_missing = max((facts["missing_rates"] or {}).values())
        if max_missing >= 0.10:
            boundary.append("缺失比例较高，complete-case 结果可能不可靠。")
    return boundary


def _analysis_mask(
    df: pd.DataFrame, target: str, group: str, variable: str, sentinel_config
) -> pd.Series:
    mask = df[target].notna() & df[variable].notna()
    if group != target:
        mask &= df[group].notna()
    mask &= ~_sentinel_mask(df[variable], sentinel_config.codes_for(variable))
    return mask


def _group_pair(
    df: pd.DataFrame, target: str, group: str, context: AnalysisContext
) -> tuple[Any, Any, str, str]:
    if group == target:
        return (
            context.target.positive_value,
            context.target.negative_value,
            context.target.positive_label,
            context.target.negative_label,
        )
    values = sorted(df[group].dropna().unique().tolist(), key=lambda value: str(value))
    if len(values) != 2:
        raise ValueError(f"分组列 {group} 需要恰好 2 个水平，当前 {len(values)} 个。")
    return values[0], values[1], str(values[0]), str(values[1])


def _build_facts(
    df: pd.DataFrame,
    context: AnalysisContext,
    group: str,
    variable: str,
    sample_flow: SampleFlow,
    options: MeanOptions,
) -> tuple[dict, np.ndarray, np.ndarray]:
    mask = _analysis_mask(df, context.target.column, group, variable, context.sentinel_config)
    analysis = df[mask]
    g1_value, g2_value, g1_label, g2_label = _group_pair(df, context.target.column, group, context)
    a = analysis.loc[analysis[group] == g1_value, variable].to_numpy(dtype=float)
    b = analysis.loc[analysis[group] == g2_value, variable].to_numpy(dtype=float)

    desc1 = stats.descriptive(a)
    desc2 = stats.descriptive(b)
    out1_rate, out1_method, out1_count = stats.outlier_rate(a)
    out2_rate, out2_method, out2_count = stats.outlier_rate(b)
    norm1_p, norm1_name = stats.normality_p(a)
    norm2_p, norm2_name = stats.normality_p(b)

    var1 = float(np.var(a, ddof=1)) if len(a) > 1 else 0.0
    var2 = float(np.var(b, ddof=1)) if len(b) > 1 else 0.0
    variance_ratio = var1 / var2 if var2 > 0 else None
    n1, n2 = len(a), len(b)
    minority_n = min(n1, n2)
    minority_share = minority_n / (n1 + n2) if (n1 + n2) else 0.0
    max_abs_skew = max(abs(desc1["skewness"] or 0.0), abs(desc2["skewness"] or 0.0))
    max_outlier_rate = max(out1_rate, out2_rate)
    any_small_sample_non_normal = (
        min(n1, n2) < 30
        and any(p is not None and p < 0.05 for p in (norm1_p, norm2_p))
    )

    group1 = {
        "label": g1_label,
        **desc1,
        "outlier_rate": out1_rate,
        "outlier_method": out1_method,
        "outlier_count": out1_count,
        "normality_p": norm1_p,
        "normality_test": norm1_name,
    }
    group2 = {
        "label": g2_label,
        **desc2,
        "outlier_rate": out2_rate,
        "outlier_method": out2_method,
        "outlier_count": out2_count,
        "normality_p": norm2_p,
        "normality_test": norm2_name,
    }
    facts = {
        "group": group,
        "variable": variable,
        "group1": group1,
        "group2": group2,
        "mean_difference": (desc1["mean"] - desc2["mean"])
        if desc1["mean"] is not None and desc2["mean"] is not None else None,
        "variance_ratio": variance_ratio,
        "max_abs_skew": max_abs_skew,
        "max_outlier_rate": max_outlier_rate,
        "any_small_sample_non_normal": any_small_sample_non_normal,
        "minority_n": minority_n,
        "minority_share": minority_share,
        "missing_rates": sample_flow.missing_rates,
        "sentinel_rates": sample_flow.sentinel_rates,
    }
    return facts, a, b


def _precondition(
    item_id: str, name: str, fact: dict, threshold: str, verdict: str, handling: str
) -> Precondition:
    return Precondition(
        id=item_id, name=name, fact=fact, threshold=threshold,
        verdict=verdict, handling=handling,
    )


def _evaluate_preconditions(
    facts: dict, independence: IndependenceSignals, options: MeanOptions
) -> list[Precondition]:
    g1, g2 = facts["group1"], facts["group2"]
    n1, n2 = int(g1["n"]), int(g2["n"])
    min_n = min(n1, n2)
    max_skew = facts["max_abs_skew"]
    max_outlier = facts["max_outlier_rate"]
    variance_ratio = facts["variance_ratio"]
    missing_rates = facts["missing_rates"]
    max_missing = max(missing_rates.values()) if missing_rates else 0.0

    if independence.user_confirmation == "confirmed_not_independent":
        independence_result = _precondition(
            "pre_independence", "独立样本",
            {"user_confirmation": independence.user_confirmation,
             "id_duplicate_rate": independence.id_duplicate_rate,
             "warnings": independence.warnings},
            "默认独立；红 flag 提示；勾选继续，不阻断",
            "warn", "已声明不独立；仍按独立样本继续，结果需谨慎",
        )
    else:
        independence_result = _precondition(
            "pre_independence", "独立样本",
            {"user_confirmation": independence.user_confirmation,
             "id_duplicate_rate": independence.id_duplicate_rate,
             "warnings": independence.warnings},
            "默认独立；红 flag 提示；勾选继续，不阻断",
            "pass", "按独立样本继续；已记录假设",
        )

    if min_n >= 30:
        n_verdict, n_handling = "pass", "—"
    elif min_n >= 10:
        n_verdict, n_handling = "warn", "P4 小样本警示 + 勾选继续"
    elif min_n >= 2:
        n_verdict, n_handling = "fail", "阻断推断，描述照常"
    else:
        n_verdict, n_handling = "fail", "硬阻断：某组没有或只有 1 行"

    if max_skew > 2 or facts["any_small_sample_non_normal"]:
        skew_verdict, skew_handling = "fail", "推荐置换；用户可放弃置换改用 Welch"
    elif max_skew > 1:
        skew_verdict, skew_handling = "warn", "推荐置换；用户可放弃置换改用 Welch"
    else:
        skew_verdict, skew_handling = "pass", "—"

    variance_verdict, variance_handling = "info", "本期不开放 Student；Welch 不要求方差齐"

    if max_outlier > 0.05:
        outlier_verdict, outlier_handling = "warn", "推荐置换；用户可放弃置换改用 Welch"
    else:
        outlier_verdict, outlier_handling = "pass", "—"

    if max_missing == 0:
        missing_verdict, missing_handling = "pass", "—"
    elif max_missing < 0.10:
        missing_verdict, missing_handling = "info", "complete-case 照常分析"
    elif max_missing < 0.40:
        missing_verdict, missing_handling = "warn", "P4 缺失值警示 + 勾选继续"
    else:
        missing_verdict, missing_handling = "warn", "高缺失风险；P4 缺失值警示 + 勾选继续"

    if facts["minority_share"] >= 0.10 and facts["minority_n"] >= 30:
        balance_verdict, balance_handling = "pass", "—"
    else:
        balance_verdict, balance_handling = "warn", "P4 平衡警示 + 勾选继续"

    return [
        independence_result,
        _precondition(
            "pre_group_n", "每组样本量", {"n1": n1, "n2": n2},
            "≥30 满足；10–29 存疑；2–9 阻断推断；1 硬阻断",
            n_verdict, n_handling,
        ),
        _precondition(
            "pre_normality", "正态性 / 偏度",
            {"skew1": g1["skewness"], "skew2": g2["skewness"],
             "normality_p1": g1["normality_p"], "normality_p2": g2["normality_p"],
             "normality_test1": g1["normality_test"], "normality_test2": g2["normality_test"]},
            "偏度绝对值 ≤1 满足；1–2 存疑；>2 或小样本非正态不满足",
            skew_verdict, skew_handling,
        ),
        _precondition(
            "pre_variance", "方差比", {"variance_ratio": variance_ratio},
            "仅 Student 用：0.5–2 才可用；Welch 不判定",
            variance_verdict, variance_handling,
        ),
        _precondition(
            "pre_outlier", "离群比例",
            {"group1_rate": g1["outlier_rate"], "group2_rate": g2["outlier_rate"],
             "group1_method": g1["outlier_method"], "group2_method": g2["outlier_method"]},
            "任一组 >5% 存疑", outlier_verdict, outlier_handling,
        ),
        _precondition(
            "pre_missing", "缺失比例", {"rates": missing_rates},
            "有任何缺失提示；任一列 ≥10% 弹窗；≥40% 强警告",
            missing_verdict, missing_handling,
        ),
        _precondition(
            "pre_balance", "分组平衡",
            {"minority_n": facts["minority_n"], "minority_share": facts["minority_share"]},
            "少数群体 ≥10% 且 n≥30 满足；否则存疑",
            balance_verdict, balance_handling,
        ),
        _precondition(
            "pre_scale", "量纲/单位", {},
            "均值差依赖单位", "info", "结合业务解释，不要只看 p",
        ),
    ]


def _select_method(
    facts: dict, preconditions: list[Precondition], options: MeanOptions, bootstrap_B: int
) -> MethodSelection | None:
    n1, n2 = int(facts["group1"]["n"]), int(facts["group2"]["n"])
    min_n = min(n1, n2)
    if min_n < 10:
        return None

    max_skew = facts["max_abs_skew"]
    max_outlier = facts["max_outlier_rate"]
    variance_ratio = facts["variance_ratio"]
    small_non_normal = facts["any_small_sample_non_normal"]

    why = (
        f"两组 n={n1}/{n2}；偏度绝对值最大 {max_skew:.2f}；"
        f"方差比 {variance_ratio if variance_ratio is None else round(variance_ratio, 3)}；"
        f"离群比例最大 {max_outlier:.1%}。"
    )
    refs = ["group_n", "skewness", "variance_ratio", "outlier_rate", "normality_p"]

    if options.method == "permutation":
        return MethodSelection(
            "permutation_mean", {"alpha": options.alpha, "B": bootstrap_B, "seed": options.seed},
            why + " 用户指定置换均值检验。", refs, source="user",
        )

    if options.method == "welch":
        deviation = None
        if max_skew > 1 or small_non_normal or max_outlier > 0.05:
            deviation = "用户指定 Welch；偏度/离群/小样本非正态建议置换"
        return MethodSelection(
            "welch_t", {"alpha": options.alpha, "tail": "two-sided"},
            why + " 用户指定 Welch t。", refs, source="user", deviation_reason=deviation,
        )

    if max_skew > 1 or small_non_normal or max_outlier > 0.05:
        return MethodSelection(
            "permutation_mean", {"alpha": options.alpha, "B": bootstrap_B, "seed": options.seed},
            why + " 偏度、离群或小样本非正态达到阈值，推荐置换均值检验。",
            refs, source="rule", deviation_reason=None,
        )
    return MethodSelection(
        "welch_t", {"alpha": options.alpha, "tail": "two-sided"},
        why + " 默认 Welch t；不要求方差齐。", refs, source="rule",
    )


def _fallback_adapter(
    a: np.ndarray,
    b: np.ndarray,
    method: MethodSelection,
    options: MeanOptions,
) -> TestResult:
    """适配器异常时的最小实现：只保留检验本身，不计算效应量 CI。"""
    if method.method == "permutation_mean":
        raw = stats.permutation_mean_test(
            a, b, B=int(method.params.get("B", 1000)),
            seed=options.seed, alpha=options.alpha,
        )
        label = "置换均值检验（fallback）"
        ci_low, ci_high = None, None
    elif method.method == "student_t":
        raw = stats.student_t(a, b, alpha=options.alpha)
        label = "Student t（fallback）"
        ci_low, ci_high = raw.get("ci_low"), raw.get("ci_high")
    else:
        raw = stats.welch_t(a, b, alpha=options.alpha)
        label = "Welch t（fallback）"
        ci_low, ci_high = raw.get("ci_low"), raw.get("ci_high")
    return TestResult(
        method=label,
        estimate=raw.get("estimate"),
        ci_low=ci_low,
        ci_high=ci_high,
        statistic=raw.get("statistic"),
        df=raw.get("df"),
        p_value=raw.get("p_value"),
        effect_sizes=[],
        n={"group1": int(len(a)), "group2": int(len(b))},
        warnings=["adapter 失败，使用内置最小实现；未计算效应量 CI"],
    )


def _run_adapter(
    a: np.ndarray,
    b: np.ndarray,
    method: MethodSelection,
    options: MeanOptions,
    bootstrap_B: int,
    bootstrap_source: str,
    progress_callback=None,
) -> TestResult:
    if method.method == "student_t":
        raw = stats.student_t(a, b, alpha=options.alpha)
        label = "Student t"
    elif method.method == "permutation_mean":
        raw = stats.permutation_mean_test(
            a, b, B=bootstrap_B, seed=options.seed, alpha=options.alpha,
            progress_callback=progress_callback,
        )
        label = "置换均值检验"
    else:
        raw = stats.welch_t(a, b, alpha=options.alpha)
        label = "Welch t"

    combined = stats.bootstrap_effect_cis(
        a, b, B=bootstrap_B, seed=options.seed, alpha=options.alpha,
        progress_callback=progress_callback,
    )
    effect_sizes = [
        EffectSize("hedges_g", combined["hedges_g_value"], *combined["hedges_g"]),
        EffectSize(
            "auc", combined["auc_value"], *combined["auc"],
            "P(group1 > group2) + 0.5 ties",
        ),
    ]
    if method.method == "permutation_mean":
        ci_low, ci_high = combined["mean_diff"]
    else:
        ci_low, ci_high = raw["ci_low"], raw["ci_high"]
    p_resolution = 1.0 / (bootstrap_B + 1) if method.method == "permutation_mean" else None
    warnings = list(raw.get("warnings", [])) + list(combined.get("warnings", []))
    return TestResult(
        method=label,
        estimate=raw["estimate"],
        ci_low=ci_low,
        ci_high=ci_high,
        statistic=raw["statistic"],
        df=raw["df"],
        p_value=raw["p_value"],
        effect_sizes=effect_sizes,
        n={"group1": int(len(a)), "group2": int(len(b))},
        warnings=warnings,
        bootstrap_B=bootstrap_B,
        bootstrap_source=bootstrap_source,
        p_resolution=p_resolution,
    )


def _invariant_context(df: pd.DataFrame, config: SentinelConfig) -> AnalysisContext:
    columns = [profile_column(df[col], str(col), config) for col in df.columns]
    return AnalysisContext(
        data_fingerprint="invariant",
        file_name="invariant.csv",
        n_total=int(len(df)),
        n_columns=int(df.shape[1]),
        target=build_target(df, "target", 1),
        columns=columns,
        group_candidates=group_candidates(columns),
        sentinel_config=config,
    )


def _run_invariants(seed: int = 42) -> list[InvariantCheck]:
    rng = np.random.default_rng(seed)
    same_rejections = 0
    for _ in range(20):
        a = rng.normal(0.0, 1.0, 500)
        b = rng.normal(0.0, 1.0, 500)
        p_value = stats.welch_t(a, b)["p_value"]
        if p_value is not None and p_value < 0.05:
            same_rejections += 1
    shift_rejections = 0
    for _ in range(20):
        a = rng.normal(0.0, 1.0, 500)
        b = rng.normal(0.5, 1.0, 500)
        p_value = stats.welch_t(a, b)["p_value"]
        if p_value is not None and p_value < 0.05:
            shift_rejections += 1

    a = rng.lognormal(0.0, 1.0, 400)
    b = rng.lognormal(0.6, 1.0, 300)
    perm = stats.permutation_mean_test(a, b, 200, seed)
    skew = max(abs(float(pd.Series(a).skew())), abs(float(pd.Series(b).skew())))
    p_value = perm.get("p_value")
    p_text = "None" if p_value is None else f"{p_value:.4f}"

    config = SentinelConfig()
    n = 400
    df_missing = pd.DataFrame({
        "target": [0] * (n // 2) + [1] * (n // 2),
        "income": rng.normal(0.0, 1.0, n),
    })
    missing_idx = rng.choice(n, size=int(n * 0.30), replace=False)
    df_missing.loc[missing_idx, "income"] = np.nan
    missing_context = _invariant_context(df_missing, config)
    missing_flow = build_sample_flow(df_missing, "target", "target", "income", config)
    expected_missing = n - len(missing_idx)

    df_small = pd.DataFrame({
        "target": [0] * 10 + [1],
        "income": rng.normal(0.0, 1.0, 11),
    })
    small_context = _invariant_context(df_small, config)
    small_flow = build_sample_flow(df_small, "target", "target", "income", config)
    small_facts, _, _ = _build_facts(
        df_small, small_context, "target", "income", small_flow, MeanOptions(seed=seed)
    )
    small_pre = _evaluate_preconditions(
        small_facts, detect_independence(df_small, small_context, "assumed"),
        MeanOptions(seed=seed),
    )
    small_reason = _hard_block_reason(small_pre) or ""

    df_constant = pd.DataFrame({"target": [0, 1] * 50, "income": [5.0] * 100})
    constant_context = _invariant_context(df_constant, config)
    constant_profile = next(item for item in constant_context.columns if item.name == "income")

    return [
        InvariantCheck(
            "inv_same_mean", same_rejections / 20 <= 0.10,
            f"同均值 20 次中显著 {same_rejections} 次（期望 ≤2 次）",
        ),
        InvariantCheck(
            "inv_shift_mean", shift_rejections / 20 >= 0.80,
            f"平移 0.5 SD 20 次中显著 {shift_rejections} 次（期望 ≥16 次）",
        ),
        InvariantCheck(
            "inv_skew",
            bool(p_value is not None and 0 <= p_value <= 1 and skew > 2),
            f"对数正态（偏度 {skew:.2f}）置换 p={p_text}；未崩溃",
        ),
        InvariantCheck(
            "inv_missing",
            missing_flow.n_analysis == expected_missing
            and missing_flow.excluded_variable_missing == len(missing_idx),
            f"30% 缺失：分析 {missing_flow.n_analysis}/{n}，"
            f"变量缺失排除 {missing_flow.excluded_variable_missing}",
        ),
        InvariantCheck(
            "inv_small_group",
            "样本量" in small_reason,
            f"单样本组：{small_reason or '未阻断'}",
        ),
        InvariantCheck(
            "inv_constant",
            constant_profile.inferred_type == "constant",
            f"常量列：类型判定为 {constant_profile.inferred_type}",
        ),
    ]


def _build_blocks(
    facts: dict,
    preconditions: list[Precondition],
    sample_flow: SampleFlow,
    result: TestResult | None,
    method: MethodSelection | None,
    options: MeanOptions,
) -> dict:
    g1, g2 = facts["group1"], facts["group2"]
    blocks = {
        "descriptive": {
            "variable": facts["variable"],
            "groups": [g1, g2],
        },
        "preconditions": [dataclass_to_dict(item) for item in preconditions],
        "sample_flow": dataclass_to_dict(sample_flow),
        "boundary": [],
    }
    if result is None or method is None:
        blocks["test"] = None
        blocks["estimate"] = None
        blocks["boundary"] = [
            "当前样本量不足，未做统计推断。",
            "描述统计仍可参考，但不能据此判断两组均值是否存在显著差异。",
        ]
        return blocks

    significant = result.p_value is not None and result.p_value < options.alpha
    if result.estimate is None:
        direction = "无法判断"
    elif result.estimate > 0:
        direction = f"{g1['label']} 高于 {g2['label']}"
    elif result.estimate < 0:
        direction = f"{g1['label']} 低于 {g2['label']}"
    else:
        direction = "两组均值相同"

    blocks["test"] = {
        "method": result.method,
        "statistic": result.statistic,
        "df": result.df,
        "p_value": result.p_value,
        "alpha": options.alpha,
        "decision": "拒绝 H0" if significant else "不拒绝 H0",
        "method_source": method.source,
        "why": method.why,
    }
    blocks["estimate"] = {
        "estimate": result.estimate,
        "ci": [result.ci_low, result.ci_high],
        "null_value": 0,
        "direction": direction,
        "ci_crosses_zero": (
            result.ci_low is not None and result.ci_high is not None
            and result.ci_low <= 0 <= result.ci_high
        ),
        "effect_sizes": [dataclass_to_dict(item) for item in result.effect_sizes],
    }

    boundary = [
        f"本结果说明两组均值{'存在' if significant else '不存在'}统计显著差异"
        f"（α={options.alpha}），不说明因果。",
        (
            f"均值差为 {result.estimate:.4g}"
            f"（95% CI [{result.ci_low:.4g}, {result.ci_high:.4g}]），方向为 {direction}。"
            if result.estimate is not None and result.ci_low is not None and result.ci_high is not None
            else "均值差或置信区间不可用。"
        ),
        "均值差与中位数差不是同一个概念；本结果不能说明两组中位数是否不同。",
        "AUC 表示两组数值的分离程度，不等于模型的预测能力。",
        "p 值受样本量影响；显著不代表效应大，请结合效应量和业务判断。",
    ]
    if method.method == "welch_t":
        boundary.append("Welch t 不要求两组方差相等；若方差不同，解释组内变异时需注意。")
    elif method.method == "student_t":
        boundary.append("Student t 假设两组方差相等；方差比不满足时不应使用。")
    else:
        boundary.append("置换检验不依赖正态近似，但结论仍是关于均值差的。")
    if facts["max_abs_skew"] > 1:
        boundary.append("数据存在明显偏态，均值可能不是最佳概括，建议同时看中位数和分布图。")
    blocks["boundary"] = boundary
    return blocks


def _build_explanation(
    facts: dict,
    result: TestResult | None,
    method: MethodSelection | None,
    options: MeanOptions,
) -> dict:
    g1, g2 = facts["group1"], facts["group2"]
    if result is None or method is None:
        return {
            "text": "当前每组样本量不足 10，未做统计推断；只展示描述统计和前提检查。",
            "fact_refs": ["group_n"],
            "boundary_refs": [],
            "source": "template",
        }
    significant = result.p_value is not None and result.p_value < options.alpha
    text = (
        f"本次检验比较了 {g1['label']} 与 {g2['label']} 的 {facts['variable']} 均值。"
        f"使用 {result.method}，均值差为 {result.estimate:.4g}"
        f"（95% CI [{result.ci_low:.4g}, {result.ci_high:.4g}]），"
        f"p={result.p_value:.4g}。在 α={options.alpha} 下，"
        f"{'拒绝' if significant else '不拒绝'} H0（两组均值相等）。"
        f"两组样本量 {g1['n']}/{g2['n']}；偏度绝对值最大 {facts['max_abs_skew']:.2f}；"
        f"离群比例最大 {facts['max_outlier_rate']:.1%}。"
    )
    return {
        "text": text,
        "fact_refs": ["group_n", "skewness", "variance_ratio", "outlier_rate", "normality_p"],
        "boundary_refs": ["no_causality", "mean_not_median", "auc_not_prediction"],
        "source": "template",
    }


def _hard_block_reason(preconditions: list[Precondition]) -> str | None:
    """只把明确标了“硬阻断”的前提当作停止条件。"""
    for item in preconditions:
        if item.verdict == "fail" and "硬阻断" in item.handling:
            reason = item.handling.replace("硬阻断：", "").replace("硬阻断", "").strip()
            return f"{item.name}：{reason or '前提不满足'}"
    return None


def _blocked_result(
    context: AnalysisContext,
    sample_flow: SampleFlow,
    independence: IndependenceSignals,
    facts: dict,
    preconditions: list[Precondition],
    options: MeanOptions,
    reason: str,
) -> ResultView:
    blocks = _build_blocks(facts, preconditions, sample_flow, None, None, options)
    blocks["boundary"] = [
        f"本次检验已阻断：{reason}",
        "描述统计仍可参考，但不能据此判断两组均值是否存在显著差异。",
    ]
    return ResultView(
        card_id=CARD_ID,
        card_version=CARD_VERSION,
        status="blocked",
        context=context,
        sample_flow=sample_flow,
        independence=independence,
        facts=facts,
        preconditions=preconditions,
        method=None,
        result=None,
        blocks=blocks,
        explanation={
            "text": f"本次检验已阻断：{reason}。未做统计推断，也未生成正式证据包。",
            "fact_refs": ["group_n"],
            "boundary_refs": [],
            "source": "template",
        },
        invariants=[],
        seed=options.seed,
        code_version=__version__,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        execution_source="none",
    )


def prepare_mean_diff(
    df: pd.DataFrame,
    context: AnalysisContext,
    group: str,
    variable: str,
    sample_flow: SampleFlow,
    independence: IndependenceSignals,
    options: MeanOptions | None = None,
) -> PreparedMean:
    """快阶段：事实、前提、B、方法选择；不跑重采样。"""
    options = options or MeanOptions()
    facts, a, b = _build_facts(df, context, group, variable, sample_flow, options)
    preconditions = _evaluate_preconditions(facts, independence, options)
    block_reason = _hard_block_reason(preconditions)
    if block_reason:
        return PreparedMean(
            context=context, sample_flow=sample_flow, independence=independence,
            facts=facts, preconditions=preconditions, method=None,
            bootstrap_B=None, bootstrap_source=None, a=a, b=b,
            options=options, block_reason=block_reason,
        )
    bootstrap_B, bootstrap_source = resolve_bootstrap(options, sample_flow.n_analysis)
    method = _select_method(facts, preconditions, options, bootstrap_B)
    if method is None:
        return PreparedMean(
            context=context, sample_flow=sample_flow, independence=independence,
            facts=facts, preconditions=preconditions, method=None,
            bootstrap_B=bootstrap_B, bootstrap_source=bootstrap_source, a=a, b=b,
            options=options, block_reason="每组样本量不足，未做统计推断",
        )

    if options.use_llm and llm_client.is_configured():
        agent_method = agents.agent1_select_method(
            facts, preconditions, method,
            alpha=options.alpha, bootstrap=bootstrap_B, seed=options.seed,
        )
        if agent_method is not None:
            if agent_method.method == method.method:
                method.why = agent_method.why or method.why
                method.fact_refs = agent_method.fact_refs or method.fact_refs
                method.source = "agent1"
            else:
                method.why = (
                    (agent_method.why or "")
                    + f"（agent1 建议 {agent_method.method}，规则推荐 {method.method}，以规则为准）"
                )
        else:
            method.source = "fallback"
            method.deviation_reason = (
                (method.deviation_reason + "；" if method.deviation_reason else "")
                + "agent1 失败，回退规则方法"
            )
            method.why = (method.why or "") + "（agent1 失败，使用规则推荐）"

    return PreparedMean(
        context=context, sample_flow=sample_flow, independence=independence,
        facts=facts, preconditions=preconditions, method=method,
        bootstrap_B=bootstrap_B, bootstrap_source=bootstrap_source, a=a, b=b,
        options=options, block_reason=None,
    )


def execute_mean_diff(
    prepared: PreparedMean,
    progress_callback=None,
    user_choices: dict | None = None,
) -> ResultView:
    """慢阶段：适配器、不变量、结果块、解释。"""
    context = prepared.context
    sample_flow = prepared.sample_flow
    independence = prepared.independence
    facts = prepared.facts
    preconditions = prepared.preconditions
    options = prepared.options

    if prepared.block_reason or prepared.method is None:
        return _blocked_result(
            context, sample_flow, independence, facts, preconditions, options,
            prepared.block_reason or "当前检验不可执行",
        )

    method = prepared.method
    execution_source = "adapter"
    try:
        result = _run_adapter(
            prepared.a, prepared.b, method, options,
            prepared.bootstrap_B, prepared.bootstrap_source,
            progress_callback=progress_callback,
        )
    except Exception as exc:  # noqa: BLE001
        result = _fallback_adapter(prepared.a, prepared.b, method, options)
        execution_source = "fallback"
        result.warnings.append(f"adapter 异常：{exc}")
    invariants = _run_invariants(seed=options.seed)
    status = "verified" if all(item.passed for item in invariants) else "failed"
    blocks = _build_blocks(facts, preconditions, sample_flow, result, method, options)
    template_explanation = _build_explanation(facts, result, method, options)
    explanation = template_explanation
    if options.use_llm and llm_client.is_configured():
        agent_explanation = agents.agent4_explain(result, blocks, facts, template_explanation)
        if agent_explanation is not None:
            explanation = agent_explanation
    return ResultView(
        card_id=CARD_ID,
        card_version=CARD_VERSION,
        status=status,
        context=context,
        sample_flow=sample_flow,
        independence=independence,
        facts=facts,
        preconditions=preconditions,
        method=method,
        result=result,
        blocks=blocks,
        explanation=explanation,
        invariants=invariants,
        seed=options.seed,
        code_version=__version__,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        execution_source=execution_source,
        user_choices=user_choices or {},
    )


def run_mean_diff(
    df: pd.DataFrame,
    context: AnalysisContext,
    group: str,
    variable: str,
    sample_flow: SampleFlow,
    independence: IndependenceSignals,
    options: MeanOptions | None = None,
) -> ResultView:
    """兼容入口：prepare + execute。"""
    prepared = prepare_mean_diff(
        df, context, group, variable, sample_flow, independence, options
    )
    return execute_mean_diff(prepared)
