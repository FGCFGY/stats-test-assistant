# -*- coding: utf-8 -*-
"""两变量相关卡的规则层：前提检查与方法推荐（R1–R5）。

规则与阈值来自契约 `docs/01_contracts/任务卡契约/两变量相关.md` 第 4、6 节；
改阈值必须先改契约，不在这里静默调整。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ...models import Precondition
from .facts import CorrFacts

METHOD_LABELS = {
    "pearson": "Pearson 相关",
    "spearman": "Spearman 秩相关",
    "permutation_corr": "置换相关检验",
}

# 与均值卡保持同一组“数据不规矩”的门槛
SKEW_WARN = 1.0
SKEW_STRONG = 2.0
OUTLIER_WARN = 0.05
OUTLIER_STRONG = 0.10
NONLINEAR_GAP = 0.15
SMALL_N = 30
MIN_PAIRS = 3
MISSING_WARN = 0.30
MISSING_STRONG = 0.50

# 边界块的稳定 ID；card.py 的 BOUNDARY 文本与 spec.boundary_refs 必须同序。
BOUNDARY_ITEMS = (
    ("no_causality", "相关不等于因果。"),
    ("r_zero_not_independence", "r = 0 不代表没有关系，只代表没有线性关系；U 型、周期关系可能 r ≈ 0。"),
    ("linear_vs_monotonic", "本次检验的是线性（Pearson）或单调（Spearman）关系，两者不是同一个问题。"),
    ("permutation_h0", "置换检验的原假设是「两变量独立」，本卡以 Pearson r 为统计量，对非线性型依赖功效有限。"),
    ("outlier_sensitive", "Pearson 对离群点敏感，少数极端点即可主导 r。"),
    ("p_sample_size", "p 值受样本量影响；显著不代表关系强，请结合 r 与业务判断。"),
)
BOUNDARY = [text for _, text in BOUNDARY_ITEMS]


def _num(value: float | None) -> str:
    """4 位有效数字，与全站显示精度一致。"""
    if value is None:
        return "—"
    return f"{float(value):.4g}"


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1%}"


@dataclass
class Recommendation:
    method: str
    why: str
    level: str  # default / warn / ack
    fact_refs: list[str] = field(default_factory=list)


def recommend_method(facts: CorrFacts) -> Recommendation:
    """按 R1–R5 给推荐方法；置换永不自动推荐。"""
    max_skew = facts.max_abs_skew
    max_outlier = facts.max_outlier_rate
    gap = facts.linearity_gap
    r_pearson = facts.r_pearson
    r_spearman = facts.r_spearman

    if max_skew > SKEW_STRONG or max_outlier > OUTLIER_STRONG:
        return Recommendation(
            method="spearman",
            why=(
                f"两列偏度 {_num(facts.skew_x)} / {_num(facts.skew_y)}，"
                f"离群率 {_pct(facts.outlier_x)} / {_pct(facts.outlier_y)}，"
                "线性相关系数容易被少数极端点主导，因此推荐 Spearman（单调相关）。"
            ),
            level="ack",
            fact_refs=["skewness", "outlier_rate"],
        )

    if max_skew > SKEW_WARN or max_outlier > OUTLIER_WARN:
        return Recommendation(
            method="spearman",
            why=(
                f"两列偏度 {_num(facts.skew_x)} / {_num(facts.skew_y)}，"
                f"离群率 {_pct(facts.outlier_x)} / {_pct(facts.outlier_y)}，"
                "数据形态偏离对称，推荐 Spearman（单调相关）。"
            ),
            level="warn",
            fact_refs=["skewness", "outlier_rate"],
        )

    if (
        gap is not None
        and gap > NONLINEAR_GAP
        and r_spearman is not None
        and r_pearson is not None
        and abs(r_spearman) > abs(r_pearson)
    ):
        return Recommendation(
            method="spearman",
            why=(
                f"Pearson r={_num(r_pearson)} 与 Spearman ρ_s={_num(r_spearman)} "
                f"相差 {_num(gap)}，可能存在单调但非线性的关系，推荐 Spearman。"
            ),
            level="warn",
            fact_refs=["linearity_gap", "pearson_r", "spearman_rho"],
        )

    if facts.n_pairs < SMALL_N:
        non_normal = any(
            value is not None and value < 0.05
            for value in (facts.normality_x, facts.normality_y)
        )
        if non_normal:
            return Recommendation(
                method="spearman",
                why=(
                    f"成对样本仅 {facts.n_pairs} 对，且至少一列正态性检验未通过，"
                    "小样本下秩相关更稳，推荐 Spearman。"
                ),
                level="warn",
                fact_refs=["pair_n", "normality_p"],
            )

    return Recommendation(
        method="pearson",
        why=(
            f"两列偏度 {_num(facts.skew_x)} / {_num(facts.skew_y)}、"
            f"离群率 {_pct(facts.outlier_x)} / {_pct(facts.outlier_y)} 均在阈值内，"
            "Pearson 适合衡量线性关系。"
        ),
        level="default",
        fact_refs=["skewness", "outlier_rate"],
    )


def _independence_precondition(facts: CorrFacts, independence: dict | None) -> Precondition:
    if not independence:
        return Precondition(
            id="pre_independence",
            name="独立样本",
            fact={"assumed": "independent"},
            threshold="默认按独立样本分析",
            verdict="info",
            handling="按独立样本继续；证据包记录 assumed(default)。",
        )
    rate = float(independence.get("id_duplicate_rate") or 0.0)
    has_time = bool(independence.get("has_datetime"))
    verdict = "warn" if rate > 0 or has_time else "info"
    detail = []
    if rate > 0:
        detail.append(f"ID 重复率 {_pct(rate)}")
    if rate > 0.01:
        detail.append("强提示：建议先按 ID 聚合，再按独立样本分析")
    if has_time:
        detail.append("存在时间列")
    if not detail:
        detail.append("按独立样本继续")
    handling = (
        "；".join(detail) + "；默认按独立样本继续，需勾选确认。"
        if rate > 0 or has_time
        else "按独立样本继续；证据包记录 assumed(default)。"
    )
    return Precondition(
        id="pre_independence",
        name="独立样本",
        fact={
            "id_duplicate_rate": rate,
            "has_datetime": has_time,
        },
        threshold="ID 重复率 >0 提示；>1% 强提示；存在时间列提示",
        verdict=verdict,
        handling=handling,
    )


def build_preconditions(
    facts: CorrFacts,
    method_id: str | None = None,
    independence: dict | None = None,
) -> list[Precondition]:
    """按契约第 6 节生成前提清单；method_id 用于决定是否展示秩相关专属提示。"""
    items: list[Precondition] = [_independence_precondition(facts, independence)]

    if facts.n_pairs < MIN_PAIRS:
        verdict, handling = "fail", "成对样本少于 3 对，无法计算相关；请换列或补数据。"
    elif facts.n_pairs < SMALL_N:
        verdict, handling = "warn", "小样本相关不稳定，请谨慎解读。"
    else:
        verdict, handling = "pass", "—"
    items.append(
        Precondition(
            id="pre_pair_n",
            name="成对样本量",
            fact={"n_pairs": facts.n_pairs},
            threshold=f"≥{SMALL_N} 满足；{MIN_PAIRS}–{SMALL_N - 1} 警示；<{MIN_PAIRS} 阻断",
            verdict=verdict,
            handling=handling,
        )
    )

    sd_x = facts.x.get("sd")
    sd_y = facts.y.get("sd")
    constant = (sd_x is None or float(sd_x) == 0) or (sd_y is None or float(sd_y) == 0)
    items.append(
        Precondition(
            id="pre_constant",
            name="常量列",
            fact={"sd_x": sd_x, "sd_y": sd_y},
            threshold="两列 SD 都必须大于 0",
            verdict="fail" if constant else "pass",
            handling="某一列没有变异，无法计算相关；请换一列。" if constant else "—",
        )
    )

    if facts.max_abs_skew > SKEW_STRONG:
        skew_verdict = "warn"
        skew_handling = (
            "偏度超过 2，强提示：推荐 Spearman；改回 Pearson 时结论可能被极端点主导。"
        )
    elif facts.max_abs_skew > SKEW_WARN:
        skew_verdict = "info"
        skew_handling = (
            "偏度超过 1，提示：推荐 Spearman；不阻断，可改回 Pearson 但需谨慎解读。"
        )
    else:
        skew_verdict, skew_handling = "pass", "—"
    items.append(
        Precondition(
            id="pre_skew",
            name="偏度",
            fact={"skew_x": facts.skew_x, "skew_y": facts.skew_y},
            threshold=f"|偏度| ≤{SKEW_WARN:g} 满足；{SKEW_WARN:g}–{SKEW_STRONG:g} 提示；>{SKEW_STRONG:g} 警告",
            verdict=skew_verdict,
            handling=skew_handling,
        )
    )

    if facts.max_outlier_rate > OUTLIER_STRONG:
        outlier_verdict = "warn"
        outlier_handling = (
            "离群比例超过 10%，强提示：推荐 Spearman；可改回 Pearson 但需注意少数点的影响。"
        )
    elif facts.max_outlier_rate > OUTLIER_WARN:
        outlier_verdict = "info"
        outlier_handling = (
            "离群比例超过 5%，提示：推荐 Spearman；不阻断，可改回 Pearson。"
        )
    else:
        outlier_verdict, outlier_handling = "pass", "—"
    items.append(
        Precondition(
            id="pre_outlier",
            name="离群比例",
            fact={
                "outlier_x": facts.outlier_x,
                "outlier_y": facts.outlier_y,
                "rule_x": facts.outlier_rule_x,
                "rule_y": facts.outlier_rule_y,
            },
            threshold=">5% 提示；>10% 警告",
            verdict=outlier_verdict,
            handling=outlier_handling,
        )
    )

    gap = facts.linearity_gap
    if gap is not None and gap > NONLINEAR_GAP:
        nonlinear_verdict = "warn"
        nonlinear_handling = "可能存在单调但非线性的关系，建议看 Spearman 或散点图。"
    else:
        nonlinear_verdict, nonlinear_handling = "pass", "—"
    items.append(
        Precondition(
            id="pre_nonlinear",
            name="线性性提示",
            fact={
                "r_pearson": facts.r_pearson,
                "r_spearman": facts.r_spearman,
                "linearity_gap": gap,
            },
            threshold=f"|r_p − r_s| > {NONLINEAR_GAP:g} 提示",
            verdict=nonlinear_verdict,
            handling=nonlinear_handling,
        )
    )

    non_normal = any(
        value is not None and value < 0.05
        for value in (facts.normality_x, facts.normality_y)
    )
    if facts.n_pairs < SMALL_N and non_normal:
        norm_verdict = "warn"
        norm_handling = "小样本且正态性未通过，推荐 Spearman。"
    else:
        norm_verdict = "info"
        norm_handling = "大样本下只作信息展示，不作为方法切换依据。"
    items.append(
        Precondition(
            id="pre_normality",
            name="正态性",
            fact={
                "normality_x": facts.normality_x,
                "normality_y": facts.normality_y,
                "test_x": facts.normality_test_x,
                "test_y": facts.normality_test_y,
            },
            threshold="仅当 n<30 且 p<0.05 参与推荐",
            verdict=norm_verdict,
            handling=norm_handling,
        )
    )

    if method_id == "spearman":
        items.append(
            Precondition(
                id="pre_ties",
                name="并列值",
                fact={"ties_x": facts.ties_x, "ties_y": facts.ties_y},
                threshold="并列比例 >20% 时提示",
                verdict="info",
                handling="秩相关按平均秩处理，并列较多时解释需谨慎。",
            )
        )

    if facts.missing_pair_rate >= MISSING_STRONG:
        missing_verdict, missing_handling = "warn", "成对缺失超过 50%，结论只代表完整样本。"
    elif facts.missing_pair_rate >= MISSING_WARN:
        missing_verdict, missing_handling = "warn", "成对缺失超过 30%，请确认缺失机制。"
    else:
        missing_verdict, missing_handling = "pass", "—"
    if facts.excluded_pair_missing_sentinel:
        prefix = "" if missing_handling == "—" else missing_handling.rstrip("。") + "；"
        missing_handling = (
            f"{prefix}其中哨兵转缺失 {facts.excluded_pair_missing_sentinel} 对。"
        )
    items.append(
        Precondition(
            id="pre_missing",
            name="成对缺失",
            fact={
                "excluded_pair_missing": facts.excluded_pair_missing,
                "excluded_pair_missing_native": facts.excluded_pair_missing_native,
                "excluded_pair_missing_sentinel": facts.excluded_pair_missing_sentinel,
                "missing_pair_rate": facts.missing_pair_rate,
            },
            threshold="≥30% 警示；≥50% 强警示",
            verdict=missing_verdict,
            handling=missing_handling,
        )
    )

    if facts.has_count_column:
        items.append(
            Precondition(
                id="pre_count_type",
                name="计数列",
                fact={"x_type": facts.x_type, "y_type": facts.y_type},
                threshold="计数列按连续处理",
                verdict="info",
                handling="计数列已按连续处理；若它是分类编码，请回数据页改类型。",
            )
        )

    return items
