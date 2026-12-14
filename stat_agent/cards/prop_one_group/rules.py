# -*- coding: utf-8 -*-
"""单组比例卡的规则层：固定方法、前提判定与边界文案。

阈值来自契约 `docs/01_contracts/任务卡契约/单组比例.md` 第 4、6 节；
改阈值必须先改契约，不在这里静默调整。
"""

from __future__ import annotations

from ...models import MethodSelection, Precondition
from .facts import PropFacts

METHOD_LABELS = {
    "wilson": "Wilson",
    "clopper_pearson": "Clopper-Pearson",
}

SMALL_N_STRONG = 9
SMALL_N_WARN = 29
MISSING_WARN = 0.30
MISSING_STRONG = 0.50
EXTREME_MIN_SIDE = 5

# 边界块的稳定 ID；spec.boundary_refs 与本表的顺序、数量必须一致。
BOUNDARY_ITEMS = (
    ("no_h0", "本卡是估计卡，没有 H0，也不做拒绝/不拒绝判定。"),
    ("no_p_value", "本卡不输出 p 值，不能把区间结果写成显著性结论。"),
    ("no_significance", "不能写「显著/不显著」；只能报告比例与 95% CI。"),
    ("ci_not_probability", "95% CI 表示长期覆盖率，不是「p 落在本次区间内的概率是 95%」。"),
    ("no_causality", "本卡不说明因果。"),
    ("no_prediction", "本卡不预测个体是否会发生事件。"),
    ("no_group_comparison", "本卡不比较两组比例；两组差异请用两组比例差异卡。"),
    ("no_threshold_test", "不能把区间与某个业务阈值的包含关系当成检验；本卡不做单样本二项检验。"),
    ("missing_not_imputed", "缺失未插补；complete-case 比例只代表有观测的样本。"),
    ("independence_disclosure", "行与行默认独立；聚类、重复测量会让 CI 偏窄，必须披露。"),
    ("constant_column_caution", "常量列按 p=0/1 处理；样本中未观察到事件/非事件，不能推断总体不存在。"),
)
BOUNDARY = [text for _, text in BOUNDARY_ITEMS]


def recommend_method(facts: PropFacts, alpha: float = 0.05) -> MethodSelection:
    """正式方法固定 Wilson；Clopper-Pearson 只做对照。"""
    return MethodSelection(
        method="wilson",
        params={
            "alpha": float(alpha),
            "tail": "two-sided",
            "comparison": "clopper_pearson",
        },
        why=(
            "正式方法固定为 Wilson；Clopper-Pearson 始终计算并作为保守对照，"
            "不改变正式结论。"
        ),
        fact_refs=["n_analysis", "events", "p_hat"],
        source="rule",
    )


def _pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1%}"


def _sample_n_precondition(facts: PropFacts) -> Precondition:
    n = facts.n_analysis
    if n == 0:
        verdict = "fail"
        handling = "分析样本为 0，无法估计比例；阻断。"
    elif n <= SMALL_N_STRONG:
        verdict = "warn"
        handling = "小样本强警示；区间很宽，不能作为正式决策依据。"
    elif n <= SMALL_N_WARN:
        verdict = "warn"
        handling = "小样本警示；请谨慎解读区间宽度。"
    else:
        verdict = "pass"
        handling = "—"
    return Precondition(
        id="pre_sample_n",
        name="分析样本量",
        fact={"n_analysis": n},
        threshold=(
            f"≥{SMALL_N_WARN + 1} 满足；{SMALL_N_STRONG + 1}–{SMALL_N_WARN} 警示；"
            f"1–{SMALL_N_STRONG} 强警示；0 阻断"
        ),
        verdict=verdict,
        handling=handling,
    )


def _missing_precondition(facts: PropFacts) -> Precondition:
    if facts.missing_rate >= MISSING_STRONG:
        verdict = "warn"
        handling = "缺失超过 50%，强警示；complete-case 比例只代表完整样本。"
    elif facts.missing_rate >= MISSING_WARN:
        verdict = "warn"
        handling = "缺失超过 30%，请确认缺失机制。"
    else:
        verdict, handling = "pass", "—"
    if facts.missing_sentinel:
        prefix = "" if handling == "—" else handling.rstrip("。") + "；"
        handling = f"{prefix}其中哨兵转缺失 {facts.missing_sentinel} 行。"
    return Precondition(
        id="pre_missing",
        name="选中列缺失",
        fact={
            "missing_native": facts.missing_native,
            "missing_sentinel": facts.missing_sentinel,
            "missing_total": facts.missing_total,
            "missing_rate": facts.missing_rate,
        },
        threshold="≥30% 警示；≥50% 强警示",
        verdict=verdict,
        handling=handling,
    )


def _independence_precondition(independence: dict | None) -> Precondition:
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
    facts: PropFacts,
    independence: dict | None = None,
) -> list[Precondition]:
    """按契约第 6 节生成前提清单。"""
    items: list[Precondition] = [
        Precondition(
            id="pre_type",
            name="事件列类型",
            fact={
                "column_type": facts.column_type,
                "column": facts.column,
            },
            threshold="binary，或 constant 且唯一值为 0/1",
            verdict=(
                "pass"
                if facts.column_type in {"binary", "constant"}
                else "fail"
            ),
            handling=(
                "—"
                if facts.column_type in {"binary", "constant"}
                else "只支持二分类列；请回数据页改类型。"
            ),
        ),
        Precondition(
            id="pre_event_level",
            name="事件水平",
            fact={
                "event_level_index": facts.event_level_index,
                "event_level_value": facts.event_level_value,
                "event_level_label": facts.event_level_label,
                "levels": facts.levels,
            },
            threshold="事件水平必须指向存在的水平",
            verdict="pass",
            handling="—",
        ),
        _sample_n_precondition(facts),
        _missing_precondition(facts),
    ]

    if facts.min_events_side < EXTREME_MIN_SIDE:
        items.append(
            Precondition(
                id="pre_extreme",
                name="极端比例",
                fact={
                    "events": facts.events,
                    "non_events": facts.non_events,
                    "min_events_side": facts.min_events_side,
                },
                threshold=f"事件数或非事件数 < {EXTREME_MIN_SIDE} 时警示",
                verdict="warn",
                handling="极端比例；Wilson/CP 区间可能很宽，解释需谨慎。",
            )
        )
    else:
        items.append(
            Precondition(
                id="pre_extreme",
                name="极端比例",
                fact={
                    "events": facts.events,
                    "non_events": facts.non_events,
                    "min_events_side": facts.min_events_side,
                },
                threshold=f"事件数或非事件数 < {EXTREME_MIN_SIDE} 时警示",
                verdict="pass",
                handling="—",
            )
        )

    items.append(
        Precondition(
            id="pre_constant",
            name="常量列",
            fact={
                "is_constant": facts.is_constant,
                "events": facts.events,
                "non_events": facts.non_events,
            },
            threshold="分析样本只有一个水平时警示",
            verdict="warn" if facts.is_constant else "pass",
            handling=(
                "常量列：按 p=0/1 处理；样本中未观察到事件/非事件，不能推断总体不存在。"
                if facts.is_constant
                else "—"
            ),
        )
    )
    items.append(_independence_precondition(independence))
    return items
