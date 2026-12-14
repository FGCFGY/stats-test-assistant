# -*- coding: utf-8 -*-
"""单组比例卡的计算层：prepare（方案）与后续 run 的入口。

本轮只实现 prepare：输入校验 → 事实 → 前提 → 固定 Wilson 方法。
契约：`docs/01_contracts/任务卡契约/单组比例.md`。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ... import __version__, stats
from ...models import MethodSelection, Precondition, dataclass_to_dict, to_jsonable
from .facts import PropFacts, build_levels, build_prop_facts
from .rules import BOUNDARY, METHOD_LABELS, build_preconditions, recommend_method
from .spec import CARD_ID, CARD_VERSION

ALLOWED_TYPES = {"binary", "constant"}


@dataclass
class PropOptions:
    alpha: float = 0.05


@dataclass
class PreparedProp:
    column: str
    column_type: str
    event_level_index: int
    facts: PropFacts
    method: MethodSelection | None
    preconditions: list[Precondition] = field(default_factory=list)
    block_reason: str | None = None
    boundary: list[str] = field(default_factory=lambda: list(BOUNDARY))
    options: PropOptions = field(default_factory=PropOptions)
    context: object = None

    @property
    def blocked(self) -> bool:
        return self.block_reason is not None


def _column_type(context, name: str) -> str:
    for item in getattr(context, "columns", []):
        if getattr(item, "name", None) == name:
            return str(getattr(item, "inferred_type", "unknown"))
    return "unknown"


def _sample_meta(df: pd.DataFrame, context, sample_extra: dict | None) -> dict:
    extra = sample_extra or {}
    n_after_a = int(len(df))
    n_total_raw = int(
        getattr(context, "n_total_raw", None)
        or getattr(context, "n_total", n_after_a)
        or n_after_a
    )
    return {
        "n_total_raw": n_total_raw,
        "n_after_a": n_after_a,
        "excluded_duplicates": int(getattr(context, "excluded_duplicates", 0) or 0),
        "missing_native": extra.get("missing_native"),
        "missing_sentinel": int(extra.get("missing_sentinel") or 0),
        "sentinel_converted": dict(extra.get("sentinel_converted") or {}),
    }


def _build_facts(
    series: pd.Series,
    column: str,
    column_type: str,
    event_level_index: int,
    meta: dict,
    levels: list[dict] | None = None,
) -> PropFacts:
    return build_prop_facts(
        series,
        column=column,
        column_type=column_type,
        event_level_index=event_level_index,
        n_total_raw=meta["n_total_raw"],
        n_after_a=meta["n_after_a"],
        excluded_duplicates=meta["excluded_duplicates"],
        missing_native=meta["missing_native"],
        missing_sentinel=meta["missing_sentinel"],
        sentinel_converted=meta["sentinel_converted"],
        levels=levels,
    )


def _validate(
    series: pd.Series,
    column_type: str,
    levels: list[dict],
    event_level_index: int | None,
) -> str | None:
    if column_type not in ALLOWED_TYPES:
        return "只支持二分类列；请回数据页把类型改为 binary。"
    valid = series.dropna()
    if valid.empty:
        return "选中列全缺失，无法估计比例。"
    if column_type == "binary" and valid.nunique() > 2:
        return "列类型标为 binary 但数据超过 2 个水平；请回数据页检查类型。"
    if column_type == "constant":
        unique = list(valid.unique())
        if len(unique) != 1 or unique[0] not in (0, 1):
            return "常量列只支持 0/1 边界；其他常量列请先改类型。"
    if not levels:
        return "无法确定事件水平。"
    if event_level_index is None:
        raise ValueError("必须选择事件水平")
    if not 0 <= int(event_level_index) < len(levels):
        raise ValueError("事件水平索引无效")
    return None


def prepare_prop(
    df: pd.DataFrame,
    context,
    column: str,
    event_level_index: int | None,
    options: PropOptions | None = None,
    independence: dict | None = None,
    sample_extra: dict | None = None,
) -> PreparedProp:
    """建立单组比例方案：校验输入 → 事实 → 前提 → 固定 Wilson。

    `df` 必须是 A 处理后的数据（哨兵码已转 NaN）；`sample_extra` 传原生/哨兵
    缺失拆分，供口径块与证据包使用。
    """
    opts = options or PropOptions()
    column_type = _column_type(context, column)
    meta = _sample_meta(df, context, sample_extra)

    if column not in df.columns:
        empty = pd.Series(dtype=float)
        facts = _build_facts(empty, column, column_type, 0, meta, levels=[])
        return PreparedProp(
            column=column,
            column_type=column_type,
            event_level_index=0,
            facts=facts,
            method=None,
            block_reason="事件列不在数据里。",
            options=opts,
            context=context,
        )

    series = df[column]
    binary_domain = column_type in ALLOWED_TYPES
    levels = build_levels(series, binary_domain=binary_domain)
    blocked = _validate(series, column_type, levels, event_level_index)
    if blocked:
        valid = series.dropna()
        facts_series = series if valid.empty else pd.Series(dtype=float)
        facts = _build_facts(
            facts_series,
            column,
            column_type,
            0,
            meta,
            levels=build_levels(facts_series, binary_domain=binary_domain),
        )
        return PreparedProp(
            column=column,
            column_type=column_type,
            event_level_index=0,
            facts=facts,
            method=None,
            block_reason=blocked,
            options=opts,
            context=context,
        )

    index = int(event_level_index)
    facts = _build_facts(series, column, column_type, index, meta, levels=levels)
    if facts.n_analysis == 0:
        return PreparedProp(
            column=column,
            column_type=column_type,
            event_level_index=index,
            facts=facts,
            method=None,
            block_reason="分析样本为 0，无法估计比例。",
            options=opts,
            context=context,
        )

    method = recommend_method(facts, alpha=opts.alpha)
    preconditions = build_preconditions(facts, independence=independence)
    return PreparedProp(
        column=column,
        column_type=column_type,
        event_level_index=index,
        facts=facts,
        method=method,
        preconditions=preconditions,
        options=opts,
        context=context,
    )


@dataclass
class PropRun:
    status: str  # verified / failed
    run_status: str
    method: str
    h0: str
    result: dict
    blocks: dict
    card_extras: dict
    invariants: list[dict]
    facts: dict
    method_card: dict
    sample_flow: dict
    boundary: list[str]
    explanation: dict = field(default_factory=dict)
    seed: int | None = None
    code_version: str = ""
    timestamp: str = ""
    user_choices: dict = field(default_factory=dict)
    analysis_context: dict = field(default_factory=dict)


def run_prop(prepared: PreparedProp, user_choices: dict | None = None) -> PropRun:
    """执行单组比例：Wilson 正式区间 + Clopper-Pearson 对照区间。"""
    if prepared.blocked or prepared.method is None:
        raise ValueError("方案被阻断，不能执行")
    if prepared.method.method != "wilson":
        raise ValueError(f"未知正式方法：{prepared.method.method}")
    facts = prepared.facts
    if facts.n_analysis <= 0 or facts.p_hat is None:
        raise ValueError("分析样本为 0，无法估计比例")

    alpha = float(prepared.method.params.get("alpha", 0.05))
    w_low, w_high = stats.wilson_ci(facts.events, facts.n_analysis, alpha)
    cp_low, cp_high = stats.clopper_pearson_ci(facts.events, facts.n_analysis, alpha)
    result = {
        "p_hat": facts.p_hat,
        "ci_wilson": [w_low, w_high],
        "ci_clopper_pearson": [cp_low, cp_high],
        "ci_width": w_high - w_low,
        "n_analysis": facts.n_analysis,
        "events": facts.events,
        "non_events": facts.non_events,
        "alpha": alpha,
        "method": "wilson",
        "comparison_method": "clopper_pearson",
    }
    blocks = _build_blocks(prepared, result)
    card_extras = _build_card_extras(result)
    invariants = _run_synthetic_invariants() + _check_result_invariants(
        result, facts, blocks
    )
    status = "verified" if all(item["passed"] for item in invariants) else "failed"
    explanation = _build_template_explanation(facts, result)
    choices = dict(user_choices or {})
    choices.setdefault("event_level_index", facts.event_level_index)
    choices.setdefault("event_level_label", facts.event_level_label)

    return PropRun(
        status=status,
        run_status=status,
        method="wilson",
        h0="不适用（估计卡，无 H0）",
        result=result,
        blocks=blocks,
        card_extras=card_extras,
        invariants=invariants,
        facts=facts.as_dict(),
        method_card={
            "method": "wilson",
            "label": METHOD_LABELS["wilson"],
            "params": dict(prepared.method.params),
            "why": prepared.method.why,
            "fact_refs": list(prepared.method.fact_refs),
            "source": prepared.method.source,
            "deviation_reason": prepared.method.deviation_reason,
        },
        sample_flow=_sample_flow(facts),
        boundary=list(prepared.boundary),
        explanation=explanation,
        seed=None,
        code_version=__version__,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        user_choices=choices,
        analysis_context=_analysis_context(prepared),
    )


def _sample_flow(facts: PropFacts) -> dict:
    return {
        "n_total_raw": facts.n_total_raw,
        "excluded_duplicates": facts.excluded_duplicates,
        "n_after_a": facts.n_after_a,
        "missing_native": facts.missing_native,
        "missing_sentinel": facts.missing_sentinel,
        "missing_total": facts.missing_total,
        "missing_rate": facts.missing_rate,
        "n_analysis": facts.n_analysis,
        "events": facts.events,
        "non_events": facts.non_events,
    }


def _build_blocks(prepared: PreparedProp, result: dict) -> dict:
    facts = prepared.facts
    context = prepared.context
    target = getattr(context, "target", None)
    preprocess = getattr(context, "preprocess_config", None)
    sentinel = getattr(context, "sentinel_config", None)
    target_column = getattr(target, "column", None)
    return {
        "estimate": {
            "value": result["p_hat"],
            "ci_low": result["ci_wilson"][0],
            "ci_high": result["ci_wilson"][1],
            "ci_method": "wilson",
            "ci_label": METHOD_LABELS["wilson"],
            "ci_width": result["ci_width"],
            "n_analysis": facts.n_analysis,
            "events": facts.events,
            "non_events": facts.non_events,
            "method_source": "rule",
        },
        "descriptive": {
            "column": facts.column,
            "column_type": facts.column_type,
            "event_level_index": facts.event_level_index,
            "event_level_value": to_jsonable(facts.event_level_value),
            "event_level_label": facts.event_level_label,
            "levels": facts.levels,
            "n_total_raw": facts.n_total_raw,
            "excluded_duplicates": facts.excluded_duplicates,
            "n_after_a": facts.n_after_a,
            "missing_native": facts.missing_native,
            "missing_sentinel": facts.missing_sentinel,
            "missing_total": facts.missing_total,
            "missing_rate": facts.missing_rate,
            "n_analysis": facts.n_analysis,
            "events": facts.events,
            "non_events": facts.non_events,
        },
        "preconditions": [
            dataclass_to_dict(item) for item in prepared.preconditions
        ],
        "caliber": {
            "target": target_column,
            "positive_class": to_jsonable(getattr(target, "positive_value", None)),
            "target_used_for_inference": False,
            "target_column_selected": bool(
                target_column is not None and facts.column == target_column
            ),
            "column": facts.column,
            "column_type": facts.column_type,
            "event_level_index": facts.event_level_index,
            "event_level_value": to_jsonable(facts.event_level_value),
            "event_level_label": facts.event_level_label,
            "alpha": result["alpha"],
            "method": "wilson",
            "comparison_method": "clopper_pearson",
            "method_source": "rule",
            "dedup_mode": getattr(preprocess, "dedup_mode", "keep"),
            "sentinel_config": (
                sentinel.as_dict() if hasattr(sentinel, "as_dict") else {}
            ),
            "type_overrides": (
                getattr(preprocess, "type_overrides", {}) if preprocess else {}
            ),
            "preprocess_config": (
                dataclass_to_dict(preprocess) if preprocess is not None else {}
            ),
            "dataset_instance_id": getattr(context, "dataset_instance_id", None),
            "n_total_raw": facts.n_total_raw,
            "excluded_duplicates": facts.excluded_duplicates,
            "n_after_a": facts.n_after_a,
            "missing_native": facts.missing_native,
            "missing_sentinel": facts.missing_sentinel,
            "n_analysis": facts.n_analysis,
        },
        "boundary": list(prepared.boundary),
    }


def _build_card_extras(result: dict) -> dict:
    w_low, w_high = result["ci_wilson"]
    cp_low, cp_high = result["ci_clopper_pearson"]
    return {
        "method_comparison": {
            "primary": "wilson",
            "methods": [
                {
                    "method": "wilson",
                    "label": METHOD_LABELS["wilson"],
                    "low": w_low,
                    "high": w_high,
                    "width": w_high - w_low,
                },
                {
                    "method": "clopper_pearson",
                    "label": METHOD_LABELS["clopper_pearson"],
                    "low": cp_low,
                    "high": cp_high,
                    "width": cp_high - cp_low,
                },
            ],
        }
    }


def _inv_item(item_id: str, name: str, passed: bool, detail: str) -> dict:
    return {"id": item_id, "name": name, "passed": bool(passed), "detail": detail}


def _run_synthetic_invariants() -> list[dict]:
    """比例函数的合成场景；与 stats 单测互补，进入证据包。"""
    w_zero = stats.wilson_ci(0, 100)
    cp_zero = stats.clopper_pearson_ci(0, 100)
    w_full = stats.wilson_ci(100, 100)
    cp_full = stats.clopper_pearson_ci(100, 100)
    w_small = stats.wilson_ci(1, 1)
    cp_small = stats.clopper_pearson_ci(1, 1)
    w_swap = stats.wilson_ci(3, 10)
    w_swap_other = stats.wilson_ci(7, 10)
    cp_swap = stats.clopper_pearson_ci(3, 10)
    cp_swap_other = stats.clopper_pearson_ci(7, 10)
    return [
        _inv_item(
            "inv_p_zero",
            "零事件的区间上界大于 0",
            w_zero[1] > 0 and cp_zero[1] > 0,
            f"Wilson={w_zero[1]:.6f}；CP={cp_zero[1]:.6f}",
        ),
        _inv_item(
            "inv_p_one",
            "全事件的区间下界小于 1",
            w_full[0] < 1 and cp_full[0] < 1,
            f"Wilson={w_full[0]:.6f}；CP={cp_full[0]:.6f}",
        ),
        _inv_item(
            "inv_n_one",
            "n=1 可计算且不崩溃",
            len(w_small) == 2 and len(cp_small) == 2,
            f"Wilson={w_small}；CP={cp_small}",
        ),
        _inv_item(
            "inv_event_swap",
            "事件水平交换后区间翻转",
            abs(w_swap[0] - (1 - w_swap_other[1])) < 1e-12
            and abs(cp_swap[0] - (1 - cp_swap_other[1])) < 1e-12,
            "p' = 1−p；CI' = [1−high, 1−low]",
        ),
        _inv_item(
            "inv_method_compare",
            "Wilson/CP 都包含点估计",
            w_swap[0] <= 0.3 <= w_swap[1] and cp_swap[0] <= 0.3 <= cp_swap[1],
            f"Wilson={w_swap}；CP={cp_swap}",
        ),
    ]


def _check_result_invariants(result: dict, facts: PropFacts, blocks: dict) -> list[dict]:
    p_hat = result["p_hat"]
    w_low, w_high = result["ci_wilson"]
    cp_low, cp_high = result["ci_clopper_pearson"]
    estimate = blocks.get("estimate", {})
    return [
        _inv_item(
            "inv_p_hat_range",
            "样本比例在 [0,1] 内",
            0.0 <= p_hat <= 1.0,
            f"p̂={p_hat:.6f}",
        ),
        _inv_item(
            "inv_wilson_range",
            "Wilson 区间在 [0,1] 内且包含 p̂",
            0.0 <= w_low <= p_hat <= w_high <= 1.0,
            f"[{w_low:.6f}, {w_high:.6f}]",
        ),
        _inv_item(
            "inv_cp_range",
            "Clopper-Pearson 区间在 [0,1] 内且包含 p̂",
            0.0 <= cp_low <= p_hat <= cp_high <= 1.0,
            f"[{cp_low:.6f}, {cp_high:.6f}]",
        ),
        _inv_item(
            "inv_counts",
            "事件数 + 非事件数 = 分析样本",
            result["events"] + result["non_events"] == result["n_analysis"],
            f"{result['events']} + {result['non_events']} = {result['n_analysis']}",
        ),
        _inv_item(
            "inv_width",
            "区间宽度非负",
            result["ci_width"] >= 0,
            f"width={result['ci_width']:.6f}",
        ),
        _inv_item(
            "inv_no_test_block",
            "没有检验块",
            "test" not in blocks,
            f"blocks={sorted(blocks)}",
        ),
        _inv_item(
            "inv_no_p_value",
            "结果中没有 p 值/判定字段",
            "p_value" not in result
            and "decision" not in estimate
            and "statistic" not in estimate,
            "estimate/result 不包含 p_value、decision、statistic",
        ),
        _inv_item(
            "inv_event_level",
            "事件水平有效",
            facts.levels
            and 0 <= facts.event_level_index < len(facts.levels),
            f"index={facts.event_level_index}, label={facts.event_level_label}",
        ),
    ]


def _build_template_explanation(facts: PropFacts, result: dict) -> dict:
    p_hat = result["p_hat"]
    low, high = result["ci_wilson"]
    text = (
        f"样本比例 {p_hat:.1%}，95% CI [{low:.1%}, {high:.1%}]；"
        "这是样本估计，不是总体真值。"
        "本卡是估计卡，没有 H0，也没有 p 值；"
        "95% CI 表示长期覆盖率，不是单次概率。"
    )
    if facts.n_analysis <= 9:
        text += "小样本强警示：区间很宽，不能作为正式决策依据。"
    if facts.is_constant:
        text += (
            "样本只有一个有效水平，只能说明本次样本中的比例，"
            "不能推断总体不存在另一类。"
        )
    if facts.missing_sentinel:
        text += f"其中哨兵转缺失 {facts.missing_sentinel} 行。"
    boundary_refs = [
        "no_h0",
        "no_p_value",
        "ci_not_probability",
        "missing_not_imputed",
        "independence_disclosure",
    ]
    if facts.is_constant:
        boundary_refs.append("constant_column_caution")
    return {
        "text": text,
        "fact_refs": [
            "n_analysis",
            "events",
            "non_events",
            "p_hat",
            "ci_low",
            "ci_high",
            "missing_rate",
        ],
        "boundary_refs": boundary_refs,
        "source": "template",
    }


def _analysis_context(prepared: PreparedProp) -> dict:
    context = prepared.context
    target = getattr(context, "target", None)
    preprocess = getattr(context, "preprocess_config", None)
    sentinel = getattr(context, "sentinel_config", None)
    target_column = getattr(target, "column", None)
    return {
        "target": target_column,
        "positive_class": to_jsonable(getattr(target, "positive_value", None)),
        "positive_label": getattr(target, "positive_label", None),
        "negative_label": getattr(target, "negative_label", None),
        "target_confirmed": bool(getattr(context, "target_confirmed", False)),
        "column": prepared.column,
        "column_type": prepared.column_type,
        "event_level_index": prepared.facts.event_level_index,
        "event_level_value": to_jsonable(prepared.facts.event_level_value),
        "event_level_label": prepared.facts.event_level_label,
        "target_column_selected": bool(
            target_column is not None and prepared.column == target_column
        ),
        "target_used_for_inference": False,
        "n_total_raw": prepared.facts.n_total_raw,
        "n_after_a": prepared.facts.n_after_a,
        "sentinel_config": (
            sentinel.as_dict() if hasattr(sentinel, "as_dict") else {}
        ),
        "type_overrides": (
            getattr(preprocess, "type_overrides", {}) if preprocess else {}
        ),
        "preprocess_config": (
            dataclass_to_dict(preprocess) if preprocess is not None else {}
        ),
        "dataset_instance_id": getattr(context, "dataset_instance_id", None),
        "data_rules_version": getattr(context, "data_rules_version", None),
    }


def write_prop_evidence(run: PropRun, prepared: PreparedProp, out_dir) -> dict[str, Path]:
    """单组比例证据包：evidence.json + report.md；只增不删。"""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    context = prepared.context
    payload = {
        "card_id": CARD_ID,
        "card_version": CARD_VERSION,
        "card_type": "estimate",
        "status": run.status,
        "run_status": run.run_status,
        "method": run.method,
        "comparison_method": run.result.get("comparison_method"),
        "alpha": run.result.get("alpha"),
        "data_fingerprint": getattr(context, "data_fingerprint", None),
        "dataset_instance_id": getattr(context, "dataset_instance_id", None),
        "analysis_context": run.analysis_context,
        "analysis_sample": run.sample_flow,
        "facts": run.facts,
        "method_card": run.method_card,
        "preconditions": run.blocks.get("preconditions", []),
        "result": run.result,
        "card_extras": run.card_extras,
        "invariants": run.invariants,
        "explanation": run.explanation,
        "user_choices": run.user_choices,
        "seed": run.seed,
        "code_version": run.code_version,
        "timestamp": run.timestamp,
        "boundary": run.boundary,
        "blocks": run.blocks,
        "sample_flow": run.sample_flow,
    }
    evidence_path = target_dir / "evidence.json"
    evidence_path.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    result = run.result
    preconditions = run.blocks.get("preconditions", [])
    lines = [
        "# 单组比例 · 证据报告",
        "",
        f"- 卡片：{CARD_ID} {CARD_VERSION}（估计卡）",
        f"- 状态：{run.status}",
        "- 正式方法：Wilson；对照：Clopper-Pearson；α=0.05",
        (
            f"- 分析样本：n={result['n_analysis']:,}；"
            f"事件={result['events']:,}；非事件={result['non_events']:,}"
        ),
        f"- 样本比例：{result['p_hat']:.2%}",
        (
            "- 95% CI（Wilson）："
            f"[{result['ci_wilson'][0]:.2%}, {result['ci_wilson'][1]:.2%}]"
        ),
        (
            "- 95% CI（Clopper-Pearson）："
            f"[{result['ci_clopper_pearson'][0]:.2%}, "
            f"{result['ci_clopper_pearson'][1]:.2%}]"
        ),
        (
            f"- 事件水平：{run.facts.get('event_level_label')}；"
            f"缺失：原生 {run.sample_flow['missing_native']:,}，"
            f"哨兵 {run.sample_flow['missing_sentinel']:,}"
        ),
        "",
        "## 前提",
        "",
    ]
    for item in preconditions:
        lines.append(
            f"- {item.get('name')}：{item.get('verdict')}；"
            f"{item.get('handling')}"
        )
    lines += ["", "## 边界", ""]
    for item in run.boundary:
        lines.append(f"- {item}")
    report_path = target_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"evidence": evidence_path, "report": report_path}


PANEL_POINTS = 50
PANEL_REPLICATES = 100
PANEL_SEED = 42
PANEL_SIM_N = 100


def _precision_points(p_hat: float, n_min: int, n_max: int, points: int) -> list[dict]:
    if n_min >= n_max:
        values = [int(n_min)]
    else:
        values = sorted(
            {
                int(round(value))
                for value in np.geomspace(n_min, n_max, points)
            }
        )
    return [
        {
            "n": int(n),
            "half_width": stats.wilson_half_width(p_hat, int(n)),
        }
        for n in values
    ]


def _precision_panel(prepared: PreparedProp, hypothetical_n: int | None) -> dict:
    facts = prepared.facts
    p_hat = float(facts.p_hat)
    current_n = int(facts.n_analysis)
    n_min = min(10, max(1, current_n))
    n_max = max(10000, current_n)
    data = {
        "p_hat": p_hat,
        "current_n": current_n,
        "current_half_width": stats.wilson_half_width(p_hat, current_n),
        "n_min": n_min,
        "n_max": n_max,
        "points": _precision_points(p_hat, n_min, n_max, PANEL_POINTS),
        "note": "假设情景：p̂ 固定，仅用于理解精度，不是重新分析，也不改变正式结果。",
    }
    if hypothetical_n is not None:
        target_n = int(hypothetical_n)
        if target_n <= 0:
            raise ValueError("假设样本量必须大于 0")
        data["hypothetical"] = {
            "n": target_n,
            "half_width": stats.wilson_half_width(p_hat, target_n),
        }
    return data


def _coverage_panel(
    prepared: PreparedProp,
    true_p: float | None,
    sim_n: int,
    seed: int,
    replicates: int,
) -> dict:
    facts = prepared.facts
    p = float(facts.p_hat if true_p is None else true_p)
    clamped = False
    if p < 0.001:
        p, clamped = 0.001, True
    elif p > 0.999:
        p, clamped = 0.999, True
    sim_n = int(sim_n)
    replicates = int(replicates)
    seed = int(seed)
    if not 10 <= sim_n <= 500:
        raise ValueError("模拟 n 必须在 10 与 500 之间")
    if not 10 <= replicates <= 1000:
        raise ValueError("模拟次数必须在 10 与 1000 之间")

    rng = np.random.default_rng(seed)
    counts = rng.binomial(sim_n, p, size=replicates)
    intervals: list[dict] = []
    covered = 0
    for count in counts:
        low, high = stats.wilson_ci(int(count), sim_n)
        cover = bool(low <= p <= high)
        covered += int(cover)
        intervals.append({"low": low, "high": high, "cover": cover})
    missed = replicates - covered
    return {
        "true_p": p,
        "sim_n": sim_n,
        "seed": seed,
        "replicates": replicates,
        "intervals": intervals,
        "covered": covered,
        "missed": missed,
        "coverage_rate": covered / replicates,
        "clamped": clamped,
        "note": (
            "原理演示：100 次模拟的覆盖率有噪声，不是本次数据结果，"
            "不能用来推断当前总体，也不进入证据包。"
        ),
    }


def build_prop_panel(
    prepared: PreparedProp,
    mode: str = "precision",
    true_p: float | None = None,
    sim_n: int = PANEL_SIM_N,
    seed: int = PANEL_SEED,
    replicates: int = PANEL_REPLICATES,
    hypothetical_n: int | None = None,
) -> dict:
    """稳健性面板：precision（04 精度曲线）或 coverage（05 覆盖模拟）。

    面板只读 prepared 的事实，不改变主结果、不写 status、不进正式证据。
    """
    if prepared.blocked or prepared.method is None:
        raise ValueError("方案被阻断，无法生成稳健性面板")
    if prepared.facts.n_analysis <= 0 or prepared.facts.p_hat is None:
        raise ValueError("分析样本为 0，无法生成稳健性面板")
    if mode not in {"precision", "coverage"}:
        raise ValueError(f"未知面板模式：{mode}")

    base = {
        "card_id": CARD_ID,
        "mode": mode,
        "p_hat": prepared.facts.p_hat,
        "n_analysis": prepared.facts.n_analysis,
    }
    if mode == "precision":
        return {**base, **_precision_panel(prepared, hypothetical_n)}
    return {
        **base,
        **_coverage_panel(prepared, true_p, sim_n, seed, replicates),
    }
