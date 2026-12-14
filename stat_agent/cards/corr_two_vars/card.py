# -*- coding: utf-8 -*-
"""两变量相关卡的计算层：prepare（方案）与 run（执行 + 6 个结果块）。

只做本卡自己的口径与结果组织，不改动均值卡；证据包写入仍在 API 层。
契约：`docs/01_contracts/任务卡契约/两变量相关.md`。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from ... import __version__, stats
from ...models import MethodSelection, Precondition, dataclass_to_dict
from .facts import CorrFacts, build_corr_facts
from .rules import (
    BOUNDARY,
    BOUNDARY_ITEMS,
    METHOD_LABELS,
    build_preconditions,
    recommend_method,
)

CARD_ID = "corr_two_vars"
CARD_VERSION = "v0.2"
ALLOWED_TYPES = {"continuous", "count"}


@dataclass
class CorrOptions:
    alpha: float = 0.05
    method: str | None = None  # 用户改选；为空表示用规则推荐
    use_llm: bool = False


@dataclass
class PreparedCorr:
    x: str
    y: str
    x_type: str
    y_type: str
    facts: CorrFacts
    method: MethodSelection | None
    preconditions: list[Precondition] = field(default_factory=list)
    block_reason: str | None = None
    boundary: list[str] = field(default_factory=lambda: list(BOUNDARY))
    options: CorrOptions = field(default_factory=CorrOptions)
    x_values: object = None
    y_values: object = None
    context: object = None

    @property
    def blocked(self) -> bool:
        return self.block_reason is not None


@dataclass
class CorrRun:
    status: str  # verified / failed
    run_status: str
    method: str
    h0: str
    test: dict
    blocks: dict
    invariants: list[dict]
    facts: dict
    method_card: dict
    sample_flow: dict
    boundary: list[str]
    explanation: dict = field(default_factory=dict)
    seed: int = 42
    code_version: str = ""
    timestamp: str = ""
    user_choices: dict = field(default_factory=dict)
    analysis_context: dict = field(default_factory=dict)


def _column_type(context, name: str) -> str:
    for item in getattr(context, "columns", []):
        if getattr(item, "name", None) == name:
            return str(getattr(item, "inferred_type", "unknown"))
    return "unknown"


def _independence_payload(context) -> dict | None:
    """从 A 里取独立性证据；数据层没算过就返回 None（按默认独立处理）。"""
    signals = getattr(context, "independence", None)
    if signals is None:
        return None
    return {
        "id_duplicate_rate": float(getattr(signals, "id_duplicate_rate", 0.0)),
        "has_datetime": bool(getattr(signals, "time_column_candidates", [])),
    }


def _bootstrap_for(n_pairs: int) -> int:
    """B 与正式口径一致：默认 1000；样本 >50000 时降为 500。"""
    return 500 if n_pairs > 50000 else 1000


def prepare_corr(
    df: pd.DataFrame,
    context,
    x: str,
    y: str,
    options: CorrOptions | None = None,
    independence: dict | None = None,
    sample_extra: dict | None = None,
) -> PreparedCorr:
    """建立相关卡方案：校验输入 → 事实 → 前提 → 方法推荐。

    `df` 必须是 A 处理后的数据（哨兵码已转 NaN）；`sample_extra` 传原生/哨兵
    成对缺失拆分，供口径块与证据包使用。
    """
    opts = options or CorrOptions()
    x_type = _column_type(context, x)
    y_type = _column_type(context, y)

    empty_facts = build_corr_facts(
        [],
        [],
        x_name=x,
        y_name=y,
        x_type=x_type,
        y_type=y_type,
        n_total=len(df),
    )
    blocked = _validate(df, x, y, x_type, y_type)
    if blocked:
        return PreparedCorr(
            x=x, y=y, x_type=x_type, y_type=y_type,
            facts=empty_facts, method=None, block_reason=blocked, options=opts,
        )

    facts = build_corr_facts(
        df[x].to_numpy(),
        df[y].to_numpy(),
        x_name=x,
        y_name=y,
        x_type=x_type,
        y_type=y_type,
        n_total=len(df),
        **(sample_extra or {}),
    )
    if facts.n_pairs < 3:
        return PreparedCorr(
            x=x, y=y, x_type=x_type, y_type=y_type,
            facts=facts, method=None,
            block_reason="成对样本少于 3 对，无法计算相关。",
            options=opts,
        )

    x_values, y_values = stats.pair_arrays(df[x].to_numpy(), df[y].to_numpy())

    recommendation = recommend_method(facts)
    bootstrap = _bootstrap_for(facts.n_pairs)
    independence_payload = independence or _independence_payload(context)

    selection = None
    if opts.use_llm:
        from .ai import agent1_select_corr_method

        selection = agent1_select_corr_method(
            facts,
            build_preconditions(facts, independence=independence_payload),
            alpha=opts.alpha,
            bootstrap=bootstrap,
        )
        if selection is None:
            selection = _rule_selection(
                recommendation, opts.alpha, bootstrap,
                note="（AI 不可用，已改用规则推荐）",
            )
    if selection is None:
        selection = _rule_selection(recommendation, opts.alpha, bootstrap)

    if opts.method and opts.method != selection.method:
        if opts.method not in METHOD_LABELS:
            raise ValueError(f"未知方法：{opts.method}")
        deviation = f"用户从 {METHOD_LABELS[selection.method]} 改为 {METHOD_LABELS[opts.method]}"
        if selection.source == "agent1":
            deviation = f"用户从 AI 选的 {METHOD_LABELS[selection.method]} 改为 {METHOD_LABELS[opts.method]}"
        selection = MethodSelection(
            method=opts.method,
            params=_params_for(opts.method, opts.alpha, bootstrap),
            why=selection.why,
            fact_refs=list(selection.fact_refs),
            source="user",
            deviation_reason=deviation,
        )

    preconditions = build_preconditions(
        facts, method_id=selection.method, independence=independence_payload
    )
    return PreparedCorr(
        x=x, y=y, x_type=x_type, y_type=y_type,
        facts=facts, method=selection,
        preconditions=preconditions, options=opts,
        x_values=x_values, y_values=y_values, context=context,
    )


def _params_for(method_id: str, alpha: float, bootstrap: int) -> dict:
    params = {"alpha": alpha, "tail": "two-sided"}
    if method_id == "permutation_corr":
        params["B"] = bootstrap
        params["seed"] = 42
    return params


def _rule_selection(recommendation, alpha: float, bootstrap: int, note: str = "") -> MethodSelection:
    return MethodSelection(
        method=recommendation.method,
        params=_params_for(recommendation.method, alpha, bootstrap),
        why=recommendation.why + note,
        fact_refs=list(recommendation.fact_refs),
        source="rule",
        deviation_reason=None,
    )


def _validate(df: pd.DataFrame, x: str, y: str, x_type: str, y_type: str) -> str | None:
    if x == y:
        return "变量 X 与变量 Y 不能是同一列。"
    for name in (x, y):
        if name not in df.columns:
            return f"列不存在：{name}"
    for name, kind in ((x, x_type), (y, y_type)):
        if kind not in ALLOWED_TYPES:
            return f"{name} 的类型是 {kind}，本期只开放连续与计数变量。"
    return None


def _fallback_selection(prepared: PreparedCorr, detail: str) -> MethodSelection | None:
    """置换不可用时，按 R1–R5 推荐选一个替代方法；置换本身永不作为回退。"""
    recommendation = recommend_method(prepared.facts)
    method = recommendation.method
    if method == "permutation_corr":
        return None
    alpha = (
        float(prepared.method.params.get("alpha", 0.05))
        if prepared.method is not None
        else 0.05
    )
    bootstrap = _bootstrap_for(prepared.facts.n_pairs)
    note = (
        f"置换不可用（{detail}），已改用{METHOD_LABELS[method]}；"
        f"两者 H0 不同：置换检验两变量独立，"
        f"{METHOD_LABELS[method]} 检验 {_h0_text(method)}。"
    )
    return MethodSelection(
        method=method,
        params=_params_for(method, alpha, bootstrap),
        why=f"{note}{recommendation.why}",
        fact_refs=list(recommendation.fact_refs),
        source="fallback",
        deviation_reason=note,
    )


def _build_template_explanation(
    facts: CorrFacts,
    test: dict,
    method_id: str,
    alpha: float,
    fallback_note: str | None,
) -> dict:
    """模板解释：只用结果块里的数字；agent4 失败时原样使用。"""
    estimate = test.get("estimate")
    p_value = test.get("p_value")
    if estimate is None or p_value is None:
        text = "本次结果存在不可用数字，无法给出解释；请查看前提与不变量。"
    else:
        relation = {"pearson": "线性", "spearman": "单调", "permutation_corr": "独立"}[method_id]
        low, high = test.get("ci_low"), test.get("ci_high")
        ci_text = (
            "本次方法不给置信区间"
            if low is None or high is None
            else f"95% CI [{float(low):.4g}, {float(high):.4g}]"
        )
        decision = _decision(p_value, alpha)
        decision_text = "拒绝" if decision == "reject" else "不拒绝"
        text = (
            f"本次使用{METHOD_LABELS[method_id]}检验{facts.x_name}与{facts.y_name}的{relation}关系"
            f"（H0：{_h0_text(method_id)}）。"
            f"成对样本 {facts.n_pairs}；相关系数 {float(estimate):.4g}，{ci_text}，"
            f"p={float(p_value):.4g}。在 α={alpha} 下，{decision_text} H0。"
        )
        if low is not None and high is not None:
            crosses = float(low) <= 0 <= float(high)
            text += "95% CI 跨 0。" if crosses else "95% CI 不跨 0。"
        if facts.excluded_pair_missing_sentinel:
            text += (
                f"成对缺失 {facts.excluded_pair_missing} 对，"
                f"其中哨兵转缺失 {facts.excluded_pair_missing_sentinel} 对。"
            )
    if fallback_note:
        text += fallback_note
    fact_refs = ["pair_n", "missing_pair_rate"]
    fact_refs.append("pearson_r" if method_id == "pearson" else "spearman_rho")
    if method_id == "permutation_corr":
        fact_refs = ["pair_n", "missing_pair_rate", "pearson_r"]
    boundary_refs = ["no_causality", "linear_vs_monotonic", "p_sample_size"]
    if method_id == "permutation_corr" or fallback_note:
        boundary_refs.append("permutation_h0")
    return {
        "text": text,
        "fact_refs": fact_refs,
        "boundary_refs": boundary_refs,
        "source": "template",
    }


def run_corr(
    prepared: PreparedCorr,
    user_choices: dict | None = None,
    progress_callback=None,
) -> CorrRun:
    """执行相关检验，组装 6 个结果块、不变量与解释；置换失败时回退规则方法。"""
    if prepared.blocked or prepared.method is None:
        raise ValueError("方案被阻断，不能执行")

    effective = prepared.method
    method_id = effective.method
    alpha = float(effective.params.get("alpha", 0.05))
    fallback_note = None

    if method_id == "permutation_corr":
        try:
            test = _execute(prepared, method_id, alpha, progress_callback)
        except Exception as exc:  # noqa: BLE001
            fallback = _fallback_selection(prepared, f"计算异常：{exc}")
            if fallback is None:
                raise
            effective = fallback
            test = _execute(prepared, effective.method, alpha)
            fallback_note = effective.deviation_reason
        else:
            if test.get("p_value") is None:
                fallback = _fallback_selection(prepared, "p 值不可用")
                if fallback is None:
                    raise ValueError("置换不可用，且没有可回退的规则方法")
                effective = fallback
                test = _execute(prepared, effective.method, alpha)
                fallback_note = effective.deviation_reason
    else:
        test = _execute(prepared, method_id, alpha)

    method_id = effective.method
    h0 = _h0_text(method_id)
    invariants = _run_invariants(seed=42) + _check_result_invariants(test)
    status = "verified" if all(item["passed"] for item in invariants) else "failed"
    method_card = {
        "method": method_id,
        "label": METHOD_LABELS[method_id],
        "params": effective.params,
        "why": effective.why,
        "fact_refs": effective.fact_refs,
        "source": effective.source,
        "deviation_reason": effective.deviation_reason,
    }
    blocks = _build_blocks(
        prepared, test, method_id, alpha, effective, fallback_note
    )
    template_explanation = _build_template_explanation(
        prepared.facts, test, method_id, alpha, fallback_note
    )
    explanation = template_explanation
    if prepared.options.use_llm:
        from .ai import agent4_explain_corr

        agent_explanation = agent4_explain_corr(
            prepared.facts,
            test,
            blocks,
            method_card,
            template_explanation,
            BOUNDARY_ITEMS,
        )
        if agent_explanation is not None:
            explanation = agent_explanation

    return CorrRun(
        status=status,
        run_status=status,
        method=method_id,
        h0=h0,
        test=test,
        blocks=blocks,
        invariants=invariants,
        facts=prepared.facts.as_dict(),
        method_card=method_card,
        sample_flow={
            "n_total": prepared.facts.n_total,
            "excluded_pair_missing": prepared.facts.excluded_pair_missing,
            "excluded_pair_missing_native": prepared.facts.excluded_pair_missing_native,
            "excluded_pair_missing_sentinel": prepared.facts.excluded_pair_missing_sentinel,
            "sentinel_converted": dict(prepared.facts.sentinel_converted),
            "n_pairs": prepared.facts.n_pairs,
        },
        boundary=list(prepared.boundary),
        explanation=explanation,
        seed=42,
        code_version=__version__,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        user_choices=dict(user_choices or {}),
        analysis_context=_analysis_context(prepared),
    )


def _execute(prepared: PreparedCorr, method_id: str, alpha: float, progress_callback=None) -> dict:
    """按方法执行；样本数组在 prepare 阶段已固定，保证图与数字同源。"""
    x_values, y_values = prepared.x_values, prepared.y_values
    if x_values is None or y_values is None:
        raise ValueError("缺少成对样本数组；请通过 prepare_corr 构建方案")
    if method_id == "pearson":
        return stats.pearson_corr(x_values, y_values, alpha)
    if method_id == "spearman":
        return stats.spearman_corr(x_values, y_values, alpha)
    return stats.permutation_corr(
        x_values,
        y_values,
        B=int(prepared.method.params.get("B", 1000)),
        seed=int(prepared.method.params.get("seed", 42)),
        progress_callback=progress_callback,
    )


def _h0_text(method_id: str) -> str:
    if method_id == "pearson":
        return "总体线性相关系数 ρ = 0"
    if method_id == "spearman":
        return "总体秩相关系数 ρ_s = 0"
    return "以 Pearson r 为统计量的独立性检验"


def _inv_item(item_id: str, name: str, passed: bool, detail: str) -> dict:
    return {"id": item_id, "name": name, "passed": bool(passed), "detail": detail}


def _fmt(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.4g}"


def _check_result_invariants(test: dict) -> list[dict]:
    """当前结果自身的范围检查；与合成场景检查一起进入证据包。"""
    estimate = test.get("estimate")
    p_value = test.get("p_value")
    low, high = test.get("ci_low"), test.get("ci_high")
    return [
        _inv_item(
            "inv_estimate_range",
            "相关系数在 [-1, 1] 内",
            estimate is not None and -1.0000001 <= float(estimate) <= 1.0000001,
            f"估计值 {_fmt(estimate)}",
        ),
        _inv_item(
            "inv_p_range",
            "p 值在 [0, 1] 内",
            p_value is not None and 0.0 <= float(p_value) <= 1.0,
            f"p={_fmt(p_value)}",
        ),
        _inv_item(
            "inv_ci_contains",
            "置信区间包含估计值",
            low is None or high is None or (float(low) <= float(estimate) <= float(high)),
            f"CI=[{_fmt(low)}, {_fmt(high)}]",
        ),
    ]


def _run_invariants(seed: int = 42) -> list[dict]:
    """合同第 8 节的 8 个场景；只用合成数据，不读用户数据。"""
    rng = np.random.default_rng(seed)
    items: list[dict] = []

    x = np.arange(200, dtype=float)
    perfect_pos = stats.pearson_corr(x, x)
    items.append(_inv_item(
        "inv_perfect_pos",
        "完美正相关",
        abs(float(perfect_pos["estimate"]) - 1.0) < 1e-9
        and perfect_pos["ci_low"] == 1.0
        and perfect_pos["ci_high"] == 1.0,
        f"r={_fmt(perfect_pos['estimate'])}，CI=[{_fmt(perfect_pos['ci_low'])}, {_fmt(perfect_pos['ci_high'])}]",
    ))

    perfect_neg = stats.pearson_corr(x, -x)
    items.append(_inv_item(
        "inv_perfect_neg",
        "完美负相关",
        abs(float(perfect_neg["estimate"]) + 1.0) < 1e-9,
        f"r={_fmt(perfect_neg['estimate'])}",
    ))

    significant = 0
    for _ in range(20):
        p_value = stats.pearson_corr(
            rng.normal(size=500), rng.normal(size=500)
        )["p_value"]
        if p_value is not None and float(p_value) < 0.05:
            significant += 1
    items.append(_inv_item(
        "inv_independent",
        "独立样本",
        significant <= 2,
        f"20 次独立模拟中 {significant} 次在 α=0.05 下显著",
    ))

    x_mono = rng.normal(size=500)
    y_mono = np.exp(x_mono)
    pearson = stats.pearson_corr(x_mono, y_mono)
    spearman = stats.spearman_corr(x_mono, y_mono)
    gap = abs(float(spearman["estimate"]) - float(pearson["estimate"]))
    items.append(_inv_item(
        "inv_monotonic_nonlinear",
        "单调非线性",
        abs(float(spearman["estimate"])) > abs(float(pearson["estimate"]))
        and gap > 0.15,
        f"r_p={_fmt(pearson['estimate'])}，ρ_s={_fmt(spearman['estimate'])}，差距 {gap:.4g}",
    ))

    x_u = np.linspace(-3, 3, 500)
    y_u = x_u ** 2
    pearson_u = stats.pearson_corr(x_u, y_u)
    spearman_u = stats.spearman_corr(x_u, y_u)
    items.append(_inv_item(
        "inv_u_shape",
        "U 型关系",
        abs(float(pearson_u["estimate"])) < 0.1
        and abs(float(spearman_u["estimate"])) < 0.1,
        f"r_p={_fmt(pearson_u['estimate'])}，ρ_s={_fmt(spearman_u['estimate'])}",
    ))

    small = stats.pearson_corr([1, 2], [2, 4])
    items.append(_inv_item(
        "inv_small_n",
        "极小样本",
        small["estimate"] is None
        and small["p_value"] is None
        and any("少于 3 对" in item for item in small["warnings"]),
        "成对 n=2 时不计算，返回阻断说明",
    ))

    constant = stats.pearson_corr(np.arange(100), np.full(100, 5.0))
    items.append(_inv_item(
        "inv_constant",
        "常量列",
        constant["estimate"] is None and constant["p_value"] is None,
        "常数列不计算，返回阻断说明",
    ))

    x_missing = np.arange(500, dtype=float)
    y_missing = 0.5 * x_missing
    x_missing[:300] = np.nan
    missing_facts = build_corr_facts(
        x_missing,
        y_missing,
        x_name="x",
        y_name="y",
        x_type="continuous",
        y_type="continuous",
        n_total=500,
    )
    items.append(_inv_item(
        "inv_missing",
        "高缺失",
        missing_facts.n_pairs == 200
        and abs(float(missing_facts.missing_pair_rate) - 0.6) < 1e-9,
        f"n_pairs={missing_facts.n_pairs}，成对缺失率 {missing_facts.missing_pair_rate:.1%}",
    ))
    return items


def _build_blocks(
    prepared: PreparedCorr,
    test: dict,
    method_id: str,
    alpha: float,
    method_selection: MethodSelection | None = None,
    fallback_note: str | None = None,
) -> dict:
    facts = prepared.facts
    selection = method_selection or prepared.method
    estimate = test.get("estimate")
    ci_low, ci_high = test.get("ci_low"), test.get("ci_high")
    ci_degenerate = bool(
        estimate is not None
        and abs(float(estimate)) >= 1
        and ci_low is not None
        and ci_low == ci_high
    )
    ci_note = None
    if ci_degenerate:
        ci_note = "相关系数为 ±1，置信区间退化"
    elif ci_low is None and method_id != "permutation_corr":
        ci_note = next(
            (item for item in test.get("warnings") or [] if "置信区间" in item),
            "置信区间不可用",
        )
    return {
        "test": {
            "method": METHOD_LABELS[method_id],
            "relation": {"pearson": "线性", "spearman": "单调", "permutation_corr": "独立"}[method_id],
            "statistic": test.get("statistic"),
            "df": test.get("df"),
            "p_value": test.get("p_value"),
            "alpha": alpha,
            "decision": _decision(test.get("p_value"), alpha),
            "h0": _h0_text(method_id),
            "source": selection.source if selection else "rule",
            "fallback_note": fallback_note,
        },
        "estimate": {
            "value": estimate,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_degenerate": ci_degenerate,
            "ci_note": ci_note,
            "direction": _direction(estimate),
            "strength": _strength(estimate),
            "zero": 0,
            "ci_crosses_zero": _crosses_zero(ci_low, ci_high),
        },
        "descriptive": {
            "n_pairs": facts.n_pairs,
            "x": {"name": facts.x_name, **facts.x},
            "y": {"name": facts.y_name, **facts.y},
            "excluded_pair_missing": facts.excluded_pair_missing,
            "excluded_pair_missing_native": facts.excluded_pair_missing_native,
            "excluded_pair_missing_sentinel": facts.excluded_pair_missing_sentinel,
            "sentinel_converted": dict(facts.sentinel_converted),
            "missing_pair_rate": facts.missing_pair_rate,
        },
        "preconditions": [
            {
                "id": item.id,
                "name": item.name,
                "fact": item.fact,
                "threshold": item.threshold,
                "verdict": item.verdict,
                "handling": item.handling,
            }
            for item in prepared.preconditions
        ],
        "caliber": {
            "n_total": facts.n_total,
            "excluded_pair_missing": facts.excluded_pair_missing,
            "excluded_pair_missing_native": facts.excluded_pair_missing_native,
            "excluded_pair_missing_sentinel": facts.excluded_pair_missing_sentinel,
            "sentinel_converted": dict(facts.sentinel_converted),
            "n_pairs": facts.n_pairs,
            "alpha": alpha,
            "method": method_id,
            "method_source": selection.source if selection else "rule",
            "x_type": prepared.x_type,
            "y_type": prepared.y_type,
            "permutation_B": selection.params.get("B") if selection else None,
        },
        "boundary": list(prepared.boundary),
    }


def _decision(p_value, alpha: float) -> str:
    if p_value is None:
        return "unavailable"
    return "reject" if float(p_value) < alpha else "not_reject"


def _direction(estimate) -> str:
    if estimate is None:
        return "—"
    return "正相关" if float(estimate) > 0 else ("负相关" if float(estimate) < 0 else "无方向")


def _strength(estimate) -> str:
    if estimate is None:
        return "—"
    value = abs(float(estimate))
    if value < 0.1:
        return "几乎无关"
    if value < 0.3:
        return "弱"
    if value < 0.5:
        return "中等"
    return "强"


def _crosses_zero(low, high) -> bool | None:
    if low is None or high is None:
        return None
    return float(low) <= 0 <= float(high)


ALPHA_GRID = (0.01, 0.05, 0.10, 0.15, 0.20)
ALPHA_FINE = tuple(round(0.01 * step, 2) for step in range(1, 21))
PANEL_METHODS = (
    ("pearson", "Pearson 相关"),
    ("spearman", "Spearman 秩相关"),
    ("permutation_corr", "置换相关"),
)
PANEL_H0 = {
    "pearson": "总体线性相关系数 ρ = 0",
    "spearman": "总体秩相关系数 ρ_s = 0",
    "permutation_corr": "以 Pearson r 为统计量的独立性检验（两变量独立）",
}
OUTLIER_MODES = ("keep", "iqr", "winsorize")


def _iqr_mask(values: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    return (values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)


def _winsorize(values: np.ndarray) -> tuple[np.ndarray, int]:
    low, high = np.percentile(values, [1, 99])
    clipped = np.clip(values, low, high)
    return clipped, int((clipped != values).sum())


def _calibrate_pair(
    x_values, y_values, x_mode: str, y_mode: str
) -> tuple[np.ndarray, np.ndarray, dict]:
    """按面板口径处理两列离群；先剔除、再缩尾，缺失由成对样本保证。"""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    mask = np.ones(len(x), dtype=bool)
    dropped_x = dropped_y = 0
    if x_mode == "iqr" and len(x) >= 4:
        keep = _iqr_mask(x)
        dropped_x = int((~keep).sum())
        mask &= keep
    if y_mode == "iqr" and len(y) >= 4:
        keep = _iqr_mask(y)
        dropped_y = int((~keep).sum())
        mask &= keep
    x, y = x[mask], y[mask]

    clipped_x = clipped_y = 0
    if x_mode == "winsorize" and len(x) >= 4:
        x, clipped_x = _winsorize(x)
    if y_mode == "winsorize" and len(y) >= 4:
        y, clipped_y = _winsorize(y)

    return x, y, {
        "x_outlier": x_mode,
        "y_outlier": y_mode,
        "dropped_x": dropped_x,
        "dropped_y": dropped_y,
        "dropped_total": int((~mask).sum()),
        "winsorized_x": clipped_x,
        "winsorized_y": clipped_y,
        "n_panel": int(len(x)),
    }


def build_corr_panel(
    prepared: PreparedCorr, x_outlier: str = "keep", y_outlier: str = "keep"
) -> dict:
    """探索性面板：三种关系定义 × α 网格，附零分布；不重算主结论、不进证据包。"""
    x, y, caliber = _calibrate_pair(
        prepared.x_values, prepared.y_values, x_outlier, y_outlier
    )
    n_pairs = int(len(x))
    df = max(n_pairs - 2, 1)
    panel_b = _bootstrap_for(n_pairs)

    rows = []
    for method, label in PANEL_METHODS:
        if method == "pearson":
            result = stats.pearson_corr(x, y)
        elif method == "spearman":
            result = stats.spearman_corr(x, y)
        else:
            result = stats.permutation_corr(x, y, B=panel_b, seed=42, return_null=True)

        p_value = result.get("p_value")
        estimate = result.get("estimate")
        row = {
            "method": method,
            "label": label,
            "h0": PANEL_H0[method],
            "estimate": estimate,
            "p_value": p_value,
            "statistic": None,
            "df": None,
            "t_crit": {},
            "null_curve": {"x": [], "y": []},
            "null_values": [],
            "null_kind": "simulated" if method == "permutation_corr" else "t",
            "decision": {
                f"{alpha:.2f}": (
                    "unavailable"
                    if p_value is None
                    else "reject"
                    if float(p_value) < alpha
                    else "not_reject"
                )
                for alpha in ALPHA_GRID
            },
        }
        if method == "permutation_corr":
            row["B"] = panel_b
            null = result.get("null_distribution")
            if null is not None and len(null) > 0:
                step = max(1, len(null) // 400)
                row["null_values"] = [float(value) for value in null[::step]]
                row["r_crit"] = {
                    f"{alpha:.2f}": float(np.quantile(np.abs(null), 1 - alpha))
                    for alpha in ALPHA_FINE
                }
            row["statistic"] = estimate
        else:
            if estimate is not None and abs(float(estimate)) < 1:
                statistic = float(estimate) * (df / (1 - float(estimate) ** 2)) ** 0.5
                row["statistic"] = statistic
                row["null_curve"] = stats.t_null_curve(df, 1.0, estimate=statistic)
            row["df"] = df
            row["t_crit"] = {
                f"{alpha:.2f}": float(scipy_stats.t.ppf(1 - alpha / 2, df))
                for alpha in ALPHA_FINE
            }
        rows.append(row)

    return {
        "card_id": CARD_ID,
        "alpha_grid": list(ALPHA_GRID),
        "rows": rows,
        "current_method": prepared.method.method if prepared.method else None,
        "caliber": caliber,
        "n_main": int(len(prepared.x_values)),
        "permutation_B": panel_b,
        "note": (
            "缺失口径固定为成对移除；离群口径只作用于本面板，主结论不变。"
            "零分布：Pearson / Spearman 为 t(df=n−2) 近似，置换为模拟零分布。"
            "面板不进正式证据包。"
        ),
    }


def _scatter_evidence(prepared: PreparedCorr, limit: int = 800) -> dict:
    """证据包里的散点：与 /pair 相同的成对样本和等距抽样规则。"""
    x = np.asarray(prepared.x_values, dtype=float)
    y = np.asarray(prepared.y_values, dtype=float)
    n_pairs = int(len(x))
    sampled = n_pairs > limit
    if sampled:
        index = np.linspace(0, n_pairs - 1, limit).round().astype(int)
        x, y = x[index], y[index]
    return {
        "sampled": bool(sampled),
        "n_points": int(len(x)),
        "rule": "等距抽样" if sampled else "全量",
        "x": [float(value) for value in x],
        "y": [float(value) for value in y],
    }


def _analysis_context(prepared: PreparedCorr) -> dict:
    context = _context_of(prepared)
    target = getattr(context, "target", None)
    preprocess = getattr(context, "preprocess_config", None)
    sentinel = getattr(context, "sentinel_config", None)
    return {
        "target": getattr(target, "column", None),
        "positive_class": getattr(target, "positive_value", None),
        "positive_label": getattr(target, "positive_label", None),
        "negative_label": getattr(target, "negative_label", None),
        "target_confirmed": bool(getattr(context, "target_confirmed", False)),
        "x": prepared.x,
        "y": prepared.y,
        "n_total": prepared.facts.n_total,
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


def write_corr_evidence(run: CorrRun, prepared: PreparedCorr, out_dir) -> dict[str, Path]:
    """关系卡证据包：evidence.json + report.md；只增不删，由调用方决定目录。"""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    test = run.test
    flow = run.sample_flow
    analysis_sample = {
        "n_total": flow.get("n_total"),
        "excluded_target_missing": 0,
        "excluded_pair_missing": flow.get("excluded_pair_missing"),
        "excluded_pair_missing_native": flow.get("excluded_pair_missing_native"),
        "excluded_pair_missing_sentinel": flow.get("excluded_pair_missing_sentinel"),
        "n_pairs": flow.get("n_pairs"),
    }
    payload = {
        "card_id": CARD_ID,
        "card_version": CARD_VERSION,
        "status": run.status,
        "h0": run.h0,
        "data_fingerprint": getattr(_context_of(prepared), "data_fingerprint", None),
        "analysis_context": _analysis_context(prepared),
        "analysis_sample": analysis_sample,
        "facts": run.facts,
        "method_card": run.method_card,
        "preconditions": run.blocks.get("preconditions", []),
        "result": {
            "estimate": test.get("estimate"),
            "ci": [test.get("ci_low"), test.get("ci_high")],
            "statistic": test.get("statistic"),
            "df": test.get("df"),
            "p_value": test.get("p_value"),
            "n_pairs": run.facts.get("n_pairs"),
        },
        "scatter": _scatter_evidence(prepared),
        "invariants": run.invariants,
        "explanation": run.explanation,
        "user_choices": run.user_choices,
        "seed": run.seed,
        "code_version": run.code_version,
        "timestamp": run.timestamp,
        "boundary": run.boundary,
        "test": run.test,
        "blocks": run.blocks,
        "sample_flow": flow,
    }
    evidence_path = target / "evidence.json"
    evidence_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    estimate = run.blocks["estimate"]
    test_block = run.blocks["test"]
    report_path = target / "report.md"
    lines = [
        "# 两变量相关 · 分析报告",
        "",
        f"- 卡片：{CARD_ID} / {CARD_VERSION}",
        f"- 检验方法：{test_block['method']}（关系定义：{test_block['relation']}）",
        f"- H0：{test_block['h0']}",
        f"- 成对样本：{flow.get('n_pairs')}（剔除成对缺失 {flow.get('excluded_pair_missing')}；"
        f"其中原生 {flow.get('excluded_pair_missing_native')}、"
        f"哨兵转缺失 {flow.get('excluded_pair_missing_sentinel')}）",
        f"- 相关系数：{_fmt(estimate['value'])}（95% CI {_fmt(estimate['ci_low'])} ~ {_fmt(estimate['ci_high'])}）",
        f"- 方向与强度：{estimate['direction']}，{estimate['strength']}",
        f"- p 值：{_fmt(test_block['p_value'])}（α={test_block['alpha']}，{test_block['decision']}）",
        f"- 方法来源：{test_block['source']}",
    ]
    if test_block.get("fallback_note"):
        lines.append(f"- 回退说明：{test_block['fallback_note']}")
    lines += ["", "## 前提检查", ""]
    for item in run.blocks.get("preconditions", []):
        lines.append(
            f"- {item['name']}：{item['verdict']}（{item['threshold']}）；{item['handling']}"
        )
    lines += ["", "## 不变量自检", ""]
    for item in run.invariants:
        flag = "通过" if item["passed"] else "未通过"
        lines.append(f"- {flag} · {item.get('name', item.get('id', ''))}：{item.get('detail', '')}")
    lines += ["", "## 解释", ""]
    explanation = run.explanation or {}
    lines.append(explanation.get("text", "—"))
    lines.append(
        f"\n> 解释来源：{explanation.get('source', 'template')}；"
        f"事实引用：{', '.join(explanation.get('fact_refs', [])) or '—'}；"
        f"边界引用：{', '.join(explanation.get('boundary_refs', [])) or '—'}"
    )
    lines += ["", "## 结论边界", ""]
    lines += [f"- {item}" for item in run.boundary]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"evidence": evidence_path, "report": report_path}


def _context_of(prepared: PreparedCorr):
    return getattr(prepared, "context", None)
