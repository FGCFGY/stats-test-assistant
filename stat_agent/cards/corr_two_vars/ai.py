# -*- coding: utf-8 -*-
"""关系卡的 agent1：在白名单内选方法；失败由调用方回退规则推荐。

与均值卡共用 llm_client 与 JSON 解析，但提示词、事实投影、白名单、校验规则都是
本卡自己的——H0 随方法不同，不能套用均值卡的 "mu1 = mu2"。
"""

from __future__ import annotations

import json

from ... import llm_client
from ...agents import (
    _COMMON_NUMBERS,
    _check_numbers,
    _parse_json,
    _precondition_summary,
)
from ...models import MethodSelection
from .facts import CorrFacts
from .rules import BOUNDARY_ITEMS, METHOD_LABELS

ALLOWED_METHODS = ("pearson", "spearman", "permutation_corr")
ALLOWED_FACT_REFS = {
    "pair_n", "skewness", "outlier_rate", "linearity_gap",
    "normality_p", "missing_pair_rate", "ties", "pearson_r", "spearman_rho",
}
H0_BY_METHOD = {
    "pearson": "总体线性相关系数 ρ = 0",
    "spearman": "总体秩相关系数 ρ_s = 0",
    "permutation_corr": "以 Pearson r 为统计量的独立性检验（两变量独立）",
}


def compact_facts(facts: CorrFacts) -> dict:
    """给模型看的事实投影：只给判定所需的数字，不给原始数据。"""
    return {
        "x": facts.x_name,
        "y": facts.y_name,
        "x_type": facts.x_type,
        "y_type": facts.y_type,
        "n_pairs": facts.n_pairs,
        "missing_pair_rate": facts.missing_pair_rate,
        "skew_x": facts.skew_x,
        "skew_y": facts.skew_y,
        "outlier_x": facts.outlier_x,
        "outlier_y": facts.outlier_y,
        "r_pearson": facts.r_pearson,
        "r_spearman": facts.r_spearman,
        "linearity_gap": facts.linearity_gap,
        "normality_x": facts.normality_x,
        "normality_y": facts.normality_y,
        "ties_x": facts.ties_x,
        "ties_y": facts.ties_y,
    }


def validate(card: dict, facts: CorrFacts) -> list[str]:
    problems: list[str] = []
    if not isinstance(card, dict):
        return ["输出不是 JSON 对象"]
    method = card.get("method")
    if method not in ALLOWED_METHODS:
        problems.append(f"method 不在允许集合 {ALLOWED_METHODS}：{method}")

    params = card.get("params") or {}
    if not isinstance(params, dict):
        problems.append("params 必须是对象")
        params = {}
    alpha = params.get("alpha", 0.05)
    if not isinstance(alpha, (int, float)) or not 0.01 <= float(alpha) <= 0.10:
        problems.append("alpha 必须在 0.01–0.10 之间")
    if params.get("tail", "two-sided") != "two-sided":
        problems.append("本版只支持 two-sided")

    why = card.get("why")
    if not isinstance(why, str) or len(why.strip()) < 5:
        problems.append("why 不能为空，至少 5 个字符")

    refs = card.get("fact_refs") or []
    if not isinstance(refs, list) or not set(refs) <= ALLOWED_FACT_REFS:
        problems.append(f"fact_refs 必须来自 {sorted(ALLOWED_FACT_REFS)}")

    if method == "spearman" and facts.n_pairs < 10:
        problems.append("spearman 要求成对样本 ≥ 10")
    if method == "pearson":
        risky = (
            facts.max_abs_skew > 1
            or facts.max_outlier_rate > 0.05
            or (facts.linearity_gap is not None and facts.linearity_gap > 0.15)
        )
        if risky and not card.get("deviation_reason"):
            problems.append("数据偏态 / 离群 / 非线性明显时选 pearson，必须写 deviation_reason")
    return problems


def agent1_select_corr_method(
    facts: CorrFacts,
    preconditions,
    *,
    alpha: float = 0.05,
    bootstrap: int = 1000,
    seed: int = 42,
    max_attempts: int = 2,
) -> MethodSelection | None:
    """让 agent1 在三种关系定义里选一个；失败返回 None。"""
    system = """你是统计检验助手的方法选择员（agent1）。你不计算、不改数据、不换 H0，只从允许的方法里选一个，并填写参数。

硬约束：
1. 只能从 allowed_methods 里选一个；
2. 三种方法对应三种 H0，不要混用：pearson 是 ρ = 0；spearman 是 ρ_s = 0；permutation_corr 是“两变量独立”；
3. spearman 要求成对样本 ≥ 10；
4. 数据偏态（|偏度|>1）、离群率 >5% 或线性差距 >0.15 时选 pearson，必须写 deviation_reason；
5. 正式 α 由系统固定，不要自行修改；即使输出 alpha，系统也会覆盖；
6. 只输出 JSON，不要 markdown、不要解释文字。"""
    user = (
        "【任务卡】corr_two_vars（两变量相关）\n"
        + "\n".join(f"H0（{METHOD_LABELS[key]}）: {text}" for key, text in H0_BY_METHOD.items())
        + f"\nallowed_methods: {list(ALLOWED_METHODS)}\n\n"
        "【数据事实】\n"
        f"{json.dumps(compact_facts(facts), ensure_ascii=False, indent=2)}\n\n"
        "【前提检查】\n"
        f"{json.dumps(_precondition_summary(preconditions), ensure_ascii=False, indent=2)}\n\n"
        "【输出格式】\n"
        '{"method":"pearson|spearman|permutation_corr",'
        '"params":{"alpha":0.05,"tail":"two-sided"},'
        '"why":"...",'
        '"fact_refs":["pair_n","skewness","outlier_rate","linearity_gap"],'
        '"deviation_reason":null}\n'
        "置换次数 B 和 seed 由系统给定，不要输出。\n"
        "只输出 JSON。"
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    problems: list[str] = []
    for _ in range(max_attempts):
        try:
            content = llm_client.chat(messages, json_mode=True, max_tokens=700)
        except llm_client.LLMError:
            return None
        try:
            card = _parse_json(content)
        except Exception as exc:  # noqa: BLE001
            problems = [f"JSON 解析失败：{exc}"]
        else:
            problems = validate(card, facts)
            if not problems:
                method = str(card["method"])
                params = dict(card.get("params") or {})
                params["alpha"] = float(alpha)
                params["tail"] = "two-sided"
                if method == "permutation_corr":
                    params["B"] = bootstrap
                    params["seed"] = seed
                else:
                    params.pop("B", None)
                    params.pop("seed", None)
                return MethodSelection(
                    method=method,
                    params=params,
                    why=str(card.get("why") or ""),
                    fact_refs=list(card.get("fact_refs") or []),
                    source="agent1",
                    deviation_reason=card.get("deviation_reason"),
                )
        messages.append({
            "role": "user",
            "content": "上一次输出未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })
    return None


def _corr_number_values(facts: CorrFacts, test: dict, blocks: dict) -> list[float]:
    """agent4 允许引用的数字：只来自当前结果块与事实。"""
    values: list[float] = []

    def add(value) -> None:
        if isinstance(value, bool) or value is None:
            return
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if number == number and abs(number) != float("inf"):
            values.append(number)

    for key in ("estimate", "ci_low", "ci_high", "p_value", "statistic", "df"):
        add(test.get(key))
    facts_dict = facts.as_dict()
    for key in (
        "n_total",
        "n_pairs",
        "excluded_pair_missing",
        "excluded_pair_missing_native",
        "excluded_pair_missing_sentinel",
        "skew_x",
        "skew_y",
        "outlier_x",
        "outlier_y",
        "normality_x",
        "normality_y",
        "ties_x",
        "ties_y",
        "r_pearson",
        "r_spearman",
        "linearity_gap",
        "missing_pair_rate",
    ):
        add(facts_dict.get(key))
    for side in ("descriptive_x", "descriptive_y"):
        description = facts_dict.get(side) or {}
        for key in ("n", "mean", "median", "sd", "min", "max", "q1", "q3"):
            add(description.get(key))
    caliber = blocks.get("caliber") or {}
    for key in (
        "n_total",
        "n_pairs",
        "excluded_pair_missing",
        "excluded_pair_missing_native",
        "excluded_pair_missing_sentinel",
        "alpha",
        "permutation_B",
    ):
        add(caliber.get(key))
    values.extend(_COMMON_NUMBERS)
    return values


def _validate_agent4_corr(
    card: dict, facts: CorrFacts, test: dict, blocks: dict
) -> list[str]:
    problems: list[str] = []
    if not isinstance(card, dict):
        return ["输出不是 JSON 对象"]
    text = card.get("text")
    if not isinstance(text, str) or not 20 <= len(text.strip()) <= 1500:
        problems.append("text 长度必须在 20–1500 字之间")
    refs = card.get("fact_refs") or []
    if not isinstance(refs, list) or not refs or not set(refs) <= ALLOWED_FACT_REFS:
        problems.append(f"fact_refs 必须非空且来自 {sorted(ALLOWED_FACT_REFS)}")
    boundaries = card.get("boundary_refs") or []
    allowed_boundaries = {key for key, _ in BOUNDARY_ITEMS}
    if (
        not isinstance(boundaries, list)
        or not boundaries
        or not set(boundaries) <= allowed_boundaries
    ):
        problems.append(f"boundary_refs 必须非空且来自 {sorted(allowed_boundaries)}")
    if isinstance(text, str):
        problems.extend(
            _check_numbers(text, _corr_number_values(facts, test, blocks))
        )
    return problems


def agent4_explain_corr(
    facts: CorrFacts,
    test: dict,
    blocks: dict,
    method_card: dict,
    template: dict,
    boundary_items,
    max_attempts: int = 2,
) -> dict | None:
    """关系卡 agent4：只写带事实 ID / 边界 ID 的解释；失败返回 None 由模板兜底。"""
    system = """你是统计检验助手的解释员（agent4）。你不能计算、不能改数字、不能超出边界。

硬约束：
1. 本次是两变量相关，三种方法对应三种 H0：Pearson 是 ρ=0，Spearman 是 ρ_s=0，置换是“两变量独立”；不得混用或写成因果；
2. 文本里的数字只能来自给定的结果块，不能自己计算或编造；
3. 每个关键句都要绑定 fact_refs，只能引用给出的事实 ID；
4. 只能引用给出的 boundary_refs，不能新增边界；
5. 只输出 JSON，不要 markdown、不要解释文字。"""
    prompt_blocks = {
        "test": blocks.get("test"),
        "estimate": blocks.get("estimate"),
        "descriptive": blocks.get("descriptive"),
        "caliber": blocks.get("caliber"),
        "preconditions": blocks.get("preconditions"),
    }
    boundary_prompt = [
        {"id": key, "text": text} for key, text in boundary_items
    ]
    user = (
        "【方法卡】\n"
        f"{json.dumps(method_card, ensure_ascii=False, indent=2, default=str)}\n\n"
        "【结果块】\n"
        f"{json.dumps(prompt_blocks, ensure_ascii=False, indent=2, default=str)}\n\n"
        "【事实】\n"
        f"{json.dumps(compact_facts(facts), ensure_ascii=False, indent=2, default=str)}\n\n"
        "【模板解释（可改写，但数字必须一致）】\n"
        f"{json.dumps(template, ensure_ascii=False, indent=2, default=str)}\n\n"
        f"【允许的 fact_refs】{sorted(ALLOWED_FACT_REFS)}\n"
        f"【允许的 boundary_refs】{json.dumps(boundary_prompt, ensure_ascii=False)}\n\n"
        "【输出格式】\n"
        '{"text":"...","fact_refs":["pair_n","pearson_r"],'
        '"boundary_refs":["no_causality","linear_vs_monotonic"]}\n'
        "只输出 JSON。"
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    problems: list[str] = []
    for _ in range(max_attempts):
        try:
            content = llm_client.chat(messages, json_mode=True, max_tokens=900)
        except llm_client.LLMError:
            return None
        try:
            card = _parse_json(content)
        except Exception as exc:  # noqa: BLE001
            problems = [f"JSON 解析失败：{exc}"]
        else:
            problems = _validate_agent4_corr(card, facts, test, blocks)
            if not problems:
                return {
                    "text": str(card["text"]).strip(),
                    "fact_refs": list(card.get("fact_refs") or []),
                    "boundary_refs": list(card.get("boundary_refs") or []),
                    "source": "agent4",
                }
        messages.append({
            "role": "user",
            "content": "上一次输出未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })
    return None
