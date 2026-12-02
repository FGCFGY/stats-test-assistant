# -*- coding: utf-8 -*-
"""agent1（选方法）与 agent4（写解释）的受约束调用。"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from . import llm_client
from .models import MethodSelection, Precondition, TestResult

ALLOWED_METHODS = ("welch_t", "student_t", "permutation_mean")
ALLOWED_COLUMN_TYPES = (
    "continuous", "count", "binary", "categorical",
    "ordinal", "id", "constant", "text", "datetime",
)
ALLOWED_FACT_REFS = {
    "group_n", "skewness", "variance_ratio", "outlier_rate",
    "normality_p", "missing_rate", "balance", "sample_flow",
}
ALLOWED_BOUNDARY_REFS = {
    "no_causality", "mean_not_median", "auc_not_prediction",
    "p_sample_size", "variance_note", "skew_note",
}
_COMMON_NUMBERS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 95, 100, 0.001, 0.01, 0.05}
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?%?")


def _parse_json(content: str) -> dict:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def agent_type_suggest(columns: list[dict], max_attempts: int = 2) -> dict[str, str] | None:
    """让模型给出列类型建议；只做建议，不直接生效，失败返回 None。"""
    if not columns:
        return {}
    names = {str(item.get("column")) for item in columns}
    system = """你是统计检验助手的数据字典员。你根据列名、原始 dtype、自动类型、唯一值数和少量样例，判断每一列更适合的类型。

类型只能从 allowed_types 里选：
- continuous：连续数值（金额、年龄、分数等）；
- count：计数（次数、笔数、人数等非负整数）；
- binary：恰好两个取值（0/1、是/否、好/坏等）；
- categorical：无序分类编码；
- ordinal：有明确顺序的分类（等级、评分档位）；
- id：行标识、客户号、流水号；
- constant：只有一个取值；
- text：自由文本；
- datetime：真正的日期时间。

判断原则：
1. 列名语义优先于自动类型，例如“逾期次数”“NumberOfTime30-59DaysPastDueNotWorse”是 count，不是 datetime；
2. 数值列不要因为列名含 time 就判 datetime；只有真正的日期值才判 datetime；
3. 0/1 判 binary；少量整数编码判 categorical，只有在顺序明确时才判 ordinal；
4. 不确定时保留 auto_type，不要硬改；
5. 只输出 JSON，不要 markdown、不要解释文字。"""
    user = (
        "【列信息】\n"
        f"{json.dumps(columns, ensure_ascii=False, indent=2, default=str)}\n\n"
        f"allowed_types: {list(ALLOWED_COLUMN_TYPES)}\n\n"
        "【输出格式】\n"
        '{"types":{"列名":"类型"}}\n'
        "只输出 JSON。"
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    problems: list[str] = []
    for _ in range(max_attempts):
        try:
            content = llm_client.chat(messages, json_mode=True, max_tokens=1500)
        except llm_client.LLMError:
            return None
        try:
            card = _parse_json(content)
        except Exception as exc:  # noqa: BLE001
            problems = [f"JSON 解析失败：{exc}"]
        else:
            types = card.get("types") if isinstance(card, dict) else None
            if not isinstance(types, dict):
                problems = ["缺少 types 对象"]
            else:
                cleaned = {
                    str(name): str(value)
                    for name, value in types.items()
                    if str(name) in names and str(value) in ALLOWED_COLUMN_TYPES
                }
                if cleaned:
                    return cleaned
                problems = ["没有任何合法的列名/类型组合"]
        messages.append({
            "role": "user",
            "content": "上一次输出未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })
    return None


def _compact_facts(facts: dict) -> dict:
    keys = (
        "group", "variable", "variance_ratio", "max_abs_skew",
        "max_outlier_rate", "any_small_sample_non_normal",
        "minority_n", "minority_share", "missing_rates",
    )
    compact = {key: facts.get(key) for key in keys}
    for group_key in ("group1", "group2"):
        group = facts.get(group_key) or {}
        compact[group_key] = {
            key: group.get(key)
            for key in ("label", "n", "mean", "median", "sd", "skewness",
                        "outlier_rate", "normality_p", "normality_test")
        }
    return compact


def _precondition_summary(preconditions: list[Precondition]) -> list[dict]:
    return [
        {"id": item.id, "verdict": item.verdict, "handling": item.handling}
        for item in preconditions
    ]


def _validate_agent1(card: dict, allowed: tuple[str, ...], facts: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(card, dict):
        return ["输出不是 JSON 对象"]
    method = card.get("method")
    if method not in allowed:
        problems.append(f"method 不在允许集合 {allowed}：{method}")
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
    if method == "student_t":
        ratio = facts.get("variance_ratio")
        n1 = int((facts.get("group1") or {}).get("n") or 0)
        n2 = int((facts.get("group2") or {}).get("n") or 0)
        if ratio is None or not 0.5 <= float(ratio) <= 2 or min(n1, n2) < 30:
            problems.append("student_t 不满足方差比 0.5–2 或两组 n≥30")
    if method == "welch_t":
        if (facts.get("max_abs_skew") or 0) > 2 or facts.get("any_small_sample_non_normal"):
            if not card.get("deviation_reason"):
                problems.append("偏度>2 或小样本非正态时选 welch_t，必须写 deviation_reason")
    if method == "permutation_mean":
        if "B" in params and not (isinstance(params["B"], int) and 200 <= params["B"] <= 5000):
            problems.append("置换次数 B 必须在 200–5000")
        if "seed" in params and not isinstance(params["seed"], int):
            problems.append("seed 必须是整数")
    return problems


def agent1_select_method(
    facts: dict,
    preconditions: list[Precondition],
    fallback: MethodSelection,
    alpha: float = 0.05,
    bootstrap: int = 1000,
    seed: int = 42,
    max_attempts: int = 2,
) -> MethodSelection | None:
    """让 agent1 在允许集合内选方法；失败返回 None，由调用方回退规则。"""
    system = """你是统计检验助手的方法选择员（agent1）。你不计算、不改数据、不换 H0，只从允许的方法里选一个，并填写参数。

硬约束：
1. 只能从 allowed_methods 里选一个；
2. H0 固定为 mu1 = mu2（两组均值相等）；
3. student_t 只在方差比 0.5–2、两组 n≥30 时可用；
4. welch_t 在偏度绝对值>2 或小样本非正态时，必须写 deviation_reason；
5. 只输出 JSON，不要 markdown、不要解释文字。"""
    user = (
        "【任务卡】mean_diff_2group\n"
        "H0: mu1 = mu2\n"
        f"allowed_methods: {list(ALLOWED_METHODS)}\n\n"
        "【数据事实】\n"
        f"{json.dumps(_compact_facts(facts), ensure_ascii=False, indent=2)}\n\n"
        "【前提检查】\n"
        f"{json.dumps(_precondition_summary(preconditions), ensure_ascii=False, indent=2)}\n\n"
        "【输出格式】\n"
        '{"method":"welch_t|student_t|permutation_mean",'
        '"params":{"alpha":0.05,"tail":"two-sided"},'
        '"why":"...",'
        '"fact_refs":["group_n","skewness","variance_ratio","outlier_rate","normality_p"],'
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
            problems = _validate_agent1(card, ALLOWED_METHODS, facts)
            if not problems:
                method = str(card["method"])
                params = dict(card.get("params") or {})
                params.setdefault("alpha", alpha)
                params.setdefault("tail", "two-sided")
                if method == "permutation_mean":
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


def _number_values(result: TestResult, blocks: dict, facts: dict) -> list[float]:
    values: list[float] = []

    def add(value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                values.append(number)
        elif isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                return
            if math.isfinite(number):
                values.append(number)

    for key in ("estimate", "ci_low", "ci_high", "p_value", "statistic", "df"):
        add(getattr(result, key, None))
    for key in ("group1", "group2"):
        add((result.n or {}).get(key))
    for effect in result.effect_sizes:
        add(effect.value)
        add(effect.ci_low)
        add(effect.ci_high)
    for group_key in ("group1", "group2"):
        group = facts.get(group_key) or {}
        for key in ("n", "mean", "median", "sd", "q1", "q3", "skewness", "outlier_rate"):
            add(group.get(key))
    for key in ("variance_ratio", "max_abs_skew", "max_outlier_rate", "minority_n", "minority_share"):
        add(facts.get(key))
    flow = blocks.get("sample_flow") or {}
    for key in ("n_total", "excluded_target_missing", "excluded_group_missing",
                "excluded_variable_missing", "excluded_sentinel", "n_analysis"):
        add(flow.get(key))
    values.extend(_COMMON_NUMBERS)
    return values


def _allowed_number_tokens(values: list[float]) -> set[str]:
    tokens: set[str] = set()
    for value in values:
        tokens.add(str(value))
        if value == int(value):
            tokens.add(str(int(value)))
        for fmt in ("{:.1f}", "{:.2f}", "{:.3f}", "{:.4g}", "{:.0f}",
                    "{:.1e}", "{:.2e}", "{:.1%}", "{:.2%}", "{:.8f}"):
            try:
                tokens.add(fmt.format(value))
            except (ValueError, OverflowError):
                pass
    return tokens


def _normalize_number(token: str) -> str:
    return token.replace(",", "").strip().rstrip("%")


def _check_numbers(text: str, values: list[float]) -> list[str]:
    allowed_tokens = _allowed_number_tokens(values)
    problems: list[str] = []
    for token in _NUMBER_RE.findall(text):
        normalized = _normalize_number(token)
        if normalized in allowed_tokens or token in allowed_tokens:
            continue
        try:
            number = float(normalized)
        except ValueError:
            problems.append(f"无法识别的数字：{token}")
            continue
        if token.endswith("%"):
            number = number / 100.0
        if any(abs(number - value) <= max(1e-9, abs(value) * 1e-6) for value in values):
            continue
        if number in _COMMON_NUMBERS:
            continue
        problems.append(f"数字不在结果白名单：{token}")
    return problems


def _validate_agent4(card: dict, result: TestResult, blocks: dict, facts: dict) -> list[str]:
    problems: list[str] = []
    if not isinstance(card, dict):
        return ["输出不是 JSON 对象"]
    text = card.get("text")
    if not isinstance(text, str) or not 20 <= len(text.strip()) <= 1500:
        problems.append("text 长度必须在 20–1500 字之间")
    refs = card.get("fact_refs") or []
    if not isinstance(refs, list) or not set(refs) <= ALLOWED_FACT_REFS:
        problems.append(f"fact_refs 必须来自 {sorted(ALLOWED_FACT_REFS)}")
    boundaries = card.get("boundary_refs") or []
    if not isinstance(boundaries, list) or not set(boundaries) <= ALLOWED_BOUNDARY_REFS:
        problems.append(f"boundary_refs 必须来自 {sorted(ALLOWED_BOUNDARY_REFS)}")
    if isinstance(text, str):
        problems.extend(_check_numbers(text, _number_values(result, blocks, facts)))
    return problems


def agent4_explain(
    result: TestResult,
    blocks: dict,
    facts: dict,
    template_explanation: dict,
    max_attempts: int = 2,
) -> dict | None:
    """让 agent4 写解释；失败返回 None，由调用方回退模板。"""
    system = """你是统计检验助手的解释员（agent4）。你不能计算、不能改数字、不能超出边界。

要求：
1. 文本里的数字只能来自给定的结果块；
2. 每个关键句都要绑定 fact_refs；
3. 只能引用 boundary_refs 里的边界；
4. 只输出 JSON，不要 markdown、不要解释文字。"""
    prompt_blocks = {
        "test": blocks.get("test"),
        "estimate": blocks.get("estimate"),
        "descriptive": blocks.get("descriptive"),
        "sample_flow": blocks.get("sample_flow"),
        "boundary": blocks.get("boundary"),
    }
    user = (
        "【结果块】\n"
        f"{json.dumps(prompt_blocks, ensure_ascii=False, indent=2, default=str)}\n\n"
        "【事实】\n"
        f"{json.dumps(_compact_facts(facts), ensure_ascii=False, indent=2, default=str)}\n\n"
        f"【允许的 fact_refs】{sorted(ALLOWED_FACT_REFS)}\n"
        f"【允许的 boundary_refs】{sorted(ALLOWED_BOUNDARY_REFS)}\n\n"
        "【输出格式】\n"
        '{"text":"...","fact_refs":["group_n","skewness"],'
        '"boundary_refs":["no_causality","mean_not_median"]}\n'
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
            problems = _validate_agent4(card, result, blocks, facts)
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
