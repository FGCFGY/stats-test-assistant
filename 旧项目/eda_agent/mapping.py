# -*- coding: utf-8 -*-
"""字段映射：AI 建议 + 人工确认（不允许跳过）。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import llm_client
from .contract import VALID_FAMILIES, VALUE_KINDS

MAPPING_COLUMNS = ["列名", "业务含义", "变量族", "值类型", "合法类别", "是否有序", "合法下限", "合法上限", "0 是否合法", "上限白名单", "来源"]
ZERO_OPTIONS = ("是", "否", "不确定")
_VALUE_KIND_ALIASES = {"amount": "金额", "count": "计数", "rate": "比率", "age": "年龄", "category": "类别"}
RULES_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "字段规则.json"

_SYSTEM_PROMPT = """你是风控截面数据的字段映射助手。用户会给出若干列的列名、类型与少量统计。
请逐列给出：业务含义（不超过 20 字）、变量族、值类型、是否有序、合法下限、合法上限、0 是否合法、合法类别、是否命中上限白名单。
变量族只能从以下取值里选：逾期类、额度使用类、负债收入类、人口属性类、账户数量类、其他。
值类型只能从以下取值里选：金额、计数、比率、年龄、类别、不确定。
是否有序：该列的取值是否有大小顺序；填 true / false / null（不确定）。
合法下限 / 上限只填数字或 null；0 是否合法填 true / false / null。
合法类别：仅当值类型为「类别」时填写，给出该列允许的取值，最多 10 个；不含缺失、不编造；其余情况填空数组。
上限白名单：只有业务含义命中白名单规则的变量，upper_whitelist 才填 true，其余一律 false。
知识文件中的字段规则（必须遵守）：
{rules}
不确定的项用 其他 / 不确定 / null，禁止编造。只输出 JSON：
{{"columns": [{{"name": "...", "meaning": "...", "family": "...", "value_kind": "...", "is_ordinal": null, "lower": null, "upper": null, "zero_ok": null, "categories": [], "upper_whitelist": false}}]}}"""


def _field_rules() -> list[dict]:
    try:
        data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
        return [rule for rule in data.get("规则", []) if isinstance(rule, dict)]
    except Exception:
        return []


def _rules_text() -> str:
    lines: list[str] = []
    for rule in _field_rules():
        keywords = "、".join(str(item) for item in rule.get("含义关键词", []))
        parts: list[str] = []
        if rule.get("合法下限") is not None:
            parts.append(f"合法下限不低于 {rule['合法下限']}")
        if rule.get("上限白名单"):
            parts.append("upper_whitelist 必须为 true")
        if keywords and parts:
            lines.append(f"- 业务含义含「{keywords}」的字段：" + "；".join(parts) + "。")
    return "\n".join(lines) or "- 无额外规则。"


def _parse_float(text) -> float | None:
    value = str(text).strip() if text is not None else ""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _apply_rules(meaning: str, lower_text: str, whitelist: str) -> tuple[str, str]:
    """程序兜底：确保 AI 输出遵守知识文件里的字段规则。"""
    for rule in _field_rules():
        keywords = [str(item) for item in rule.get("含义关键词", [])]
        if not any(keyword and keyword in meaning for keyword in keywords):
            continue
        rule_lower = rule.get("合法下限")
        if rule_lower is not None:
            current = _parse_float(lower_text)
            if current is None or current < float(rule_lower):
                lower_text = str(rule_lower)
        if rule.get("上限白名单"):
            whitelist = "是"
    return lower_text, whitelist


def blank_template(columns: list[str]) -> pd.DataFrame:
    rows = [
        {
            "列名": col,
            "业务含义": "",
            "变量族": "",
            "值类型": "不确定",
            "合法类别": "",
            "是否有序": "不确定",
            "合法下限": "",
            "合法上限": "",
            "0 是否合法": "不确定",
            "上限白名单": "否",
            "来源": "人工",
        }
        for col in columns
    ]
    return pd.DataFrame(rows, columns=MAPPING_COLUMNS)


def _column_profile(df: pd.DataFrame, col: str) -> str:
    series = df[col]
    parts = [f"列名：{col}", f"类型：{series.dtype}"]
    parts.append(f"缺失：{int(series.isna().sum())} / {len(series)}")

    non_null = series.dropna()
    if non_null.empty:
        parts.append("取值：全空")
        return "；".join(parts)

    parts.append(f"唯一值：{int(non_null.nunique())}")
    if pd.api.types.is_numeric_dtype(non_null):
        parts.append(f"最小：{non_null.min()}；最大：{non_null.max()}；中位数：{non_null.median()}")
    else:
        sample = ", ".join(map(str, non_null.unique()[:8]))
        parts.append(f"样例：{sample}")
    return "；".join(parts)


def _parse_json(content: str) -> dict:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise llm_client.LLMError("模型返回的不是合法 JSON，已放弃本次识别。") from exc


def ai_suggest(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """调用模型生成映射建议；返回的表仍可人工修改。"""
    if not columns:
        return blank_template(columns)

    profiles = "\n".join(_column_profile(df, col) for col in columns)
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT.format(rules=_rules_text())},
        {"role": "user", "content": "请为以下列生成字段映射：\n" + profiles},
    ]
    content = llm_client.chat(messages, json_mode=True)
    data = _parse_json(content)

    by_name: dict[str, dict] = {}
    for item in data.get("columns", []):
        if isinstance(item, dict):
            name = str(item.get("name", "")).strip()
            if name in columns:
                by_name[name] = item
    if not by_name:
        raise llm_client.LLMError("模型没有返回可用的字段映射。")

    rows = []
    for col in columns:
        item = by_name.get(col)
        if item is None:
            rows.append({
                "列名": col, "业务含义": "", "变量族": "", "值类型": "不确定", "合法类别": "",
                "是否有序": "不确定", "合法下限": "", "合法上限": "", "0 是否合法": "不确定",
                "上限白名单": "否", "来源": "AI（未返回）",
            })
            continue
        family = str(item.get("family") or "").strip()
        if family not in VALID_FAMILIES:
            family = "其他"
        value_kind = str(item.get("value_kind") or "不确定").strip().removesuffix("型")
        value_kind = _VALUE_KIND_ALIASES.get(value_kind, value_kind)
        if value_kind not in VALUE_KINDS:
            value_kind = "不确定"
        ordinal = item.get("is_ordinal")
        if isinstance(ordinal, str):
            ordinal = {"true": True, "false": False, "是": True, "否": False}.get(ordinal.strip().lower())
        ordinal_text = "是" if ordinal is True else "否" if ordinal is False else "不确定"
        zero = item.get("zero_ok")
        zero_text = "是" if zero is True else "否" if zero is False else "不确定"
        meaning = str(item.get("meaning") or "").strip()[:40]
        lower_text = "" if item.get("lower") is None else str(item.get("lower"))
        whitelist = "是" if item.get("upper_whitelist") is True else "否"
        lower_text, whitelist = _apply_rules(meaning, lower_text, whitelist)
        categories = item.get("categories")
        if isinstance(categories, list):
            category_text = "，".join(str(value).strip() for value in categories if str(value).strip())[:200]
        else:
            category_text = ""
        rows.append({
            "列名": col,
            "业务含义": meaning,
            "变量族": family,
            "值类型": value_kind,
            "合法类别": category_text,
            "是否有序": ordinal_text,
            "合法下限": lower_text,
            "合法上限": "" if item.get("upper") is None else str(item.get("upper")),
            "0 是否合法": zero_text,
            "上限白名单": whitelist,
            "来源": "AI",
        })
    return pd.DataFrame(rows, columns=MAPPING_COLUMNS)
