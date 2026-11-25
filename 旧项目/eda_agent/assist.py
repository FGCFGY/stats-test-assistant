# -*- coding: utf-8 -*-
"""辅助决策信息与 EDA 说明：程序算数字，AI 只写解读。"""

from __future__ import annotations

import json
import re

from . import llm_client

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def _chat_or_none(messages: list[dict]) -> str | None:
    try:
        return llm_client.chat(messages, json_mode=False)
    except llm_client.LLMError:
        return None


def _guard(content: str, facts_text: str, allowed_extra: set[str] | None = None) -> bool:
    allowed = _numbers(facts_text) | set(allowed_extra or ())
    return _numbers(content) <= allowed


def generate_assist(operation: str, facts: dict, fallback: str) -> str:
    """生成辅助决策信息；数字必须全部来自事实表，否则重试一次后回退模板。"""
    facts_text = json.dumps(facts, ensure_ascii=False, indent=2)
    system = (
        "你是风控 EDA 工具的辅助决策助手。根据给定的事实表，用中文 markdown 写出这项操作的辅助决策信息："
        "包括影响范围、风险提示与建议。所有数字必须逐字来自事实表，禁止编造或换算新数字；不要写“大约 / 可能”。"
    )
    user = f"操作：{operation}\n事实表：\n{facts_text}"
    content = _chat_or_none([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])
    if content and _guard(content, facts_text):
        return content.strip()

    retry_user = user + "\n\n注意：上一次输出包含事实表之外的数字。请重写，所有数字必须逐字出现在事实表中。"
    content = _chat_or_none([
        {"role": "system", "content": system},
        {"role": "user", "content": retry_user},
    ])
    if content and _guard(content, facts_text):
        return content.strip()
    return fallback


def generate_eda_note(facts: dict, fallback: str) -> str:
    """解读统合阶段在 EDA 流程中的位置与意义；不允许出现具体数字（阶段编号除外）。"""
    facts_text = json.dumps(facts, ensure_ascii=False, indent=2)
    system = (
        "你是风控 EDA 工具的教学助手。用中文解释本次「统合阶段（阶段 1–4）」在 EDA 流程中的位置、目的与意义："
        "拿到数据、划分训练 / 测试、清洗、目标分析的顺序为什么这样排。不要写具体数字，不要编造事实。"
    )
    user = f"事实表：\n{facts_text}"
    content = _chat_or_none([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])
    if content and _numbers(content) <= {"1", "4"}:
        return content.strip()
    return fallback
