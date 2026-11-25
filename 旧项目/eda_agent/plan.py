# -*- coding: utf-8 -*-
"""方案生成：读方案矩阵机械生成阶段清单；AI 只能润色。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import llm_client

MATRIX_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "方案矩阵.json"
_NUMBER_PATTERN = re.compile(r"\d+(?:\.\d+)?")
_STAGE_PATTERN = re.compile(r"阶段\s*(\d+)")


def load_matrix() -> dict:
    return json.loads(MATRIX_PATH.read_text(encoding="utf-8"))


def build_stages(matrix: dict, purpose: str, split: bool) -> list[int]:
    stages = list(matrix["purposes"][purpose]["stages"])
    if not split and matrix["split_stage"] in stages:
        stages.remove(matrix["split_stage"])
    return stages


def render_plan(
    matrix: dict,
    purpose: str,
    precision: str,
    split: bool,
    split_ratio: float,
    seed: int,
    target: str,
    mapping: pd.DataFrame,
) -> str:
    purpose_label = matrix["purposes"][purpose]["label"]
    stages = build_stages(matrix, purpose, split)

    if split:
        split_text = f"是（训练 {round(split_ratio * 100)}% / 测试 {round((1 - split_ratio) * 100)}%，随机种子 {seed}）"
    else:
        split_text = "否（全量统计，结论仅作特征工程依据，不用于模型评估）"

    lines = [
        "# 个性化 EDA 方案",
        "",
        f"- 分析目的：{purpose_label}",
        f"- 分析精度：{precision}（{matrix['precision'][precision]}）",
        f"- 目标列：{target}",
        f"- 训练 / 测试划分：{split_text}",
        "",
        "## 阶段清单",
        "",
        "| 顺序 | 阶段 | 说明 |",
        "| --- | --- | --- |",
    ]
    for index, stage in enumerate(stages, 1):
        lines.append(
            f"| {index} | 阶段 {stage} · {matrix['stage_names'][str(stage)]} | {matrix['stage_notes'][str(stage)]} |"
        )
    lines.extend(["", "> 阶段 1–4 在分析界面中合并为一个「统合阶段」页面。"])

    if purpose == "view":
        lines.extend(["", f"## 查看模式说明（{precision}精度）", ""])
        lines.extend(f"- {item}" for item in matrix["view_mode_cuts"][precision])

    lines.extend([
        "",
        "## 字段映射摘要",
        "",
        "| 列名 | 变量族 | 值类型 | 是否有序 | 合法范围 | 0 是否合法 | 上限白名单 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for _, row in mapping.iterrows():
        lower = str(row["合法下限"]).strip()
        upper = str(row["合法上限"]).strip()
        range_text = f"[{lower or '—'}, {upper or '—'}]"
        whitelist = str(row.get("上限白名单", "否")).strip() or "否"
        value_kind = str(row.get("值类型", "不确定")).strip() or "不确定"
        ordinal = str(row.get("是否有序", "不确定")).strip() or "不确定"
        lines.append(
            f"| {row['列名']} | {row['变量族']} | {value_kind} | {ordinal} | {range_text} | {row['0 是否合法']} | {whitelist} |"
        )

    lines.extend([
        "",
        "> 本方案由程序按方案矩阵机械生成，AI 只能润色措辞，不得增删阶段或修改参数。",
    ])
    return "\n".join(lines)


def generate_final_plan(plan_text: str) -> tuple[str, bool]:
    """把程序定稿交给模型，直接生成用户看到的最终方案。

    返回 (最终文本, 是否由 AI 生成)；模型不可用或输出改动了数字 / 阶段时回退程序版。
    """
    system = (
        "你是风控 EDA 工具的方案撰写助手。用户会给你一份由程序定稿的 EDA 方案。"
        "请在完全保留阶段清单、数字、列名与口径的前提下，把它写成用户阅读的最终版方案，语言通顺、结构清晰；"
        "禁止增删阶段、禁止修改任何数字或参数。直接输出 markdown 全文。"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": plan_text},
    ]
    for _ in range(2):
        try:
            content = llm_client.chat(messages, json_mode=False).strip()
        except llm_client.LLMError:
            return plan_text, False
        if (
            content
            and numbers_of(content) == numbers_of(plan_text)
            and _stage_numbers(content) == _stage_numbers(plan_text)
        ):
            return content, True
        messages.append({
            "role": "user",
            "content": "上一次输出改动了数字或阶段清单，请严格保留原方案的数字与阶段，重写。",
        })
    return plan_text, False


def numbers_of(text: str) -> set[str]:
    return set(_NUMBER_PATTERN.findall(text))


def _stage_numbers(text: str) -> set[str]:
    return set(_STAGE_PATTERN.findall(text))
