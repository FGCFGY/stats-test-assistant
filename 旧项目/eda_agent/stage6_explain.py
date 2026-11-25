# -*- coding: utf-8 -*-
"""阶段 6 · agent4 解读：只解读描述统计与转换事实，不写处置结论。

输出四段（做了什么 / 为什么 / 结果如何 / 局限），数字必须来自 facts / transform；
模型不可用或数字越界时回退程序模板。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from . import llm_client
from .stage5_explain import _flatten_numbers, _unknown_numbers

TYPE_LABELS = {
    "continuous": "连续型",
    "count": "计数型",
    "categorical": "类别型",
    "binary": "二值型",
    "constant": "单值列",
    "all_missing": "全缺失",
    "suspected_id": "疑似 ID",
    "unknown": "待确认",
}


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fallback(facts: dict, transform: dict) -> str:
    counts: dict[str, int] = {}
    for item in facts["columns"]:
        counts[item["type"]] = counts.get(item["type"], 0) + 1
    records = transform.get("columns") or []
    converted_rows = sum(item["rows"] for item in records)
    type_text = "、".join(
        f"{TYPE_LABELS.get(key, key)} {value}" for key, value in counts.items()
    ) or "无"
    if records:
        convert_text = (
            f"转换 {len(records)} 列、共 {converted_rows} 行；"
            f"涉及列：{'、'.join(item['column'] for item in records)}。"
        )
    else:
        convert_text = "未转换任何列，v2 为 v1 副本。"

    return "\n".join([
        "# 阶段 6 · 单变量分析解读",
        "",
        "## 做了什么",
        "",
        f"对 {len(facts['columns'])} 个特征列做了类型判定，确认后生成连续型与离散型的分布概括，"
        "并对编码型伪值做三证登记。",
        "",
        "## 为什么",
        "",
        "先定类型，是为了让后续用对尺子：连续型看分布与偏斜，离散型看频数与空档；"
        "伪值先登记再转换，是为了不把真实极值误当缺失。",
        "",
        "## 结果如何",
        "",
        f"- 类型分布：{type_text}。",
        f"- 伪值处理：{convert_text}",
        f"- v2 行数：{transform.get('rows', facts['dataset']['n_rows'])}，与 v1 一致。",
        "",
        "## 局限",
        "",
        "异常值判定（M6-9~M6-16）本期未做；极端值计数只作描述，不判身份、不处置。"
        "伪值转换只覆盖高置信度候选，中低置信度只登记。",
    ])


def _digest(facts: dict, transform: dict) -> dict:
    return {
        "n_rows": facts["dataset"]["n_rows"],
        "n_columns": len(facts["columns"]),
        "types": {item["column"]: item["type"] for item in facts["columns"]},
        "missing": {
            item["column"]: {
                "n": item["n"],
                "m": item["m"],
                "missing_rate": item["missing_rate"],
            }
            for item in facts["columns"]
            if item["m"] > 0
        },
        "pseudo": {
            item["column"]: [
                {
                    "value": candidate["value"],
                    "count": candidate["count"],
                    "share": candidate["share"],
                    "confidence": candidate["confidence"],
                }
                for candidate in item.get("pseudo_candidates") or []
                if candidate.get("confidence") in ("high", "medium")
            ]
            for item in facts["columns"]
            if item.get("pseudo_candidates")
        },
        "transform": {
            "rows": transform.get("rows"),
            "columns": [
                {
                    "column": item["column"],
                    "values": item["values"],
                    "rows": item["rows"],
                }
                for item in transform.get("columns") or []
            ],
        },
    }


def _allowed_values(facts: dict, transform: dict) -> set[float]:
    allowed = _flatten_numbers(facts) | _flatten_numbers(transform)
    for item in facts.get("columns", []):
        for candidate in item.get("pseudo_candidates") or []:
            try:
                allowed.add(float(candidate["value"]))
            except (TypeError, ValueError):
                pass
    for item in transform.get("columns") or []:
        for value in item.get("values") or []:
            try:
                allowed.add(float(value))
            except (TypeError, ValueError):
                pass
    allowed |= {value * 100 for value in list(allowed) if abs(value) <= 1}
    return allowed


def _strip_columns(text: str, columns: list[str]) -> str:
    """列名里的 30/59/60/89 这类数字不是编造数字，检查前先剔除列名。"""
    for column in sorted(columns, key=len, reverse=True):
        text = text.replace(str(column), "〈列〉")
    return text


def run_agent4(session_dir: Path) -> dict:
    stage6 = session_dir / "stage6"
    facts = _load_json(stage6 / "facts.json")
    if facts is None:
        raise FileNotFoundError("还没有阶段 6 facts，请先完成类型判定。")
    transform = _load_json(stage6 / "transform.json") or {}

    digest = _digest(facts, transform)
    messages = [
        {
            "role": "system",
            "content": (
                "你是风控 EDA 的阶段 6 解读员（agent4）。只根据用户给出的统计摘要写四段解读，"
                "依次使用二级标题：做了什么、为什么、结果如何、局限。"
                "不要给处置建议，不要判断异常值身份，不要编造任何数字；"
                "只能使用摘要里出现的数字。输出 Markdown，不要输出 JSON。"
            ),
        },
        {
            "role": "user",
            "content": "统计摘要：\n" + json.dumps(digest, ensure_ascii=False, indent=2),
        },
    ]

    allowed = _allowed_values(facts, transform)
    column_names = [item["column"] for item in facts["columns"]]
    attempts: list[dict] = []
    text = _fallback(facts, transform)
    source = "program_fallback"

    if llm_client.is_configured():
        for attempt in range(1, 3):
            try:
                content = llm_client.chat(messages, json_mode=False)
            except llm_client.LLMError as exc:
                attempts.append({"attempt": attempt, "error": str(exc)})
                break
            attempts.append({"attempt": attempt, "content": content})
            unknown = _unknown_numbers(_strip_columns(content, column_names), allowed)
            if content.strip() and not unknown:
                text = content.strip()
                source = "agent4"
                break
            messages.append({
                "role": "user",
                "content": "上一次输出包含摘要之外的数字：" + "、".join(f"{value:g}" for value in unknown[:10])
                + "。请只使用摘要中的数字重写。",
            })

    if not text.startswith("# "):
        text = "# 阶段 6 · 单变量分析解读\n\n" + text.strip()
    md_path = stage6 / "explanation.md"
    md_path.write_text(text + "\n", encoding="utf-8")
    json_path = stage6 / "explanation.json"
    json_path.write_text(
        json.dumps({
            "schema_version": "stage6.explanation.v1",
            "source": source,
            "text": text,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    raw_path = stage6 / "agent4_raw.json"
    raw_path.write_text(json.dumps(attempts, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"source": source, "text": text, "path": md_path, "raw": raw_path}
