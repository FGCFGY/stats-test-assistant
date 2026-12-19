# -*- coding: utf-8 -*-
"""历史记录 AI 解读：选择校验、确定性事实表、受限提示词与模型调用。

项目级例外：只服务历史解读页；不写回记录、不进证据包、不保存 prompt/输出。
"""

from __future__ import annotations

import json
import math
from datetime import datetime

from stat_agent import llm_client

from .envelope import ApiError
from .history_store import HistoryStore, index_item

MAX_RECORDS = 5
DISCLAIMER = (
    "AI 自由解读，非正式结论；可能包含模型生成的数字，需人工复核；"
    "不进入证据包，不改变历史记录。"
)

SYSTEM_PROMPT = """你是「统计检验助手」的历史检验解读员（history_interpret）。
你只做非正式参考解读，不做统计判定，不生成新的检验、p 值、置信区间或因果结论。

硬约束：
1. 只能使用用户消息中给出的历史记录与确定性事实表；不得编造数字、字段或结论。
2. 必须区分「记录中的事实」与「你的解读」；不确定时写「不确定」。
3. 不写「显著 / 不显著」式的正式判定；不暗示因果；不做跨数据集比较。
4. 不修改记录，不声称修改；不输出 JSON、markdown 表格或代码。
5. 使用简体中文自然语言，结尾必须单独写一句：
   以上为 AI 非正式解读，需人工复核。"""


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _display_number(value) -> str | None:
    number = _number(value)
    if number is None:
        return None
    return f"{number:.4g}"


def _display_p(value) -> str | None:
    number = _number(value)
    if number is None:
        return None
    if number < 0.001:
        return "< 0.001"
    return f"{number:.4g}"


def _display_pct(value) -> str | None:
    number = _number(value)
    if number is None:
        return None
    return f"{number * 100:.2f}%"


def _display_count(value) -> str | None:
    number = _number(value)
    if number is None:
        return None
    return f"{int(number):,}"


def _decision(value) -> str | None:
    if value in ("reject", "拒绝 H0"):
        return "拒绝 H0"
    if value in ("not_reject", "不拒绝 H0"):
        return "不拒绝 H0"
    if value:
        return str(value)
    return None


def _fact(record_id: str, fact_id: str, label: str, value, display: str | None) -> dict | None:
    if value is None or display is None:
        return None
    return {
        "record_id": record_id,
        "fact_id": fact_id,
        "label": label,
        "value": value,
        "display": display,
    }


def _mean_facts(record: dict) -> list[dict]:
    record_id = record["record_id"]
    result = record.get("result") or {}
    blocks = record.get("blocks") or {}
    test = blocks.get("test") or {}
    estimate = blocks.get("estimate") or {}
    descriptive = blocks.get("descriptive") or {}
    effects = result.get("effect_sizes") or estimate.get("effect_sizes") or []
    hedges = next((item for item in effects if item.get("name") == "hedges_g"), {})
    auc = next((item for item in effects if item.get("name") == "auc"), {})
    groups = descriptive.get("groups") or []
    method = (record.get("method") or {}).get("label") or test.get("method")
    items = [
        _fact(record_id, "mean_diff", "均值差", _number(result.get("estimate")), _display_number(result.get("estimate"))),
        _fact(record_id, "ci_low", "95% CI 下限", _number(result.get("ci_low")), _display_number(result.get("ci_low"))),
        _fact(record_id, "ci_high", "95% CI 上限", _number(result.get("ci_high")), _display_number(result.get("ci_high"))),
        _fact(record_id, "p_value", "p 值", _number(result.get("p_value")), _display_p(result.get("p_value"))),
        _fact(record_id, "decision", "判定", _decision(test.get("decision")), _decision(test.get("decision"))),
        _fact(record_id, "method", "方法", method, method),
        _fact(record_id, "n_analysis", "分析样本", _number(record.get("sample_flow", {}).get("n_analysis")), _display_count(record.get("sample_flow", {}).get("n_analysis"))),
        _fact(record_id, "hedges_g", "Hedges' g", _number(hedges.get("value")), _display_number(hedges.get("value"))),
        _fact(record_id, "auc", "AUC", _number(auc.get("value")), _display_number(auc.get("value"))),
    ]
    if len(groups) >= 2:
        items.append(
            _fact(record_id, "group1_n", f"组 {groups[0].get('label')} 样本量", _number(groups[0].get("n")), _display_count(groups[0].get("n")))
        )
        items.append(
            _fact(record_id, "group2_n", f"组 {groups[1].get('label')} 样本量", _number(groups[1].get("n")), _display_count(groups[1].get("n")))
        )
    return [item for item in items if item]


def _corr_facts(record: dict) -> list[dict]:
    record_id = record["record_id"]
    result = record.get("result") or {}
    blocks = record.get("blocks") or {}
    test = blocks.get("test") or {}
    descriptive = blocks.get("descriptive") or {}
    method = (record.get("method") or {}).get("label") or test.get("method") or result.get("method")
    items = [
        _fact(record_id, "corr", "相关系数", _number(result.get("estimate")), _display_number(result.get("estimate"))),
        _fact(record_id, "ci_low", "95% CI 下限", _number(result.get("ci_low")), _display_number(result.get("ci_low"))),
        _fact(record_id, "ci_high", "95% CI 上限", _number(result.get("ci_high")), _display_number(result.get("ci_high"))),
        _fact(record_id, "p_value", "p 值", _number(result.get("p_value")), _display_p(result.get("p_value"))),
        _fact(record_id, "decision", "判定", _decision(test.get("decision")), _decision(test.get("decision"))),
        _fact(record_id, "method", "方法", method, method),
        _fact(record_id, "n_pairs", "成对样本", _number(descriptive.get("n_pairs")), _display_count(descriptive.get("n_pairs"))),
    ]
    return [item for item in items if item]


def _prop_facts(record: dict) -> list[dict]:
    record_id = record["record_id"]
    result = record.get("result") or {}
    method = (record.get("method") or {}).get("label") or result.get("method")
    wilson = result.get("ci_wilson") or [None, None]
    cp = result.get("ci_clopper_pearson") or [None, None]
    items = [
        _fact(record_id, "p_hat", "样本比例", _number(result.get("p_hat")), _display_pct(result.get("p_hat"))),
        _fact(record_id, "wilson_low", "Wilson 95% CI 下限", _number(wilson[0]), _display_pct(wilson[0])),
        _fact(record_id, "wilson_high", "Wilson 95% CI 上限", _number(wilson[1]), _display_pct(wilson[1])),
        _fact(record_id, "cp_low", "Clopper-Pearson 95% CI 下限", _number(cp[0]), _display_pct(cp[0])),
        _fact(record_id, "cp_high", "Clopper-Pearson 95% CI 上限", _number(cp[1]), _display_pct(cp[1])),
        _fact(record_id, "events", "事件数", _number(result.get("events")), _display_count(result.get("events"))),
        _fact(record_id, "non_events", "非事件数", _number(result.get("non_events")), _display_count(result.get("non_events"))),
        _fact(record_id, "n_analysis", "分析样本", _number(result.get("n_analysis")), _display_count(result.get("n_analysis"))),
        _fact(record_id, "method", "方法", method, method),
    ]
    return [item for item in items if item]


def _missing_facts(record: dict) -> list[dict]:
    record_id = record["record_id"]
    result = record.get("result") or {}
    items = [
        _fact(record_id, "n_columns", "检查列数", _number(result.get("n_columns")), _display_count(result.get("n_columns"))),
        _fact(record_id, "n_complete", "完整行", _number(result.get("n_complete")), _display_count(result.get("n_complete"))),
        _fact(record_id, "n_excluded", "被排除行", _number(result.get("n_excluded")), _display_count(result.get("n_excluded"))),
        _fact(record_id, "excluded_rate", "排除率", _number(result.get("excluded_rate")), _display_pct(result.get("excluded_rate"))),
        _fact(record_id, "n_patterns", "缺失模式数", _number(result.get("n_patterns_total")), _display_count(result.get("n_patterns_total"))),
    ]
    return [item for item in items if item]


_FACT_BUILDERS = {
    "mean_diff_2group": _mean_facts,
    "corr_two_vars": _corr_facts,
    "prop_one_group": _prop_facts,
    "missing_profile": _missing_facts,
}


def build_facts(record: dict) -> list[dict]:
    """从记录里抽取确定性事实；未知卡片返回空表，不猜数字。"""
    builder = _FACT_BUILDERS.get(record.get("card_id"))
    return builder(record) if builder else []


def _same_dataset(records: list[dict]) -> bool:
    """同一 A_i 才允许一起解读；旧记录回退到文件指纹。"""
    datasets = [record.get("dataset") or {} for record in records]
    instance_ids = [str(item.get("instance_id") or "") for item in datasets]
    if any(instance_ids):
        return all(instance_ids) and len(set(instance_ids)) == 1
    fingerprints = {str(item.get("fingerprint") or "") for item in datasets}
    return len(fingerprints) <= 1


def select_records(store: HistoryStore, record_ids: list[str]) -> list[dict]:
    """校验并返回完整记录：1–5 条、存在、verified、同一数据集。"""
    ids: list[str] = []
    for raw in record_ids or []:
        value = str(raw)
        if value not in ids:
            ids.append(value)
    if not ids:
        raise ApiError("HISTORY_SELECTION_EMPTY", "请至少选择 1 条历史记录。", 400)
    if len(ids) > MAX_RECORDS:
        raise ApiError(
            "HISTORY_SELECTION_TOO_MANY",
            f"最多选择 {MAX_RECORDS} 条历史记录。",
            400,
        )

    records = []
    for record_id in ids:
        record = store.get(record_id)
        if record is None:
            raise ApiError(
                "HISTORY_NOT_FOUND",
                f"历史记录不存在：{record_id}。",
                400,
            )
        if record.get("status") != "verified":
            raise ApiError(
                "HISTORY_NOT_VERIFIED",
                "只有 verified 的历史记录可以解读。",
                400,
            )
        records.append(record)

    if not _same_dataset(records):
        raise ApiError(
            "HISTORY_DATASET_MISMATCH",
            "只能选择同一数据实例（同一 A 口径）的记录。",
            400,
        )
    return records


def _records_payload(records: list[dict]) -> list[dict]:
    payload = []
    for record in records:
        payload.append({
            "record_id": record["record_id"],
            "card_id": record["card_id"],
            "title": record["title"],
            "dataset": (record.get("dataset") or {}).get("label", ""),
            "created_at": record["created_at"],
            "headline": record["headline"],
            "method": record.get("method"),
        })
    return payload


def _messages(records: list[dict], facts: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for fact in facts:
        grouped.setdefault(fact["record_id"], []).append({
            "fact_id": fact["fact_id"],
            "label": fact["label"],
            "value": fact["value"],
            "display": fact["display"],
        })
    user = (
        "【选中的历史记录】\n"
        + json.dumps(_records_payload(records), ensure_ascii=False, indent=1)
        + "\n\n【确定性事实表】\n"
        + json.dumps(grouped, ensure_ascii=False, indent=1)
        + "\n\n【任务】\n"
        "1. 逐条说明这次结果回答了什么、关键事实是什么；\n"
        "2. 同一数据集有多条时，说明它们之间能对照什么、不能对照什么；\n"
        "3. 指出这些结果不能下的结论（例如因果、总体预测、跨数据集比较）。\n"
        "只使用以上事实；不确定就写「不确定」。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _model_name() -> str:
    try:
        config = llm_client.load_config()
    except llm_client.LLMError:
        return ""
    return str((config or {}).get("model") or "")


def interpret_history(record_ids: list[str], store: HistoryStore) -> dict:
    """执行一次历史解读；不写入任何文件，prompt 与输出只在内存中。"""
    records = select_records(store, record_ids)
    if not llm_client.is_configured():
        raise llm_client.LLMError(
            "未配置模型 API Key：请填写 config.local.json 或设置 DEEPSEEK_API_KEY。"
        )

    facts = [fact for record in records for fact in build_facts(record)]
    text = llm_client.chat(_messages(records, facts), json_mode=False, max_tokens=1200)
    text = (text or "").strip()
    if not text:
        raise llm_client.LLMError("模型返回了空内容，请重试。")

    return {
        "records": [index_item(record) for record in records],
        "facts": facts,
        "interpretation": {
            "text": text,
            "model": _model_name(),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "disclaimer": DISCLAIMER,
        },
    }
