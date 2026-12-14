# -*- coding: utf-8 -*-
"""缺失率与模式：run、三个结果块、不变量与证据写入。

检查卡只做描述；没有 H0、p 值、CI，也不接 AI。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .facts import MissingFacts

CARD_ID = "missing_profile"
CARD_VERSION = "v0.1"
CARD_TYPE = "check"
INTENT = "quality"
CODE_VERSION = "v0.1"
SEED = None

BOUNDARY = [
    "本卡是描述性检查，不是显著性检验。",
    "缺失率是样本描述，不是总体缺失概率。",
    "缺失机制（MCAR / MAR / MNAR）不能仅凭本表判定。",
    "complete-case 可能引入选择偏差，本卡不替用户决定是否删除。",
    "本卡不提供填补建议。",
    "本卡不判断缺失是否与目标相关。",
    "哨兵码按 A 的配置处理；不同哨兵配置会改变缺失率。",
    "重复行只按 A 去重；重复专项检查是另一张卡。",
    "结果不包含因果、预测或分组比较。",
]

BOUNDARY_REFS = [
    "descriptive_only",
    "no_significance",
    "missing_mechanism_unknown",
    "complete_case_bias",
    "no_imputation_advice",
    "target_relation_separate",
    "sentinel_config_sensitive",
    "duplicate_separate",
    "no_causal_prediction",
]


@dataclass
class MissingRun:
    status: str | None
    run_status: str
    card_id: str
    card_version: str
    card_type: str
    intent: str
    result: dict
    blocks: dict
    facts: dict
    sample_flow: dict
    invariants: list[dict]
    boundary: list[str]
    explanation: dict
    analysis_context: dict
    user_choices: dict
    block_reason: str | None
    code_version: str
    timestamp: str
    seed: None = SEED


def _context_to_dict(context: Any) -> dict:
    if context is None:
        return {}
    if isinstance(context, dict):
        return dict(context)
    if is_dataclass(context):
        return asdict(context)
    if hasattr(context, "__dict__"):
        return dict(vars(context))
    return {}


def _context_get(context: dict, key: str, default=None):
    return context.get(key, default)


def _data_rules(facts: MissingFacts, context: dict) -> dict:
    sentinel_config = _context_get(context, "sentinel_config") or {}
    return {
        "data_rules_version": _context_get(context, "data_rules_version"),
        "dedup_mode": _context_get(context, "dedup_mode", "unknown"),
        "excluded_duplicates": facts.excluded_duplicates,
        "n_total_raw": facts.n_total_raw,
        "n_after_a": facts.n_after_a,
        "sentinel_enabled": bool(
            _context_get(context, "sentinel_enabled", bool(sentinel_config))
        ),
        "sentinel_config": sentinel_config,
    }


def _top_missing(facts: MissingFacts):
    if not facts.columns:
        return None
    return facts.columns[0]


def _explanation(facts: MissingFacts) -> dict:
    top = _top_missing(facts)
    top_name = top.name if top else "—"
    top_rate = top.missing_rate if top else 0.0
    text = (
        f"本次检查 {len(facts.columns)} 列；A 后 {facts.n_after_a} 行，"
        f"完整行 {facts.complete_case['n_complete']} 行，"
        f"排除 {facts.complete_case['n_excluded']} 行"
        f"（{facts.complete_case['excluded_rate']:.1%}）。"
        f"缺失率最高的列是 {top_name}（{top_rate:.1%}）。"
        "本卡只描述缺失，不做检验，也不能判定缺失机制。"
    )
    return {
        "source": "template",
        "text": text,
        "fact_refs": [
            "n_columns",
            "n_after_a",
            "n_complete",
            "n_excluded",
            "excluded_rate",
            "top_missing_column",
            "top_missing_rate",
        ],
        "boundary_refs": list(BOUNDARY_REFS),
    }


def _descriptive_block(facts: MissingFacts, data_rules: dict) -> dict:
    return {
        "n_columns": len(facts.columns),
        "n_after_a": facts.n_after_a,
        "columns": [item.as_dict() for item in facts.columns],
        "patterns": facts.patterns,
        "complete_case": facts.complete_case,
        "all_missing_rows": facts.patterns["all_missing_rows"],
        "no_missing_rows": facts.patterns["no_missing_rows"],
        "data_rules": data_rules,
    }


def _caliber_block(facts: MissingFacts, context: dict, data_rules: dict) -> dict:
    return {
        "intent": INTENT,
        "card_type": CARD_TYPE,
        "selected_columns": list(facts.selected_columns),
        "default_selection": "all_columns",
        "missing_definition": "native_nan_plus_sentinel",
        "target": facts.target,
        "target_used_for_inference": False,
        "n_total_raw": facts.n_total_raw,
        "excluded_duplicates": facts.excluded_duplicates,
        "n_after_a": facts.n_after_a,
        "dedup_mode": data_rules["dedup_mode"],
        "sentinel_enabled": data_rules["sentinel_enabled"],
        "sentinel_config": data_rules["sentinel_config"],
        "patterns_top_k": facts.top_k,
        "severity_bands_version": facts.severity_bands_version,
        "data_rules_version": _context_get(context, "data_rules_version"),
    }


def _run_invariants(facts: MissingFacts, blocks: dict) -> list[dict]:
    column_counts = all(
        item.n_missing_native + item.n_missing_sentinel == item.n_missing_total
        and item.n_missing_total + item.n_non_missing == facts.n_after_a
        for item in facts.columns
    )
    rates_in_range = all(
        0.0 <= item.missing_rate <= 1.0 for item in facts.columns
    )
    top = facts.patterns["top_patterns"]
    other = facts.patterns["other_patterns"]
    pattern_rows = sum(item["n_rows"] for item in top) + other["n_rows"]
    pattern_shares = sum(item["row_share"] for item in top) + other["row_share"]
    patterns_ok = pattern_rows == facts.n_after_a
    if facts.n_after_a:
        patterns_ok = patterns_ok and abs(pattern_shares - 1.0) < 1e-9
    complete_ok = (
        facts.complete_case["n_complete"] + facts.complete_case["n_excluded"]
        == facts.n_after_a
    )
    excluded_rate_ok = 0.0 <= facts.complete_case["excluded_rate"] <= 1.0
    no_test_fields = not any(
        key in blocks for key in ("test", "estimate", "preconditions")
    )
    no_test_values = "p_value" not in json.dumps(blocks, default=str)
    return [
        {
            "id": "inv_column_counts",
            "passed": bool(column_counts),
            "detail": "每列原生+哨兵=总缺失，总缺失+非缺失=n_after_a",
        },
        {
            "id": "inv_rates_in_range",
            "passed": bool(rates_in_range),
            "detail": "所有缺失率在 0 与 1 之间",
        },
        {
            "id": "inv_pattern_counts",
            "passed": bool(patterns_ok),
            "detail": "Top 模式 + 其他模式行数等于 n_after_a，占比和为 1",
        },
        {
            "id": "inv_complete_case",
            "passed": bool(complete_ok and excluded_rate_ok),
            "detail": "完整行 + 排除行 = n_after_a，排除比例在 0 与 1 之间",
        },
        {
            "id": "inv_no_test_fields",
            "passed": bool(no_test_fields and no_test_values),
            "detail": "结果块中没有检验 / 估计 / p 值字段",
        },
    ]


def run_missing_profile(
    facts: MissingFacts,
    analysis_context: Any = None,
    user_choices: dict | None = None,
) -> MissingRun:
    """执行缺失检查；不生成证据，证据由 write_missing_evidence 单独写。"""
    context = _context_to_dict(analysis_context)
    choices = dict(user_choices or {})
    timestamp = datetime.now().isoformat(timespec="seconds")
    data_rules = _data_rules(facts, context)

    if facts.n_after_a == 0:
        return MissingRun(
            status=None,
            run_status="blocked",
            card_id=CARD_ID,
            card_version=CARD_VERSION,
            card_type=CARD_TYPE,
            intent=INTENT,
            result={},
            blocks={},
            facts={},
            sample_flow=facts.sample_flow,
            invariants=[],
            boundary=list(BOUNDARY),
            explanation={
                "source": "template",
                "text": "A 去重后没有可用行，缺失检查被阻断；不展示统计数字，也不生成正式证据。",
                "fact_refs": [],
                "boundary_refs": list(BOUNDARY_REFS),
            },
            analysis_context=context,
            user_choices=choices,
            block_reason="A 去重后没有可用行，无法进行缺失检查。",
            code_version=CODE_VERSION,
            timestamp=timestamp,
        )

    blocks = {
        "descriptive": _descriptive_block(facts, data_rules),
        "caliber": _caliber_block(facts, context, data_rules),
        "boundary": list(BOUNDARY),
    }
    invariants = _run_invariants(facts, blocks)
    status = "verified" if all(item["passed"] for item in invariants) else "failed"
    result = {
        "n_columns": len(facts.columns),
        "n_after_a": facts.n_after_a,
        "n_complete": facts.complete_case["n_complete"],
        "n_excluded": facts.complete_case["n_excluded"],
        "excluded_rate": facts.complete_case["excluded_rate"],
        "all_missing_rows": facts.patterns["all_missing_rows"],
        "no_missing_rows": facts.patterns["no_missing_rows"],
        "n_patterns_total": facts.patterns["n_patterns_total"],
    }
    return MissingRun(
        status=status,
        run_status=status,
        card_id=CARD_ID,
        card_version=CARD_VERSION,
        card_type=CARD_TYPE,
        intent=INTENT,
        result=result,
        blocks=blocks,
        facts=facts.as_dict(),
        sample_flow=facts.sample_flow,
        invariants=invariants,
        boundary=list(BOUNDARY),
        explanation=_explanation(facts),
        analysis_context=context,
        user_choices=choices,
        block_reason=None,
        code_version=CODE_VERSION,
        timestamp=timestamp,
    )


def _format_pct(value: float) -> str:
    return f"{float(value) * 100:.2f}%"


def write_missing_evidence(run: MissingRun, target_dir: Path) -> dict:
    """写 evidence.json + report.md；只允许 verified。"""
    if run.status != "verified" or run.run_status != "verified":
        raise ValueError("只有 verified 结果才能写正式证据")
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    facts = run.facts
    data_rules = (run.blocks.get("caliber") or {}).get("data_rules_version")
    payload = {
        "card_id": run.card_id,
        "card_version": run.card_version,
        "card_type": run.card_type,
        "intent": run.intent,
        "dataset_fingerprint": run.analysis_context.get("data_fingerprint", ""),
        "analysis_context": run.analysis_context,
        "selected_columns": facts.get("selected_columns", []),
        "data_rules": run.blocks.get("caliber", {}),
        "sample_flow": run.sample_flow,
        "facts": {
            "columns": facts.get("columns", []),
            "patterns": facts.get("patterns", {}),
            "complete_case": facts.get("complete_case", {}),
        },
        "result": run.result,
        "boundary": run.boundary,
        "invariants": run.invariants,
        "explanation": run.explanation,
        "code_version": run.code_version,
        "timestamp": run.timestamp,
        "user_choices": run.user_choices,
    }
    evidence_path = target_dir / "evidence.json"
    evidence_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    lines = [
        "# 缺失率与模式（missing_profile）检查报告",
        "",
        f"- card_id：`{run.card_id}`",
        f"- card_version：`{run.card_version}`",
        f"- card_type：`{run.card_type}`",
        f"- intent：`{run.intent}`",
        f"- 数据指纹：`{run.analysis_context.get('data_fingerprint', '')}`",
        f"- 数据规则版本：`{data_rules or ''}`",
        "",
        "## 1. 样本流",
        "",
        "| 原始行 | 去重 | A 后 | 完整行 | 排除行 |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| {run.sample_flow.get('n_total_raw')} "
            f"| {run.sample_flow.get('excluded_duplicates')} "
            f"| {run.sample_flow.get('n_after_a')} "
            f"| {run.sample_flow.get('n_complete')} "
            f"| {run.sample_flow.get('n_excluded')} |"
        ),
        "",
        "## 2. 按列缺失",
        "",
        "| 列 | 类型 | 缺失数 | 原生缺失 | 哨兵 | 缺失率 | 分段 | 非缺失 | 唯一值 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in facts.get("columns", []):
        lines.append(
            f"| {item['name']} | {item['type']} | {item['n_missing_total']} "
            f"| {item['n_missing_native']} | {item['n_missing_sentinel']} "
            f"| {_format_pct(item['missing_rate'])} | {item['severity']} "
            f"| {item['n_non_missing']} | {item['n_unique_non_missing']} |"
        )
    lines.extend([
        "",
        "## 3. 行缺失模式（Top 10 + 其他）",
        "",
        "| 模式 | 缺失列 | 行数 | 占比 |",
        "| --- | --- | --- | --- |",
    ])
    for item in facts.get("patterns", {}).get("top_patterns", []):
        missing = ", ".join(item["missing_columns"]) or "无缺失"
        lines.append(
            f"| {item['pattern_id']} | {missing} | {item['n_rows']} "
            f"| {_format_pct(item['row_share'])} |"
        )
    other = facts.get("patterns", {}).get("other_patterns", {})
    if other.get("n_patterns", 0):
        lines.append(
            f"| 其他模式 | — | {other.get('n_rows', 0)} "
            f"| {_format_pct(other.get('row_share', 0))} |"
        )
    complete = facts.get("complete_case", {})
    lines.extend([
        "",
        "## 4. 完整样本",
        "",
        f"- 完整行：{complete.get('n_complete')}",
        f"- 排除行：{complete.get('n_excluded')}",
        f"- 排除比例：{_format_pct(complete.get('excluded_rate', 0))}",
        "",
        "## 5. 边界",
        "",
    ])
    lines.extend(f"- {item}" for item in run.boundary)
    lines.extend([
        "",
        "## 6. 不变量",
        "",
        "| 不变量 | 通过 | 说明 |",
        "| --- | --- | --- |",
    ])
    for item in run.invariants:
        lines.append(
            f"| {item['id']} | {'是' if item['passed'] else '否'} "
            f"| {item['detail']} |"
        )
    lines.extend([
        "",
        "## 7. 解释",
        "",
        run.explanation.get("text", ""),
        "",
    ])
    report_path = target_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"evidence": evidence_path, "report": report_path}
