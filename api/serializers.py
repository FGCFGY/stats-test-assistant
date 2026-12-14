# -*- coding: utf-8 -*-
"""AnalysisContext → JSON 摘要。

只搬运引擎已经算好的字段，不在 API 层重算任何统计量、不改任何阈值。
"""

from __future__ import annotations

from stat_agent.cards.corr_two_vars.card import CARD_ID as CORR_CARD_ID
from stat_agent.cards.corr_two_vars.card import CARD_VERSION as CORR_CARD_VERSION
from stat_agent.cards.corr_two_vars.rules import METHOD_LABELS as CORR_METHOD_LABELS
from stat_agent.cards.prop_one_group.card import CARD_ID as PROP_CARD_ID
from stat_agent.cards.prop_one_group.card import CARD_VERSION as PROP_CARD_VERSION
from stat_agent.cards.prop_one_group.rules import METHOD_LABELS as PROP_METHOD_LABELS
from stat_agent.cards.missing_profile.card import BOUNDARY as MISSING_BOUNDARY
from stat_agent.cards.missing_profile.card import CARD_ID as MISSING_CARD_ID
from stat_agent.cards.missing_profile.card import CARD_VERSION as MISSING_CARD_VERSION
from stat_agent.fragility import build_flip_matrix
from stat_agent.mean_card import METHOD_LABELS, boundary_preview
from stat_agent.models import (
    AnalysisContext,
    ColumnProfile,
    dataclass_to_dict,
    to_jsonable,
)


def column_brief(profile: ColumnProfile) -> dict:
    return to_jsonable({
        "name": profile.name,
        "type": profile.inferred_type,
        "auto_type": profile.auto_type,
        "source": profile.type_source,
        "missing_rate": profile.missing_rate,
        "n_unique": profile.n_unique,
    })


def context_summary(context: AnalysisContext, encoding: str | None = None) -> dict:
    """A 摘要：文件契约、A_i、目标、分组候选、列类型。"""
    target = context.target
    return to_jsonable({
        "file": {
            "name": context.file_name,
            "encoding": encoding,
            "n_total_raw": context.n_total_raw,
            "n_total": context.n_total,
            "n_columns": context.n_columns,
        },
        "dataset_instance_id": context.dataset_instance_id,
        "dataset_instance_short": context.dataset_instance_id[:8],
        "data_rules_version": context.data_rules_version,
        "target": {
            "column": target.column,
            "positive": target.positive_value,
            "negative": target.negative_value,
            "positive_label": target.positive_label,
            "negative_label": target.negative_label,
            "n_positive": target.n_positive,
            "n_negative": target.n_negative,
            "n_missing": target.n_missing,
            "confirmed": context.target_confirmed,
        },
        "n_after_a": context.n_after_a,
        "excluded_duplicates": context.excluded_duplicates,
        "settings": {
            "dedup_mode": context.preprocess_config.dedup_mode,
            "duplicate_id_column": context.preprocess_config.duplicate_id_column,
            "sentinel_enabled": context.preprocess_config.sentinel_enabled,
            "sentinel_codes": list(context.preprocess_config.sentinel_codes),
            "sentinel_overrides": context.preprocess_config.sentinel_overrides,
            "type_overrides": context.preprocess_config.type_overrides,
            "type_override_sources": context.type_override_sources,
        },
        "group_candidates": context.group_candidates,
        "columns": [column_brief(item) for item in context.columns],
    })


def confirmation_warnings(prepared) -> list[dict]:
    """执行前需要勾选的警示。

    条件与文案逐条对应 Streamlit 版 `_render_warnings`，没有新增阈值；
    这里只做“是否出现、需要哪种确认”的确定性映射。
    """
    facts = prepared.facts
    preconditions = {item.id: item for item in prepared.preconditions}
    sample_flow = prepared.sample_flow
    variable_profile = next(
        (item for item in prepared.context.columns if item.name == facts.get("variable")),
        None,
    )
    warnings: list[dict] = []

    missing = preconditions.get("pre_missing")
    missing_rates = facts.get("missing_rates") or {}
    max_missing = max(missing_rates.values()) if missing_rates else 0.0
    if missing and missing.verdict == "warn" and max_missing >= 0.10:
        excluded = sample_flow.n_total - sample_flow.n_analysis
        warnings.append({
            "id": "missing",
            "title": "缺失值警示",
            "kind": "ack",
            "message": f"涉及列最大缺失率 {max_missing:.1%}；complete-case 将排除 {excluded:,} 行。",
        })

    balance = preconditions.get("pre_balance")
    if balance and balance.verdict == "warn":
        warnings.append({
            "id": "balance",
            "title": "平衡警示",
            "kind": "ack",
            "message": (
                f"少数群体 {facts['minority_share']:.1%}，n={facts['minority_n']:,}；"
                "功效和解释受限。"
            ),
        })

    group_n = preconditions.get("pre_group_n")
    if group_n and group_n.verdict == "warn":
        warnings.append({
            "id": "small_sample",
            "title": "小样本警示",
            "kind": "ack",
            "message": (
                f"两组 n={facts['group1']['n']:,}/{facts['group2']['n']:,}；"
                "小样本组功效有限。"
            ),
        })

    normality = preconditions.get("pre_normality")
    outlier = preconditions.get("pre_outlier")
    if (
        (normality and normality.verdict in {"warn", "fail"})
        or (outlier and outlier.verdict == "warn")
    ) and prepared.method and prepared.method.method == "permutation_mean":
        warnings.append({
            "id": "skew_outlier",
            "title": "偏度/离群警示",
            "kind": "permutation",
            "message": (
                f"偏度绝对值最大 {facts['max_abs_skew']:.2f}；"
                f"离群比例最大 {facts['max_outlier_rate']:.1%}。"
                "系统推荐置换检验；置换更稳健，但耗时较长。"
            ),
        })

    if variable_profile is not None and variable_profile.inferred_type == "count":
        warnings.append({
            "id": "count",
            "title": "计数列警示",
            "kind": "ack",
            "message": (
                "该列是计数列；系统默认按连续变量处理。"
                "若它实际是分类编码（如 0/1/2），请返回修改类型。"
            ),
        })

    if prepared.independence.warnings:
        warnings.append({
            "id": "independence",
            "title": "独立性警示",
            "kind": "ack",
            "message": (
                "检测到：" + "；".join(prepared.independence.warnings)
                + "。系统默认按独立样本分析；如果同一客户多行，请先聚合。"
            ),
        })

    return warnings


def prepared_summary(prepared) -> dict:
    """方案摘要：方法、B、前提、样本流、警示、边界；不含任何新计算。"""
    method = prepared.method
    bootstrap_b = prepared.bootstrap_B
    return to_jsonable({
        "block_reason": prepared.block_reason,
        "method": (
            {
                **dataclass_to_dict(method),
                "label": METHOD_LABELS.get(method.method, method.method),
            }
            if method is not None
            else None
        ),
        "bootstrap": {
            "B": bootstrap_b,
            "source": prepared.bootstrap_source,
            "p_resolution": (1.0 / (bootstrap_b + 1)) if bootstrap_b else None,
        },
        "facts": prepared.facts,
        "sample_flow": dataclass_to_dict(prepared.sample_flow),
        "preconditions": [
            dataclass_to_dict(item) for item in prepared.preconditions
        ],
        "independence": dataclass_to_dict(prepared.independence),
        "warnings": confirmation_warnings(prepared),
        "boundary": boundary_preview(
            prepared.facts, method.method if method is not None else None
        ),
    })


def _method_run_brief(item) -> dict:
    return {
        "method_id": item.method_id,
        "label": item.label,
        "is_main": item.is_main,
        "estimate": item.estimate,
        "p_value": item.p_value,
        "ci_low": item.ci_low,
        "ci_high": item.ci_high,
        "status": item.status,
        "preconditions": [dataclass_to_dict(p) for p in item.preconditions],
    }


def fragility_summary(fragility) -> dict | None:
    """稳健性摘要：方法对照与翻转点；零分布留给面板接口。"""
    if fragility is None:
        return None
    return to_jsonable({
        "main_method_id": fragility.main_method_id,
        "alpha": fragility.alpha,
        "status": fragility.status,
        "summary": fragility.summary,
        "flip_points": fragility.flip_points,
        "caveats": fragility.caveats,
        "methods": [_method_run_brief(item) for item in fragility.methods],
    })


def result_summary(response, evidence_paths: dict, evidence_error: str = "") -> dict:
    """一次正式结果的完整视图；数字全部来自引擎，不做重算。"""
    result = response.result
    return to_jsonable({
        "status": result.status,
        "run_status": result.status,
        "card": {"id": result.card_id, "version": result.card_version},
        "method": (
            {
                **dataclass_to_dict(result.method),
                "label": METHOD_LABELS.get(result.method.method, result.method.method),
            }
            if result.method is not None
            else None
        ),
        "test": dataclass_to_dict(result.result) if result.result is not None else None,
        "blocks": result.blocks,
        "explanation": result.explanation,
        "facts": result.facts,
        "preconditions": [dataclass_to_dict(item) for item in result.preconditions],
        "sample_flow": dataclass_to_dict(result.sample_flow),
        "independence": dataclass_to_dict(result.independence),
        "invariants": [dataclass_to_dict(item) for item in result.invariants],
        "seed": result.seed,
        "timestamp": result.timestamp,
        "execution_source": result.execution_source,
        "user_choices": result.user_choices,
        "fragility": fragility_summary(response.fragility),
        "evidence": {
            "available": bool(evidence_paths),
            "files": sorted(evidence_paths.keys()),
            "message": evidence_error or None,
        },
    })


def prepared_corr_summary(prepared) -> dict:
    """关系卡方案摘要：输入、事实、前提、推荐方法与边界。"""
    method = prepared.method
    return to_jsonable({
        "card_id": CORR_CARD_ID,
        "intent": "relation",
        "x": prepared.x,
        "y": prepared.y,
        "x_type": prepared.x_type,
        "y_type": prepared.y_type,
        "method": (
            None
            if method is None
            else {
                "method": method.method,
                "label": CORR_METHOD_LABELS.get(method.method, method.method),
                "params": method.params,
                "why": method.why,
                "fact_refs": method.fact_refs,
                "source": method.source,
                "deviation_reason": method.deviation_reason,
            }
        ),
        "preconditions": [dataclass_to_dict(item) for item in prepared.preconditions],
        "boundary": list(prepared.boundary),
        "block_reason": prepared.block_reason,
        "facts": prepared.facts.as_dict(),
        "sample": {
            "n_total": prepared.facts.n_total,
            "n_pairs": prepared.facts.n_pairs,
            "excluded_pair_missing": prepared.facts.excluded_pair_missing,
            "excluded_pair_missing_native": prepared.facts.excluded_pair_missing_native,
            "excluded_pair_missing_sentinel": prepared.facts.excluded_pair_missing_sentinel,
            "missing_pair_rate": prepared.facts.missing_pair_rate,
        },
    })


def corr_result_summary(run, evidence_paths: dict, evidence_error: str = "") -> dict:
    """关系卡结果摘要：6 个结果块 + 不变量 + 证据状态。"""
    return to_jsonable({
        "card_id": CORR_CARD_ID,
        "card_version": CORR_CARD_VERSION,
        "status": run.status,
        "run_status": run.run_status,
        "h0": run.h0,
        "method": run.method_card,
        "test": run.test,
        "blocks": run.blocks,
        "invariants": run.invariants,
        "facts": run.facts,
        "sample_flow": run.sample_flow,
        "analysis_context": run.analysis_context,
        "boundary": run.boundary,
        "explanation": run.explanation,
        "seed": run.seed,
        "code_version": run.code_version,
        "timestamp": run.timestamp,
        "user_choices": run.user_choices,
        "evidence": {
            "available": bool(evidence_paths),
            "files": sorted(evidence_paths.keys()),
            "message": evidence_error or None,
        },
    })


def prepared_prop_summary(prepared) -> dict:
    """单组比例方案摘要：列、事件水平、事实、前提与固定 Wilson。"""
    method = prepared.method
    facts = prepared.facts
    return to_jsonable({
        "card_id": PROP_CARD_ID,
        "card_version": PROP_CARD_VERSION,
        "card_type": "estimate",
        "intent": "risk",
        "column": prepared.column,
        "column_type": prepared.column_type,
        "event_level_index": prepared.event_level_index,
        "event_level_label": facts.event_level_label,
        "levels": facts.levels,
        "blocked": prepared.blocked,
        "block_reason": prepared.block_reason,
        "method": (
            None
            if method is None
            else {
                "method": method.method,
                "label": PROP_METHOD_LABELS.get(method.method, method.method),
                "params": method.params,
                "why": method.why,
                "fact_refs": method.fact_refs,
                "source": method.source,
                "deviation_reason": method.deviation_reason,
            }
        ),
        "preconditions": [dataclass_to_dict(item) for item in prepared.preconditions],
        "boundary": list(prepared.boundary),
        "facts": facts.as_dict(),
        "sample": {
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
    })


def prop_result_summary(run, evidence_paths: dict, evidence_error: str = "") -> dict:
    """单组比例结果摘要：五块 + card_extras + 不变量 + 证据状态。"""
    return to_jsonable({
        "card_id": PROP_CARD_ID,
        "card_version": PROP_CARD_VERSION,
        "card_type": "estimate",
        "intent": "risk",
        "status": run.status,
        "run_status": run.run_status,
        "h0": run.h0,
        "method": run.method_card,
        "result": run.result,
        "blocks": run.blocks,
        "card_extras": run.card_extras,
        "invariants": run.invariants,
        "facts": run.facts,
        "sample_flow": run.sample_flow,
        "analysis_context": run.analysis_context,
        "boundary": run.boundary,
        "explanation": run.explanation,
        "seed": run.seed,
        "code_version": run.code_version,
        "timestamp": run.timestamp,
        "user_choices": run.user_choices,
        "evidence": {
            "available": bool(evidence_paths),
            "files": sorted(evidence_paths.keys()),
            "message": evidence_error or None,
        },
    })


def prepared_missing_summary(facts) -> dict:
    """缺失检查方案摘要：选中列、按列缺失、模式与 complete-case。"""
    blocked = facts.n_after_a == 0
    block_reason = (
        "A 去重后没有可用行，无法进行缺失检查。" if blocked else None
    )
    return to_jsonable({
        "card_id": MISSING_CARD_ID,
        "card_version": MISSING_CARD_VERSION,
        "card_type": "check",
        "intent": "quality",
        "selected_columns": list(facts.selected_columns),
        "columns": [item.as_dict() for item in facts.columns],
        "patterns": facts.patterns,
        "complete_case": facts.complete_case,
        "sample_flow": facts.sample_flow,
        "blocked": blocked,
        "block_reason": block_reason,
        "summary": {
            "n_columns": len(facts.columns),
            "n_after_a": facts.n_after_a,
            "n_complete": facts.complete_case["n_complete"],
            "n_excluded": facts.complete_case["n_excluded"],
            "excluded_rate": facts.complete_case["excluded_rate"],
            "all_missing_rows": facts.patterns["all_missing_rows"],
            "no_missing_rows": facts.patterns["no_missing_rows"],
        },
        "caliber": {
            "selected_columns": list(facts.selected_columns),
            "default_selection": "all_columns",
            "missing_definition": "native_nan_plus_sentinel",
            "target": facts.target,
            "target_used_for_inference": False,
            "n_total_raw": facts.n_total_raw,
            "excluded_duplicates": facts.excluded_duplicates,
            "n_after_a": facts.n_after_a,
            "patterns_top_k": facts.top_k,
            "severity_bands_version": facts.severity_bands_version,
        },
        "boundary": list(MISSING_BOUNDARY),
    })


def missing_result_summary(run, evidence_paths: dict, evidence_error: str = "") -> dict:
    """缺失检查结果摘要：三块 + 不变量 + 证据状态。"""
    return to_jsonable({
        "card_id": run.card_id,
        "card_version": run.card_version,
        "card_type": run.card_type,
        "intent": run.intent,
        "status": run.status,
        "run_status": run.run_status,
        "result": run.result,
        "blocks": run.blocks,
        "facts": run.facts,
        "sample_flow": run.sample_flow,
        "invariants": run.invariants,
        "boundary": run.boundary,
        "explanation": run.explanation,
        "analysis_context": run.analysis_context,
        "user_choices": run.user_choices,
        "block_reason": run.block_reason,
        "code_version": run.code_version,
        "timestamp": run.timestamp,
        "seed": run.seed,
        "evidence": {
            "available": bool(evidence_paths),
            "files": sorted(evidence_paths.keys()),
            "message": evidence_error or None,
        },
    })


def panel_options_summary(spec) -> dict:
    """面板口径选项；默认口径由 PanelSpec 决定，前端不自己造。"""
    return to_jsonable({
        "missing": [
            {"value": item.value, "label": item.label}
            for item in spec.missing_options
        ],
        "outlier": [
            {"value": item.value, "label": item.label}
            for item in spec.outlier_options
        ],
        "default": {
            "missing": spec.default_caliber.missing,
            "outlier": spec.default_caliber.outlier,
        },
        "help": spec.caliber_help,
    })


def alpha_evaluation_summary(evaluation) -> dict:
    """在某个 α 下的方法判定；p 值不变，只换拒绝域。"""
    return to_jsonable({
        "alpha": evaluation.alpha,
        "status": evaluation.status,
        "summary": evaluation.summary,
        "reject_count": evaluation.reject_count,
        "not_reject_count": evaluation.not_reject_count,
        "methods": [dataclass_to_dict(item) for item in evaluation.methods],
    })


def panel_summary(response, spec) -> dict:
    """面板一次重算：C 样本 + 三方法对照 + 零分布。"""
    sample = response.sample
    run = response.run
    return to_jsonable({
        "is_default": sample.is_default if sample is not None else None,
        "sample": (
            {
                "panel_sample_id": sample.panel_sample_id,
                "group1_label": sample.group1_label,
                "group2_label": sample.group2_label,
                "n_before": sample.n_before,
                "n_after": sample.n_after,
                "excluded_missing": sample.excluded_missing,
                "imputed": sample.imputed,
                "outliers_removed": sample.outliers_removed,
                "outliers_winsorized": sample.outliers_winsorized,
                "caliber": sample.caliber,
                "warnings": sample.warnings,
            }
            if sample is not None
            else None
        ),
        "run": {
            "main_method_id": run.main_method_id,
            "alpha": run.alpha,
            "status": run.status,
            "summary": run.summary,
            "flip_points": run.flip_points,
            "caveats": run.caveats,
            "methods": [
                {
                    **_method_run_brief(item),
                    "null_kind": item.null_kind,
                    "null_values": item.null_values,
                    "null_curve": item.null_curve,
                }
                for item in run.methods
            ],
        },
        "options": panel_options_summary(spec),
        "flip_matrix": dataclass_to_dict(build_flip_matrix(run)),
    })
