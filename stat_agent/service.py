# -*- coding: utf-8 -*-
"""UI 与统计引擎之间的服务边界：请求进，结果对象与可序列化摘要出。

UI 只负责收集输入和渲染；样本流、前提检查、方法选择、证据落盘都在这里编排。
统计口径、阈值、方法白名单仍由 mean_card / data_layer 决定，本模块不改判定。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from stat_agent.data_layer import build_sample_flow, detect_independence
from stat_agent.evidence import write_evidence
from stat_agent.mean_card import (
    MeanOptions,
    PreparedMean,
    apply_permutation_choice,
    build_method_runs,
    execute_mean_diff,
    prepare_mean_diff,
)
from stat_agent.models import (
    AnalysisContext,
    FragilityReport,
    ResultView,
    SentinelConfig,
)
from stat_agent.panel import (
    PanelCaliber,
    PanelSample,
    PanelSpec,
    build_panel_run,
    build_panel_sample,
)


@dataclass
class AnalysisRequest:
    """一次均值卡分析的全部输入；df 是已按当前去重口径处理后的数据。"""

    df: pd.DataFrame
    context: AnalysisContext
    target: str
    group: str
    variable: str
    sentinel_config: SentinelConfig = field(default_factory=SentinelConfig)
    dedup_mode: str = "keep"
    duplicate_id_column: str | None = None
    excluded_duplicates: int = 0
    n_total_raw: int | None = None
    use_llm: bool = False
    seed: int = 42
    alpha: float = 0.05
    bootstrap: int | None = None
    independence_confirmation: str = "assumed"


@dataclass
class AnalysisResponse:
    """一次分析的返回：完整结果对象给 UI 渲染，摘要给日志 / 后续前端。"""

    result: ResultView | None
    fragility: FragilityReport | None
    evidence_paths: dict[str, Path] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """只保留基础类型，保证 json.dumps 可直接序列化。"""
        result = self.result
        if result is None:
            return {"status": "missing", "evidence_paths": {}}

        test = result.result
        effect_sizes = [
            {
                "name": item.name,
                "value": item.value,
                "ci_low": item.ci_low,
                "ci_high": item.ci_high,
            }
            for item in (test.effect_sizes if test is not None else [])
        ]
        payload = {
            "card_id": result.card_id,
            "card_version": result.card_version,
            "status": result.status,
            "method": result.method.method if result.method is not None else None,
            "n_analysis": result.sample_flow.n_analysis,
            "group_n": result.sample_flow.group_n,
            "estimate": test.estimate if test is not None else None,
            "p_value": test.p_value if test is not None else None,
            "ci_low": test.ci_low if test is not None else None,
            "ci_high": test.ci_high if test is not None else None,
            "bootstrap_B": test.bootstrap_B if test is not None else None,
            "bootstrap_source": test.bootstrap_source if test is not None else None,
            "effect_sizes": effect_sizes,
            "preconditions": [
                {"id": item.id, "name": item.name, "verdict": item.verdict}
                for item in result.preconditions
            ],
            "fragility": (
                {
                    "main_method_id": self.fragility.main_method_id,
                    "alpha": self.fragility.alpha,
                    "status": self.fragility.status,
                    "summary": self.fragility.summary,
                }
                if self.fragility is not None
                else None
            ),
            "evidence_paths": {
                key: str(path) for key, path in self.evidence_paths.items()
            },
            "invariants_passed": all(item.passed for item in result.invariants),
            "seed": result.seed,
            "timestamp": result.timestamp,
        }
        return _jsonable(payload)


def _jsonable(value: Any) -> Any:
    """把 numpy 标量、Path、元组等转成 JSON 基础类型。"""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def prepare_analysis(request: AnalysisRequest) -> PreparedMean:
    """快阶段：样本流、独立性信号、前提检查、方法选择。"""
    sample_flow = build_sample_flow(
        request.df,
        request.target,
        request.group,
        request.variable,
        request.sentinel_config,
        n_total_raw=request.n_total_raw,
        dedup_mode=request.dedup_mode,
        duplicate_id_column=request.duplicate_id_column,
        excluded_duplicates=request.excluded_duplicates,
    )
    independence = detect_independence(
        request.df, request.context, request.independence_confirmation
    )
    options = MeanOptions(
        bootstrap=request.bootstrap,
        seed=request.seed,
        alpha=request.alpha,
        independence_confirmation=request.independence_confirmation,
        use_llm=request.use_llm,
    )
    return prepare_mean_diff(
        request.df,
        request.context,
        request.group,
        request.variable,
        sample_flow,
        independence,
        options,
    )


def run_analysis(
    request: AnalysisRequest,
    prepared: PreparedMean | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    user_choices: dict | None = None,
    give_up_permutation: bool = False,
    evidence_dir: str | Path | None = None,
) -> AnalysisResponse:
    """慢阶段：执行检验、构建稳健性面板数据，按需写证据包。"""
    prepared = prepared or prepare_analysis(request)
    if give_up_permutation and prepared.method is not None:
        prepared.method = apply_permutation_choice(prepared, True)

    result = execute_mean_diff(
        prepared,
        progress_callback=progress_callback,
        user_choices=user_choices,
    )
    fragility = build_method_runs(prepared) if prepared.method is not None else None
    evidence_paths = (
        write_evidence(result, evidence_dir) if evidence_dir is not None else {}
    )
    return AnalysisResponse(
        result=result,
        fragility=fragility,
        evidence_paths=evidence_paths,
    )


def response_to_json(response: AnalysisResponse) -> str:
    """调试 / 日志用：把响应摘要序列化成 JSON 字符串。"""
    return json.dumps(response.to_dict(), ensure_ascii=False, indent=2)


@dataclass
class PanelResponse:
    """面板一次重算的返回：口径样本 + 三方法对照。"""

    sample: PanelSample | None
    run: FragilityReport

    def to_dict(self) -> dict[str, Any]:
        sample = self.sample
        return _jsonable({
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
                    "is_default": sample.is_default,
                    "caliber": sample.caliber,
                }
                if sample is not None
                else None
            ),
            "run": {
                "main_method_id": self.run.main_method_id,
                "alpha": self.run.alpha,
                "status": self.run.status,
                "summary": self.run.summary,
                "flip_points": self.run.flip_points,
                "methods": [
                    {
                        "method_id": item.method_id,
                        "label": item.label,
                        "is_main": item.is_main,
                        "estimate": item.estimate,
                        "p_value": item.p_value,
                        "ci_low": item.ci_low,
                        "ci_high": item.ci_high,
                        "status": item.status,
                    }
                    for item in self.run.methods
                ],
            },
        })


def run_panel(
    request: AnalysisRequest,
    prepared: PreparedMean,
    caliber: PanelCaliber | None = None,
    spec: PanelSpec | None = None,
) -> PanelResponse:
    """构造当前口径的 C 样本，并生成三方法对照；口径校验仍在 panel 层。"""
    sample = build_panel_sample(
        request.df,
        request.context,
        request.group,
        request.variable,
        prepared,
        caliber=caliber,
        spec=spec,
    )
    run = build_panel_run(sample, prepared)
    return PanelResponse(sample=sample, run=run)

