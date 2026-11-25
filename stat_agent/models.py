# -*- coding: utf-8 -*-
"""第一张切片的数据结构：只放结构，不放业务逻辑。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def to_jsonable(value: Any) -> Any:
    """把 numpy / 特殊浮点转成可 JSON 序列化的值。"""
    import numpy as np

    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    return value


def dataclass_to_dict(obj: Any) -> dict:
    return to_jsonable(asdict(obj))


@dataclass
class TargetInfo:
    column: str
    positive_value: Any
    negative_value: Any
    positive_label: str
    negative_label: str
    mapping: dict[str, int]
    n_missing: int
    n_positive: int
    n_negative: int


@dataclass
class ColumnProfile:
    name: str
    dtype_raw: str
    inferred_type: str
    user_override_type: str | None
    n_non_null: int
    n_missing: int
    missing_rate: float
    n_unique: int
    numeric_ratio: float
    integer_valued: bool
    is_id_candidate: bool
    is_high_cardinality: bool
    is_constant: bool
    min: float | None
    max: float | None
    mean: float | None
    median: float | None
    sd: float | None
    top_values: list[dict]
    sentinel_hits: dict[str, int]
    warnings: list[str] = field(default_factory=list)


@dataclass
class SentinelConfig:
    global_codes: tuple = (0, 96, 98, -1)
    overrides: dict[str, list] = field(default_factory=dict)

    def codes_for(self, column: str) -> tuple:
        if column in self.overrides:
            raw = self.overrides[column]
            if raw in (None, "none", "None", [], ()):
                return ()
            if isinstance(raw, (str, int, float)):
                return (raw,)
            return tuple(raw)
        return tuple(self.global_codes)

    def as_dict(self) -> dict:
        return {
            "global_codes": list(self.global_codes),
            "overrides": {key: list(value) if isinstance(value, (list, tuple)) else value
                          for key, value in self.overrides.items()},
        }


@dataclass
class AnalysisContext:
    data_fingerprint: str
    file_name: str
    n_total: int
    n_columns: int
    target: TargetInfo
    columns: list[ColumnProfile]
    group_candidates: list[dict]
    sentinel_config: SentinelConfig
    data_rules_version: str = "v0.1"
    domain_config_version: str = "v0.1"


@dataclass
class SampleFlow:
    n_total: int
    excluded_target_missing: int
    excluded_group_missing: int
    excluded_variable_missing: int
    excluded_sentinel: int
    n_analysis: int
    group_n: dict[str, int]
    missing_rates: dict[str, float]
    sentinel_rates: dict[str, float]


@dataclass
class IndependenceSignals:
    id_column_candidates: list[str]
    id_duplicate_rate: float
    time_column_candidates: list[str]
    paired_column_candidates: list[str]
    user_confirmation: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class Precondition:
    id: str
    name: str
    fact: dict
    threshold: str
    verdict: str
    handling: str


@dataclass
class MethodSelection:
    method: str
    params: dict
    why: str
    fact_refs: list[str]
    source: str = "rule"
    deviation_reason: str | None = None


@dataclass
class EffectSize:
    name: str
    value: float | None
    ci_low: float | None
    ci_high: float | None
    note: str = ""


@dataclass
class TestResult:
    method: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    statistic: float | None
    df: float | None
    p_value: float | None
    effect_sizes: list[EffectSize]
    n: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    bootstrap_B: int | None = None
    bootstrap_source: str | None = None
    p_resolution: float | None = None


@dataclass
class InvariantCheck:
    id: str
    passed: bool
    detail: str


@dataclass
class ResultView:
    card_id: str
    card_version: str
    status: str
    context: AnalysisContext
    sample_flow: SampleFlow
    independence: IndependenceSignals
    facts: dict
    preconditions: list[Precondition]
    method: MethodSelection | None
    result: TestResult | None
    blocks: dict
    explanation: dict
    invariants: list[InvariantCheck]
    seed: int
    code_version: str
    timestamp: str
    execution_source: str = "adapter"
    user_choices: dict | None = None
