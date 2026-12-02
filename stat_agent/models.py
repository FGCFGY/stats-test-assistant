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
    auto_type: str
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
    type_source: str = "rule"
    warnings: list[str] = field(default_factory=list)


@dataclass
class SentinelConfig:
    global_codes: tuple = (0, 96, 98, -1)
    overrides: dict[str, list] = field(default_factory=dict)
    enabled: bool = False

    def codes_for(self, column: str) -> tuple:
        if not self.enabled:
            return ()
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
            "enabled": self.enabled,
            "global_codes": list(self.global_codes),
            "overrides": {key: list(value) if isinstance(value, (list, tuple)) else value
                          for key, value in self.overrides.items()},
        }


@dataclass
class PreprocessConfig:
    """A 的项目级配置快照：目标/正类、类型、去重、哨兵。"""

    target: str
    positive: Any
    type_overrides: dict[str, str] = field(default_factory=dict)
    dedup_mode: str = "keep"
    duplicate_id_column: str | None = None
    sentinel_enabled: bool = False
    sentinel_codes: tuple = ()
    sentinel_overrides: dict[str, list] = field(default_factory=dict)

    def normalized(self) -> dict:
        """规范化后用于 hash；等价配置必须得到同一个结果。"""
        def _codes(value) -> list[str]:
            if value in (None, "none", "None"):
                return []
            if isinstance(value, (str, int, float)):
                return [str(value)]
            return sorted(str(item) for item in value)

        return {
            "target": str(self.target),
            "positive": str(self.positive),
            "type_overrides": {
                str(key): str(value)
                for key, value in sorted(self.type_overrides.items())
            },
            "dedup_mode": str(self.dedup_mode),
            "duplicate_id_column": (
                None if self.duplicate_id_column is None
                else str(self.duplicate_id_column)
            ),
            "sentinel_enabled": bool(self.sentinel_enabled),
            "sentinel_codes": sorted(str(code) for code in self.sentinel_codes),
            "sentinel_overrides": {
                str(key): _codes(value)
                for key, value in sorted(self.sentinel_overrides.items())
            },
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
    target_confirmed: bool = False
    type_override_sources: dict[str, str] = field(default_factory=dict)
    data_rules_version: str = "v0.1"
    domain_config_version: str = "v0.1"
    preprocess_config: PreprocessConfig | None = None
    dataset_instance_id: str = ""
    n_total_raw: int | None = None
    n_after_a: int | None = None
    excluded_duplicates: int = 0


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
    n_total_raw: int | None = None
    duplicate_mode: str = "keep"
    duplicate_id_column: str | None = None
    excluded_duplicates: int = 0
    sentinel_converted: dict[str, int] = field(default_factory=dict)
    excluded_variable_missing_native: int = 0
    excluded_variable_missing_sentinel: int = 0
    excluded_variable_missing_total: int | None = None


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
class PreconditionStatus:
    """方法卡上的单条前提条件状态。"""

    name: str
    status: str  # pass / warn / fail / not_applicable
    detail: str


@dataclass
class MethodRun:
    """稳健性面板中一个方法的一次运行结果。"""

    method_id: str
    label: str
    is_main: bool
    estimate: float | None
    p_value: float | None
    standard_error: float | None
    df: float | None
    n1: int
    n2: int
    ci_low: float | None
    ci_high: float | None
    null_kind: str  # t / permutation / none
    null_values: list[float] | None = None
    null_curve: dict | None = None  # t 方法的理论零分布 {"x": [...], "y": [...]}
    preconditions: list[PreconditionStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    status: str = "ok"  # ok / failed / blocked


@dataclass
class FragilityReport:
    """两组均值差异稳健性面板的辅助结果。"""

    main_method_id: str | None
    methods: list[MethodRun]
    alpha: float
    status: str  # stable / fragile / blocked
    summary: str
    flip_points: dict[str, float | None] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)


@dataclass
class AlphaMethodDecision:
    """某个显著性水平下，单个方法的拒绝域与结论。"""

    method_id: str
    label: str
    alpha: float
    estimate: float | None
    p_value: float | None
    critical_low: float | None
    critical_high: float | None
    decision: str  # reject / not_reject / unavailable


@dataclass
class AlphaEvaluation:
    """某个显著性水平下，所有方法的结论汇总。"""

    alpha: float
    methods: list[AlphaMethodDecision]
    reject_count: int
    not_reject_count: int
    status: str  # stable / fragile / blocked
    summary: str


@dataclass
class FlipMatrixRow:
    """翻转矩阵的一行：一个方法在各显著性水平下的结论。"""

    method_id: str
    label: str
    flip_point: float | None
    decisions: list[str]


@dataclass
class FlipMatrix:
    """方法 × 显著性水平的翻转矩阵。"""

    alpha_grid: list[float]
    rows: list[FlipMatrixRow]
    summary: str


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
