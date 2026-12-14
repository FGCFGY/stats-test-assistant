# -*- coding: utf-8 -*-
"""缺失率与模式：只算事实，不判定、不选方法、不生成证据。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import pandas as pd

TOP_K_DEFAULT = 10
SEVERITY_BANDS_VERSION = "v0.1"


def missing_severity(rate: float) -> str:
    """展示分段：只用于结果页颜色，不是检验阈值。"""
    if rate < 0.10:
        return "low"
    if rate < 0.30:
        return "medium"
    if rate < 0.50:
        return "high"
    return "very_high"


@dataclass(frozen=True)
class ColumnMissingFact:
    name: str
    type: str
    is_target: bool
    is_id: bool
    is_constant: bool
    n_total: int
    n_missing_native: int
    n_missing_sentinel: int
    n_missing_total: int
    missing_rate: float
    n_non_missing: int
    n_unique_non_missing: int
    severity: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MissingFacts:
    selected_columns: tuple[str, ...]
    columns: tuple[ColumnMissingFact, ...]
    patterns: dict
    complete_case: dict
    sample_flow: dict
    n_after_a: int
    n_total_raw: int
    excluded_duplicates: int
    target: str | None
    top_k: int
    severity_bands_version: str = SEVERITY_BANDS_VERSION

    def as_dict(self) -> dict:
        return {
            "selected_columns": list(self.selected_columns),
            "columns": [item.as_dict() for item in self.columns],
            "patterns": self.patterns,
            "complete_case": self.complete_case,
            "sample_flow": self.sample_flow,
            "n_after_a": self.n_after_a,
            "n_total_raw": self.n_total_raw,
            "excluded_duplicates": self.excluded_duplicates,
            "target": self.target,
            "top_k": self.top_k,
            "severity_bands_version": self.severity_bands_version,
        }


def _ordered_unique(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values))


def compute_missing_facts(
    df: pd.DataFrame,
    selected_columns: Sequence[str],
    *,
    column_types: Mapping[str, str] | None = None,
    target: str | None = None,
    id_columns: Iterable[str] = (),
    constant_columns: Iterable[str] = (),
    native_missing: Mapping[str, int] | None = None,
    n_total_raw: int | None = None,
    excluded_duplicates: int = 0,
    top_k: int = TOP_K_DEFAULT,
) -> MissingFacts:
    """计算缺失事实。

    df 应当是 A 去重、哨兵转换后的分析表；native_missing 是哨兵转换前
    各列的原生缺失数。未提供 native_missing 时，默认所有缺失都是原生缺失。
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df 必须是 pandas.DataFrame")
    columns = _ordered_unique(selected_columns or [])
    if not columns:
        raise ValueError("至少选择 1 列")
    unknown = [name for name in columns if name not in df.columns]
    if unknown:
        raise ValueError(f"未知列：{', '.join(unknown)}")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")
    excluded = int(excluded_duplicates)
    if excluded < 0:
        raise ValueError("excluded_duplicates 不能为负")
    n_after = len(df)
    total_raw = n_after + excluded if n_total_raw is None else int(n_total_raw)
    if total_raw < n_after:
        raise ValueError("n_total_raw 不能小于 n_after_a")

    types = dict(column_types or {})
    id_set = {str(item) for item in id_columns}
    constant_set = {str(item) for item in constant_columns}
    native_map = dict(native_missing or {})
    mask = df[columns].isna()

    column_facts: list[ColumnMissingFact] = []
    for name in columns:
        total = int(mask[name].sum())
        native = int(native_map.get(name, total))
        if not 0 <= native <= total:
            raise ValueError(f"{name} 的原生缺失数必须在 0 与总缺失数之间")
        sentinel = total - native
        rate = total / n_after if n_after else 0.0
        column_facts.append(
            ColumnMissingFact(
                name=name,
                type=str(types.get(name, "unknown")),
                is_target=name == target,
                is_id=types.get(name) == "id" or name in id_set,
                is_constant=types.get(name) == "constant" or name in constant_set,
                n_total=n_after,
                n_missing_native=native,
                n_missing_sentinel=sentinel,
                n_missing_total=total,
                missing_rate=rate,
                n_non_missing=n_after - total,
                n_unique_non_missing=int(df[name].dropna().nunique()),
                severity=missing_severity(rate),
            )
        )
    column_facts.sort(key=lambda item: (-item.missing_rate, item.name))

    all_missing_rows = int(mask.all(axis=1).sum()) if n_after else 0
    no_missing_rows = int((~mask).all(axis=1).sum()) if n_after else 0
    n_patterns_total = 0
    top_patterns: list[dict] = []
    other_patterns = {"n_patterns": 0, "n_rows": 0, "row_share": 0.0}

    if n_after:
        bits = mask.astype(int).astype(str)
        keys = bits.agg("".join, axis=1)
        counts = keys.value_counts()
        patterns: list[dict] = []
        for key, count in counts.items():
            missing_columns = [
                name for name, bit in zip(columns, key) if bit == "1"
            ]
            pattern_id = "|".join(
                f"{name}={bit}" for name, bit in zip(columns, key)
            )
            patterns.append({
                "pattern_id": pattern_id,
                "missing_columns": missing_columns,
                "n_rows": int(count),
                "row_share": float(count) / n_after,
            })
        patterns.sort(key=lambda item: (-item["n_rows"], item["pattern_id"]))
        n_patterns_total = len(patterns)
        top_patterns = patterns[:top_k]
        rest = patterns[top_k:]
        other_patterns = {
            "n_patterns": len(rest),
            "n_rows": sum(item["n_rows"] for item in rest),
            "row_share": (
                sum(item["n_rows"] for item in rest) / n_after
                if n_after
                else 0.0
            ),
        }

    n_complete = no_missing_rows
    n_excluded = n_after - n_complete
    complete_case = {
        "n_complete": n_complete,
        "n_excluded": n_excluded,
        "excluded_rate": n_excluded / n_after if n_after else 0.0,
    }
    patterns_payload = {
        "n_patterns_total": n_patterns_total,
        "top_patterns": top_patterns,
        "other_patterns": other_patterns,
        "all_missing_rows": all_missing_rows,
        "no_missing_rows": no_missing_rows,
    }
    sample_flow = {
        "n_total_raw": total_raw,
        "excluded_duplicates": excluded,
        "n_after_a": n_after,
        "n_complete": n_complete,
        "n_excluded": n_excluded,
    }

    return MissingFacts(
        selected_columns=tuple(columns),
        columns=tuple(column_facts),
        patterns=patterns_payload,
        complete_case=complete_case,
        sample_flow=sample_flow,
        n_after_a=n_after,
        n_total_raw=total_raw,
        excluded_duplicates=excluded,
        target=target,
        top_k=top_k,
    )
