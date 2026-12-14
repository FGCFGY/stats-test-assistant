# -*- coding: utf-8 -*-
"""单组比例卡的事实层：有效样本、事件数、比例、水平与缺失事实。

只做计算，不判定、不选方法；判定在 `rules.py`，结果块在 `card.py`。
契约：`docs/01_contracts/任务卡契约/单组比例.md`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ...models import to_jsonable


def _is_zero_or_one(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    try:
        return float(value) in (0.0, 1.0)
    except (TypeError, ValueError):
        return False


def _missing_binary_level(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return "1" if float(value) == 0 else "0"
    return 1 if float(value) == 0 else 0


def build_levels(series: pd.Series, binary_domain: bool = False) -> list[dict]:
    """把一列的非缺失取值整理成稳定的水平表。

    数值按数值排序，其他类型按字符串排序；index 就是 API 里的事件水平索引。
    `binary_domain=True` 时，0/1 列即使只有一个观测水平，也补上另一个水平（计数 0），
    让用户可以选择“事件=1”得到 p=0，或“事件=0”得到 p=1。
    """
    valid = series.dropna()
    if valid.empty:
        return []
    counts = valid.value_counts(dropna=True)
    items = [(value, int(count)) for value, count in counts.items()]
    if (
        binary_domain
        and len(items) < 2
        and all(_is_zero_or_one(value) for value, _ in items)
    ):
        items.append((_missing_binary_level(items[0][0]), 0))
    try:
        items.sort(key=lambda item: (0, float(item[0])))
    except (TypeError, ValueError):
        items.sort(key=lambda item: str(item[0]))
    return [
        {
            "index": index,
            "value": to_jsonable(value),
            "label": str(value),
            "count": count,
        }
        for index, (value, count) in enumerate(items)
    ]


@dataclass
class PropFacts:
    """一张单组比例方案所需的全部事实。"""

    column: str
    column_type: str
    event_level_index: int
    event_level_value: Any
    event_level_label: str
    levels: list[dict]
    n_total_raw: int
    excluded_duplicates: int
    n_after_a: int
    missing_native: int
    missing_sentinel: int
    missing_total: int
    missing_rate: float
    n_analysis: int
    events: int
    non_events: int
    p_hat: float | None
    min_events_side: int
    is_constant: bool
    sentinel_converted: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "column": self.column,
            "column_type": self.column_type,
            "event_level_index": self.event_level_index,
            "event_level_value": to_jsonable(self.event_level_value),
            "event_level_label": self.event_level_label,
            "levels": self.levels,
            "n_total_raw": self.n_total_raw,
            "excluded_duplicates": self.excluded_duplicates,
            "n_after_a": self.n_after_a,
            "missing_native": self.missing_native,
            "missing_sentinel": self.missing_sentinel,
            "missing_total": self.missing_total,
            "missing_rate": self.missing_rate,
            "n_analysis": self.n_analysis,
            "events": self.events,
            "non_events": self.non_events,
            "p_hat": self.p_hat,
            "min_events_side": self.min_events_side,
            "is_constant": self.is_constant,
            "sentinel_converted": dict(self.sentinel_converted),
            "notes": list(self.notes),
        }


def build_prop_facts(
    series: pd.Series,
    *,
    column: str,
    column_type: str,
    event_level_index: int,
    n_total_raw: int,
    n_after_a: int,
    excluded_duplicates: int,
    missing_native: int | None = None,
    missing_sentinel: int = 0,
    sentinel_converted: dict | None = None,
    levels: list[dict] | None = None,
) -> PropFacts:
    """计算单组比例事实；不抛异常，退化场景写进 notes。

    `series` 必须是 A 处理后的数据（哨兵码已转 NaN）；缺失拆分由调用方传入。
    """
    level_items = list(levels) if levels is not None else build_levels(series)
    valid = series.dropna()
    n_analysis = int(len(valid))
    missing_total = int(series.isna().sum())
    sentinel_missing = int(missing_sentinel)
    native_missing = (
        max(missing_total - sentinel_missing, 0)
        if missing_native is None
        else int(missing_native)
    )

    if not level_items:
        event_value = None
        event_label = "—"
        events = 0
    else:
        if not 0 <= event_level_index < len(level_items):
            raise ValueError("事件水平索引无效")
        event_value = level_items[event_level_index]["value"]
        event_label = level_items[event_level_index]["label"]
        events = int((valid == event_value).sum())

    non_events = n_analysis - events
    p_hat = (events / n_analysis) if n_analysis else None
    min_events_side = min(events, non_events)
    is_constant = bool(n_analysis > 0 and valid.nunique() <= 1)

    notes: list[str] = []
    if n_analysis == 0:
        notes.append("分析样本为 0，无法估计比例")
    if missing_total:
        notes.append(f"缺失排除 {missing_total} 行")
    if sentinel_missing:
        notes.append(f"其中哨兵转缺失 {sentinel_missing} 行")
    if is_constant:
        notes.append("常量列：分析样本只有一个水平")
    if n_analysis and min_events_side < 5:
        notes.append("极端比例：事件或非事件少于 5")

    return PropFacts(
        column=column,
        column_type=column_type,
        event_level_index=event_level_index,
        event_level_value=event_value,
        event_level_label=event_label,
        levels=level_items,
        n_total_raw=int(n_total_raw),
        excluded_duplicates=int(excluded_duplicates),
        n_after_a=int(n_after_a),
        missing_native=native_missing,
        missing_sentinel=sentinel_missing,
        missing_total=missing_total,
        missing_rate=(missing_total / n_after_a) if n_after_a else 0.0,
        n_analysis=n_analysis,
        events=events,
        non_events=non_events,
        p_hat=p_hat,
        min_events_side=min_events_side,
        is_constant=is_constant,
        sentinel_converted=dict(sentinel_converted or {}),
        notes=notes,
    )
