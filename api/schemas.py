# -*- coding: utf-8 -*-
"""请求体模型：只做结构校验，口径判定仍在 stat_agent.data_layer。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SettingsPayload(BaseModel):
    """一次「应用数据口径」的完整 A 配置；未传字段按默认值处理。"""

    dedup_mode: Literal["keep", "drop"] = "keep"
    duplicate_id_column: str | None = None
    sentinel_enabled: bool = False
    sentinel_codes: list[int] = Field(default_factory=list)
    sentinel_overrides: dict[str, list[Any]] = Field(default_factory=dict)
    type_overrides: dict[str, str] = Field(default_factory=dict)
    target: str | None = None
    positive: Any = None


class IntentPayload(BaseModel):
    intent: str


class PreparePayload(BaseModel):
    """方案入参：比较卡用 group + variable，关系卡用 x + y，比例卡用 column + event_level_index。"""

    group: str | None = None
    variable: str | None = None
    x: str | None = None
    y: str | None = None
    column: str | None = None
    event_level_index: int | None = None
    columns: list[str] | None = None
    method: str | None = None
    use_llm: bool = False


class RunPayload(BaseModel):
    user_choices: dict[str, Any] = Field(default_factory=dict)
    give_up_permutation: bool = False


class PanelPayload(BaseModel):
    missing: str | None = None
    outlier: str | None = None
    x_outlier: str | None = None
    y_outlier: str | None = None
    # 单组比例面板
    mode: str | None = None
    true_p: float | None = None
    sim_n: int | None = None
    seed: int | None = None
    replicates: int | None = None
    hypothetical_n: int | None = None


class AlphaPayload(BaseModel):
    alpha: float
