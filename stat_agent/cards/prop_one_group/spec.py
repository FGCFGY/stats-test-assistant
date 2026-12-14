# -*- coding: utf-8 -*-
"""单组比例卡的元数据。

只描述“这张卡长什么样、允许什么”；事实、前提与结果块在后续模块实现。
契约：`docs/01_contracts/任务卡契约/单组比例.md`。
"""

from __future__ import annotations

from ..base import CardSpec, InputRole

CARD_ID = "prop_one_group"
CARD_VERSION = "v0.3"

PROP_ONE_GROUP_SPEC = CardSpec(
    card_id=CARD_ID,
    version=CARD_VERSION,
    intent="risk",
    title="单组比例",
    question="某个二分类事件在总体中的比例是多少？",
    input_roles=(
        InputRole(
            name="column",
            label="事件列",
            types=("binary", "constant"),
            help_text="二分类列；constant 仅允许唯一取值为 0/1 的边界列。",
        ),
    ),
    h0="不适用（估计卡，无 H0）",
    methods=("wilson", "clopper_pearson"),
    effect_sizes=("proportion",),
    preconditions=(
        "type",
        "event_level",
        "sample_n",
        "missing_rate",
        "extreme_proportion",
        "constant_column",
        "independence",
    ),
    boundary_refs=(
        "no_h0",
        "no_p_value",
        "no_significance",
        "ci_not_probability",
        "no_causality",
        "no_prediction",
        "no_group_comparison",
        "no_threshold_test",
        "missing_not_imputed",
        "independence_disclosure",
        "constant_column_caution",
    ),
    supports_panel=True,
    card_type="estimate",
)
