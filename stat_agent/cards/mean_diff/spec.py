# -*- coding: utf-8 -*-
"""两组均值差异卡的元数据。

只描述“这张卡长什么样、允许什么”；prepare / run 的实现在 `stat_agent/mean_card.py`。
改口径时两处要一起看：这里改声明，`mean_card.py` 改实现，契约 `docs/01_contracts/任务卡契约/两组均值差异.md` 改依据。
"""

from __future__ import annotations

from ..base import CardSpec, InputRole

MEAN_DIFF_SPEC = CardSpec(
    card_id="mean_diff_2group",
    version="v0.2",
    intent="compare",
    title="两组均值差异",
    question="两组在某连续变量上的均值是否有差别？",
    input_roles=(
        InputRole(
            name="group",
            label="分组变量",
            types=("binary",),
            help_text="必须是恰好二分类；默认是目标列。",
        ),
        InputRole(
            name="variable",
            label="被检验变量",
            types=("continuous", "count"),
            help_text="连续或计数列；ID、常量、文本、日期不参与。",
        ),
    ),
    h0="两组的总体均值相等（均值差为 0）",
    methods=("welch_t", "student_t", "permutation_mean"),
    effect_sizes=("mean_difference", "hedges_g", "auc"),
    preconditions=(
        "normality",
        "variance_ratio",
        "outlier_rate",
        "skewness",
        "group_balance",
        "missing_rate",
        "independence",
    ),
    boundary_refs=("no_causality", "mean_not_median", "auc_not_prediction"),
    supports_panel=True,
)
