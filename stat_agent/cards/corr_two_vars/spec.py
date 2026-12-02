# -*- coding: utf-8 -*-
"""两变量相关卡的元数据。

只描述“这张卡长什么样、允许什么”；计算方法与结果块在后续模块实现。
契约：`docs/01_contracts/任务卡契约/两变量相关.md`。
"""

from __future__ import annotations

from ..base import CardSpec, InputRole

CORR_TWO_VARS_SPEC = CardSpec(
    card_id="corr_two_vars",
    version="v0.2",
    intent="relation",
    title="两变量相关",
    question="两个变量之间有关系吗？关系有多强？",
    input_roles=(
        InputRole(
            name="x",
            label="变量 X",
            types=("continuous", "count"),
            help_text="连续或计数列；计数列按连续处理并给出提示。",
        ),
        InputRole(
            name="y",
            label="变量 Y",
            types=("continuous", "count"),
            help_text="与 X 不能是同一列；分类、有序分类不在本期范围。",
        ),
    ),
    h0="两变量无关",
    h0_by_method=(
        ("pearson", "总体线性相关系数 ρ = 0"),
        ("spearman", "总体秩相关系数 ρ_s = 0"),
        ("permutation_corr", "以 Pearson r 为统计量的独立性检验（H0：两变量独立）"),
    ),
    methods=("pearson", "spearman", "permutation_corr"),
    effect_sizes=("pearson_r", "spearman_rho"),
    preconditions=(
        "independence",
        "pair_n",
        "constant_column",
        "skewness",
        "outlier_rate",
        "nonlinearity",
        "normality",
        "ties",
        "missing_pairs",
        "count_type",
    ),
    boundary_refs=(
        "no_causality",
        "r_zero_not_independence",
        "linear_vs_monotonic",
        "permutation_h0",
        "outlier_sensitive",
        "p_sample_size",
    ),
    supports_panel=True,
)
