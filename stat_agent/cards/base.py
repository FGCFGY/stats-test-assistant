# -*- coding: utf-8 -*-
"""任务卡元数据协议：只描述卡片的输入、方法白名单与边界，不含任何计算。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InputRole:
    """一个输入角色：用户要选一列填进哪个位置，以及允许哪些类型。"""

    name: str
    label: str
    types: tuple[str, ...]
    required: bool = True
    help_text: str = ""


@dataclass(frozen=True)
class CardSpec:
    """一张任务卡的静态元数据；prepare / run 仍由各卡自己的模块实现。"""

    card_id: str
    version: str
    intent: str
    title: str
    question: str
    input_roles: tuple[InputRole, ...]
    h0: str
    methods: tuple[str, ...]
    effect_sizes: tuple[str, ...]
    preconditions: tuple[str, ...]
    boundary_refs: tuple[str, ...]
    supports_panel: bool = False
    # 卡型：test（检验卡）/ estimate（估计卡）/ check（检查卡）
    card_type: str = "test"
    # 不同方法对应不同原假设时用（如相关卡：Pearson ρ=0 / Spearman ρ_s=0 / 置换 独立）
    h0_by_method: tuple[tuple[str, str], ...] = ()

    def allows(self, role_name: str, column_type: str) -> bool:
        """某列的类型能否填进这个输入角色。"""
        for role in self.input_roles:
            if role.name == role_name:
                return column_type in role.types
        return False

    def h0_for(self, method_id: str | None) -> str:
        """取某个方法对应的 H0；没有分方法声明时回退到通用 h0。"""
        for key, value in self.h0_by_method:
            if key == method_id:
                return value
        return self.h0
