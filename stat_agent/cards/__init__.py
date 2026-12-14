# -*- coding: utf-8 -*-
"""任务卡注册表入口：导入本包即完成内置卡的注册。"""

from __future__ import annotations

from .base import CardSpec, InputRole
from .corr_two_vars.spec import CORR_TWO_VARS_SPEC
from .mean_diff.spec import MEAN_DIFF_SPEC
from .prop_one_group.spec import PROP_ONE_GROUP_SPEC
from .registry import INTENTS, get_card, intents_with_cards, list_cards, register_card

register_card(MEAN_DIFF_SPEC)
register_card(CORR_TWO_VARS_SPEC)
register_card(PROP_ONE_GROUP_SPEC)

__all__ = [
    "CORR_TWO_VARS_SPEC",
    "CardSpec",
    "InputRole",
    "INTENTS",
    "MEAN_DIFF_SPEC",
    "PROP_ONE_GROUP_SPEC",
    "get_card",
    "intents_with_cards",
    "list_cards",
    "register_card",
]
