# -*- coding: utf-8 -*-
"""卡片注册表：card_id → CardSpec；按意图查卡也走这里。"""

from __future__ import annotations

from .base import CardSpec

REGISTRY: dict[str, CardSpec] = {}
INTENTS = ("compare", "relation", "risk", "quality")
CARD_TYPES = ("test", "estimate", "check")


def register_card(spec: CardSpec) -> CardSpec:
    """注册一张卡；重复 id 直接报错，避免两张卡悄悄覆盖。"""
    if spec.card_id in REGISTRY:
        raise ValueError(f"任务卡已注册：{spec.card_id}")
    if spec.intent not in INTENTS:
        raise ValueError(f"未知意图：{spec.intent}")
    if spec.card_type not in CARD_TYPES:
        raise ValueError(f"未知卡型：{spec.card_type}")
    if not spec.methods:
        raise ValueError(f"任务卡没有方法白名单：{spec.card_id}")
    REGISTRY[spec.card_id] = spec
    return spec


def get_card(card_id: str) -> CardSpec:
    if card_id not in REGISTRY:
        raise ValueError(f"未注册的任务卡：{card_id}")
    return REGISTRY[card_id]


def list_cards(intent: str | None = None) -> tuple[CardSpec, ...]:
    """按注册顺序列出；传 intent 只返回该意图下的卡。"""
    items = tuple(REGISTRY.values())
    if intent is None:
        return items
    return tuple(item for item in items if item.intent == intent)


def intents_with_cards() -> dict[str, int]:
    """每个意图各有几张卡；意图页用它判断按钮能不能点。"""
    return {intent: len(list_cards(intent)) for intent in INTENTS}
