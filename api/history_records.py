# -*- coding: utf-8 -*-
"""把一次 verified 结果组装成历史记录；不重算统计。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from stat_agent.cards import get_card

from .history_store import HistoryStore, generate_record_id

MISSING_META = {
    "title": "缺失率与模式",
    "question": "这份数据的缺失情况有多严重？缺失集中在哪些列和哪些行，完整样本还剩多少？",
    "card_type": "check",
    "intent": "quality",
    "version": "v0.1",
}


def _card_meta(card_id: str) -> dict:
    if card_id == "missing_profile":
        return dict(MISSING_META)
    spec = get_card(card_id)
    return {
        "title": spec.title,
        "question": spec.question,
        "card_type": spec.card_type,
        "intent": spec.intent,
        "version": spec.version,
    }


def _dataset(session: Any) -> dict:
    path = getattr(session, "path", None)
    label = Path(path).name if path else "未命名数据"
    fingerprint = getattr(getattr(session, "context", None), "data_fingerprint", "")
    return {
        "id": None,
        "label": label,
        "fingerprint": fingerprint,
    }


def _headline(summary: dict) -> str:
    explanation = summary.get("explanation")
    if isinstance(explanation, dict):
        text = explanation.get("text")
    else:
        text = explanation
    if text:
        first_line = str(text).strip().splitlines()[0].strip()
        if first_line:
            return first_line[:240]
    headline = summary.get("headline")
    return str(headline)[:240] if headline else "已完成一次检验"


def _evidence(summary: dict) -> dict:
    evidence = summary.get("evidence") or {}
    return {
        "available": bool(evidence.get("available")),
        "files": list(evidence.get("files") or []),
    }


def build_history_record(
    session: Any,
    summary: dict,
    card_id: str,
    panel_snapshot: Any = None,
    panel_error: str | None = None,
) -> dict:
    """从 API summary 组装记录；summary 必须已经是 verified 结果。"""
    meta = _card_meta(card_id)
    now = datetime.now()
    card = summary.get("card") or {}
    card_version = (
        summary.get("card_version")
        or card.get("version")
        or meta["version"]
    )
    result = summary.get("result")
    if result is None:
        result = summary.get("test") or {}
    return {
        "record_id": generate_record_id(now),
        "created_at": now.isoformat(timespec="seconds"),
        "dataset": _dataset(session),
        "card_id": card_id,
        "card_version": card_version,
        "card_type": summary.get("card_type") or meta["card_type"],
        "intent": summary.get("intent") or meta["intent"],
        "title": meta["title"],
        "question": meta["question"],
        "status": summary.get("status", "verified"),
        "headline": _headline(summary),
        "method": summary.get("method"),
        "result": result,
        "test": summary.get("test"),
        "card": summary.get("card"),
        "blocks": summary.get("blocks") or {},
        "card_extras": summary.get("card_extras"),
        "sample_flow": summary.get("sample_flow") or {},
        "panel_snapshot": panel_snapshot,
        "panel_error": panel_error,
        "evidence": _evidence(summary),
        "source": {
            "session_id": getattr(session, "session_id", None),
            "app_version": "v0.1",
        },
    }


def save_history(
    session: Any,
    summary: dict,
    card_id: str,
    panel_snapshot: Any = None,
    panel_error: str | None = None,
    store: HistoryStore | None = None,
) -> dict:
    """写历史；失败不抛出，返回 saved=false，避免拖垮主结果。"""
    try:
        record = build_history_record(
            session,
            summary,
            card_id,
            panel_snapshot=panel_snapshot,
            panel_error=panel_error,
        )
        target = store or HistoryStore(
            Path(__file__).resolve().parent.parent / "output" / "history"
        )
        target.save(record)
        return {
            "saved": True,
            "record_id": record["record_id"],
            "error": None,
        }
    except Exception as exc:  # 历史写失败不能把已算出的结论一起废掉
        return {
            "saved": False,
            "record_id": None,
            "error": str(exc),
        }
