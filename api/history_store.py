# -*- coding: utf-8 -*-
"""历史检验记录的持久化存储。

只存结果摘要与记录详情，不存原始行。索引与记录都是 JSON 文件：
output/history/index.json
output/history/records/<record_id>.json
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
DEFAULT_LIMIT = 50
MAX_LIMIT = 200
INDEX_NAME = "index.json"
RECORDS_DIR = "records"


class HistoryStoreError(Exception):
    """历史存储错误；code 供 API 转成稳定错误码。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def generate_record_id(now: datetime | None = None) -> str:
    moment = now or datetime.now()
    return f"{moment:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _validate_record_id(record_id: str) -> str:
    value = str(record_id or "")
    if not value or not RECORD_ID_RE.match(value):
        raise HistoryStoreError(
            "HISTORY_INVALID_ID",
            "record_id 只能包含字母、数字和下划线。",
        )
    return value


def _validate_record(record: dict) -> str:
    if not isinstance(record, dict):
        raise HistoryStoreError("HISTORY_INVALID_RECORD", "记录必须是 JSON 对象。")
    record_id = _validate_record_id(record.get("record_id", ""))
    required = (
        "created_at",
        "dataset",
        "card_id",
        "card_version",
        "card_type",
        "intent",
        "title",
        "status",
        "headline",
    )
    missing = [key for key in required if not record.get(key)]
    if missing:
        raise HistoryStoreError(
            "HISTORY_INVALID_RECORD",
            f"记录缺少字段：{', '.join(missing)}",
        )
    if record["status"] != "verified":
        raise HistoryStoreError(
            "HISTORY_NOT_VERIFIED",
            "历史只记录 verified 结果。",
        )
    dataset = record.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("fingerprint"):
        raise HistoryStoreError(
            "HISTORY_INVALID_RECORD",
            "dataset.fingerprint 不能为空。",
        )
    return record_id


def index_item(record: dict) -> dict:
    """从完整记录生成索引条目；索引不存 blocks/result。"""
    return {
        "record_id": record["record_id"],
        "created_at": record["created_at"],
        "dataset": {
            "id": (record.get("dataset") or {}).get("id"),
            "label": (record.get("dataset") or {}).get("label", ""),
            "fingerprint": (record.get("dataset") or {}).get("fingerprint", ""),
            "instance_id": (record.get("dataset") or {}).get("instance_id"),
            "a_summary": (record.get("dataset") or {}).get("a_summary"),
        },
        "card_id": record["card_id"],
        "card_version": record["card_version"],
        "card_type": record["card_type"],
        "intent": record["intent"],
        "title": record["title"],
        "status": record["status"],
        "headline": record["headline"],
        "has_panel": bool(record.get("panel_snapshot")),
        "evidence_available": bool((record.get("evidence") or {}).get("available")),
    }


def _normalize_page(limit: int, offset: int) -> tuple[int, int]:
    try:
        safe_limit = int(limit)
        safe_offset = int(offset)
    except (TypeError, ValueError) as exc:
        raise HistoryStoreError(
            "HISTORY_INVALID_PAGE",
            "limit 和 offset 必须是整数。",
        ) from exc
    return max(1, min(safe_limit, MAX_LIMIT)), max(0, safe_offset)


class HistoryStore:
    """历史记录存储；一个实例对应一个 history 根目录。"""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.records_dir = self.root / RECORDS_DIR
        self.index_path = self.root / INDEX_NAME

    def _read_index(self) -> list[dict]:
        if not self.index_path.exists():
            return []
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HistoryStoreError(
                "HISTORY_INDEX_BROKEN",
                f"历史索引无法读取：{exc}",
            ) from exc
        if not isinstance(payload, list):
            raise HistoryStoreError(
                "HISTORY_INDEX_BROKEN",
                "历史索引必须是数组。",
            )
        return [item for item in payload if isinstance(item, dict)]

    def _write_index(self, items: list[dict]) -> None:
        _atomic_write_json(self.index_path, items)

    def _record_path(self, record_id: str) -> Path:
        return self.records_dir / f"{_validate_record_id(record_id)}.json"

    def save(self, record: dict) -> dict:
        """写一条记录并更新索引；记录写入后不可变。"""
        record_id = _validate_record(record)
        path = self._record_path(record_id)
        items = self._read_index()
        if path.exists() or any(
            item.get("record_id") == record_id for item in items
        ):
            raise HistoryStoreError(
                "HISTORY_DUPLICATE",
                f"记录 {record_id} 已存在，历史记录不可覆盖。",
            )
        _atomic_write_json(path, record)
        items.append(index_item(record))
        items.sort(
            key=lambda item: (
                str(item.get("created_at", "")),
                str(item.get("record_id", "")),
            ),
            reverse=True,
        )
        self._write_index(items)
        return index_item(record)

    def list(self, limit: int = DEFAULT_LIMIT, offset: int = 0) -> dict:
        items = self._read_index()
        safe_limit, safe_offset = _normalize_page(limit, offset)
        window = items[safe_offset : safe_offset + safe_limit]
        return {
            "items": window,
            "total": len(items),
            "limit": safe_limit,
            "offset": safe_offset,
        }

    def grouped(self, limit: int = DEFAULT_LIMIT, offset: int = 0) -> dict:
        """按数据实例 A_i 分组；无 instance_id 的旧记录按文件指纹归入 legacy 组。"""
        items = sorted(
            self._read_index(),
            key=lambda item: (
                str(item.get("created_at", "")),
                str(item.get("record_id", "")),
            ),
            reverse=True,
        )
        safe_limit, safe_offset = _normalize_page(limit, offset)
        groups: dict[str, dict] = {}
        order: list[str] = []
        for item in items:
            dataset = item.get("dataset") or {}
            instance_id = dataset.get("instance_id")
            if instance_id:
                group_id = f"ins:{instance_id}"
            else:
                group_id = f"legacy:{dataset.get('fingerprint') or ''}"
            group = groups.get(group_id)
            if group is None:
                group = {
                    "group_id": group_id,
                    "legacy": not bool(instance_id),
                    "dataset": {
                        "id": dataset.get("id"),
                        "label": dataset.get("label", ""),
                        "fingerprint": dataset.get("fingerprint", ""),
                        "instance_id": instance_id,
                        "a_summary": dataset.get("a_summary"),
                    },
                    "count": 0,
                    "latest_at": item.get("created_at"),
                    "records": [],
                }
                groups[group_id] = group
                order.append(group_id)
            group["records"].append(item)
            group["count"] += 1
        all_groups = [groups[group_id] for group_id in order]
        window = all_groups[safe_offset : safe_offset + safe_limit]
        return {
            "groups": window,
            "total_groups": len(all_groups),
            "total_records": len(items),
            "limit": safe_limit,
            "offset": safe_offset,
        }

    def get(self, record_id: str) -> dict | None:
        path = self._record_path(record_id)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HistoryStoreError(
                "HISTORY_RECORD_BROKEN",
                f"历史记录无法读取：{exc}",
            ) from exc
        if not isinstance(payload, dict):
            raise HistoryStoreError(
                "HISTORY_RECORD_BROKEN",
                "历史记录必须是 JSON 对象。",
            )
        return payload


def default_history_store() -> HistoryStore:
    root = Path(__file__).resolve().parent.parent / "output" / "history"
    return HistoryStore(root)
