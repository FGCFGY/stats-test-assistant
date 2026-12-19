# -*- coding: utf-8 -*-
"""历史记录存储单测：JSON 索引、记录详情、分页与错误处理。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from api.history_store import (
    HistoryStore,
    HistoryStoreError,
    generate_record_id,
    index_item,
)


def _record(
    record_id: str = "20261208_120000_abcd1234",
    created_at: str = "2026-12-08T12:00:00",
    **overrides,
) -> dict:
    payload = {
        "record_id": record_id,
        "created_at": created_at,
        "dataset": {
            "id": "renewal_demo",
            "label": "在线职业教育 · 课程续报",
            "fingerprint": "fp-renewal",
        },
        "card_id": "prop_one_group",
        "card_version": "v0.3",
        "card_type": "estimate",
        "intent": "risk",
        "title": "单组比例",
        "status": "verified",
        "headline": "样本比例 20.67%，95% CI [17.0%, 23.4%]。",
        "method": {"method": "wilson"},
        "result": {"p_hat": 0.2067},
        "blocks": {"estimate": {"value": 0.2067}},
        "card_extras": {"method_comparison": {"primary": "wilson"}},
        "sample_flow": {"n_after_a": 6000},
        "panel_snapshot": {"mode": "precision"},
        "panel_error": None,
        "evidence": {"available": True, "files": ["evidence", "report"]},
        "source": {"session_id": "s1", "app_version": "v0.1"},
    }
    payload.update(overrides)
    return payload


def _dataset(
    instance_id: str | None = None,
    fingerprint: str = "fp-renewal",
    a_summary: dict | None = None,
) -> dict:
    return {
        "id": None,
        "label": "续报模拟",
        "fingerprint": fingerprint,
        "instance_id": instance_id,
        "a_summary": a_summary,
    }


class HistoryStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "history"
        self.store = HistoryStore(self.root)

    def test_missing_index_is_empty(self) -> None:
        data = self.store.list()
        self.assertEqual(data["items"], [])
        self.assertEqual(data["total"], 0)
        self.assertEqual(data["limit"], 50)
        self.assertEqual(data["offset"], 0)

    def test_save_and_get(self) -> None:
        record = _record()
        item = self.store.save(record)
        self.assertEqual(item["record_id"], record["record_id"])
        self.assertTrue(item["has_panel"])
        self.assertTrue(item["evidence_available"])
        stored = self.store.get(record["record_id"])
        self.assertEqual(stored, record)
        self.assertTrue((self.root / "records" / f"{record['record_id']}.json").exists())
        self.assertTrue((self.root / "index.json").exists())

    def test_index_is_lightweight(self) -> None:
        self.store.save(_record())
        index = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        self.assertEqual(len(index), 1)
        self.assertNotIn("blocks", index[0])
        self.assertNotIn("result", index[0])
        self.assertNotIn("panel_snapshot", index[0])
        self.assertIn("headline", index[0])

    def test_list_sort_and_pagination(self) -> None:
        records = [
            _record("20261208_100000_aaaaaaaa", "2026-12-08T10:00:00"),
            _record("20261208_120000_bbbbbbbb", "2026-12-08T12:00:00"),
            _record("20261208_110000_cccccccc", "2026-12-08T11:00:00"),
        ]
        for record in records:
            self.store.save(record)
        data = self.store.list(limit=2, offset=0)
        self.assertEqual(data["total"], 3)
        self.assertEqual(len(data["items"]), 2)
        self.assertEqual(
            [item["record_id"] for item in data["items"]],
            ["20261208_120000_bbbbbbbb", "20261208_110000_cccccccc"],
        )
        next_page = self.store.list(limit=2, offset=2)
        self.assertEqual(len(next_page["items"]), 1)
        self.assertEqual(next_page["items"][0]["record_id"], "20261208_100000_aaaaaaaa")

    def test_limit_is_clamped(self) -> None:
        self.store.save(_record())
        self.assertEqual(self.store.list(limit=999)["limit"], 200)
        self.assertEqual(self.store.list(limit=0)["limit"], 1)
        self.assertEqual(self.store.list(offset=-10)["offset"], 0)

    def test_duplicate_record_raises(self) -> None:
        record = _record()
        self.store.save(record)
        with self.assertRaises(HistoryStoreError) as ctx:
            self.store.save(record)
        self.assertEqual(ctx.exception.code, "HISTORY_DUPLICATE")

    def test_invalid_record_id_raises(self) -> None:
        for record_id in ("", "../evil", "a-b", "a b"):
            with self.subTest(record_id=record_id):
                with self.assertRaises(HistoryStoreError) as ctx:
                    self.store.save(_record(record_id=record_id))
                self.assertEqual(ctx.exception.code, "HISTORY_INVALID_ID")
        with self.assertRaises(HistoryStoreError):
            self.store.get("../evil")

    def test_invalid_record_raises(self) -> None:
        with self.assertRaises(HistoryStoreError) as ctx:
            self.store.save(_record(card_id=""))
        self.assertEqual(ctx.exception.code, "HISTORY_INVALID_RECORD")

        with self.assertRaises(HistoryStoreError) as ctx:
            self.store.save(_record(status="failed"))
        self.assertEqual(ctx.exception.code, "HISTORY_NOT_VERIFIED")

        with self.assertRaises(HistoryStoreError) as ctx:
            self.store.save(_record(dataset={"label": "no fingerprint"}))
        self.assertEqual(ctx.exception.code, "HISTORY_INVALID_RECORD")

    def test_corrupt_index_raises(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "index.json").write_text("{bad json", encoding="utf-8")
        with self.assertRaises(HistoryStoreError) as ctx:
            self.store.list()
        self.assertEqual(ctx.exception.code, "HISTORY_INDEX_BROKEN")

    def test_corrupt_record_raises(self) -> None:
        self.store.records_dir.mkdir(parents=True, exist_ok=True)
        path = self.store.records_dir / "20261208_120000_abcd1234.json"
        path.write_text("{bad json", encoding="utf-8")
        with self.assertRaises(HistoryStoreError) as ctx:
            self.store.get("20261208_120000_abcd1234")
        self.assertEqual(ctx.exception.code, "HISTORY_RECORD_BROKEN")

    def test_get_missing_returns_none(self) -> None:
        self.assertIsNone(self.store.get("20261208_120000_deadbeef"))

    def test_grouped_by_instance_and_legacy(self) -> None:
        self.store.save(
            _record("20261208_100000_aaaaaaaa", "2026-12-08T10:00:00", dataset=_dataset("ins-1"))
        )
        self.store.save(
            _record("20261208_110000_bbbbbbbb", "2026-12-08T11:00:00", dataset=_dataset("ins-1"))
        )
        self.store.save(
            _record("20261208_120000_cccccccc", "2026-12-08T12:00:00", dataset=_dataset("ins-2"))
        )
        self.store.save(
            _record("20261208_090000_dddddddd", "2026-12-08T09:00:00", dataset=_dataset(None))
        )
        data = self.store.grouped()
        self.assertEqual(data["total_groups"], 3)
        self.assertEqual(data["total_records"], 4)
        groups = data["groups"]
        self.assertEqual(groups[0]["group_id"], "ins:ins-2")
        self.assertFalse(groups[0]["legacy"])
        self.assertEqual(groups[0]["count"], 1)
        self.assertEqual(groups[1]["group_id"], "ins:ins-1")
        self.assertEqual(groups[1]["count"], 2)
        self.assertEqual(
            [item["record_id"] for item in groups[1]["records"]],
            ["20261208_110000_bbbbbbbb", "20261208_100000_aaaaaaaa"],
        )
        self.assertEqual(groups[2]["group_id"], "legacy:fp-renewal")
        self.assertTrue(groups[2]["legacy"])
        self.assertIsNone(groups[2]["dataset"]["instance_id"])

    def test_grouped_pagination_by_group(self) -> None:
        self.store.save(
            _record("20261208_090000_aaaaaaaa", "2026-12-08T09:00:00", dataset=_dataset(None))
        )
        self.store.save(
            _record("20261208_100000_bbbbbbbb", "2026-12-08T10:00:00", dataset=_dataset("ins-1"))
        )
        self.store.save(
            _record("20261208_110000_cccccccc", "2026-12-08T11:00:00", dataset=_dataset("ins-2"))
        )
        first = self.store.grouped(limit=2, offset=0)
        self.assertEqual(first["total_groups"], 3)
        self.assertEqual(len(first["groups"]), 2)
        second = self.store.grouped(limit=2, offset=2)
        self.assertEqual(len(second["groups"]), 1)
        self.assertEqual(second["groups"][0]["group_id"], "legacy:fp-renewal")

    def test_grouped_empty(self) -> None:
        data = self.store.grouped()
        self.assertEqual(data["groups"], [])
        self.assertEqual(data["total_groups"], 0)
        self.assertEqual(data["total_records"], 0)

    def test_grouped_legacy_same_fingerprint_merges(self) -> None:
        self.store.save(
            _record("20261208_100000_aaaaaaaa", "2026-12-08T10:00:00", dataset=_dataset(None))
        )
        self.store.save(
            _record("20261208_110000_bbbbbbbb", "2026-12-08T11:00:00", dataset=_dataset(None))
        )
        data = self.store.grouped()
        self.assertEqual(data["total_groups"], 1)
        self.assertEqual(data["groups"][0]["group_id"], "legacy:fp-renewal")
        self.assertEqual(data["groups"][0]["count"], 2)

    def test_index_item_includes_instance_and_summary(self) -> None:
        item = index_item(
            _record(dataset=_dataset("ins-1", a_summary={"target": "renewed"}))
        )
        self.assertEqual(item["dataset"]["instance_id"], "ins-1")
        self.assertEqual(item["dataset"]["a_summary"]["target"], "renewed")

    def test_generate_record_id(self) -> None:
        record_id = generate_record_id()
        self.assertRegex(record_id, r"^\d{8}_\d{6}_[0-9a-f]{8}$")
        self.assertNotEqual(record_id, generate_record_id())

    def test_index_item_has_required_fields(self) -> None:
        item = index_item(_record())
        self.assertEqual(
            set(item),
            {
                "record_id",
                "created_at",
                "dataset",
                "card_id",
                "card_version",
                "card_type",
                "intent",
                "title",
                "status",
                "headline",
                "has_panel",
                "evidence_available",
            },
        )
        self.assertEqual(item["dataset"]["fingerprint"], "fp-renewal")


if __name__ == "__main__":
    unittest.main()
