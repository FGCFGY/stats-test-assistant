# -*- coding: utf-8 -*-
"""历史列表/详情 API 测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.history_store import HistoryStore
from api.main import app


def _record(record_id: str, created_at: str, **overrides) -> dict:
    payload = {
        "record_id": record_id,
        "created_at": created_at,
        "dataset": {
            "id": "renewal_demo",
            "label": "续报模拟",
            "fingerprint": "fp-renewal",
        },
        "card_id": "prop_one_group",
        "card_version": "v0.3",
        "card_type": "estimate",
        "intent": "risk",
        "title": "单组比例",
        "status": "verified",
        "headline": "样本比例 20.67%。",
        "method": {"method": "wilson"},
        "result": {"p_hat": 0.2067},
        "blocks": {"estimate": {"value": 0.2067}},
        "sample_flow": {"n_after_a": 6000},
        "panel_snapshot": {"precision": {}},
        "evidence": {"available": True, "files": ["evidence", "report"]},
        "source": {"session_id": "s1", "app_version": "v0.1"},
    }
    payload.update(overrides)
    return payload


class ApiHistoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "history"
        self.store = HistoryStore(self.root)
        patcher = patch("api.routes_history.HISTORY_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)

    def test_empty_history(self) -> None:
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["items"], [])
        self.assertEqual(data["total"], 0)

    def test_list_pagination_and_lightweight_index(self) -> None:
        for record in (
            _record("20261208_100000_aaaaaaaa", "2026-12-08T10:00:00"),
            _record("20261208_120000_bbbbbbbb", "2026-12-08T12:00:00"),
            _record("20261208_110000_cccccccc", "2026-12-08T11:00:00"),
        ):
            self.store.save(record)
        response = self.client.get("/api/history?limit=2&offset=0")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["total"], 3)
        self.assertEqual(
            [item["record_id"] for item in data["items"]],
            ["20261208_120000_bbbbbbbb", "20261208_110000_cccccccc"],
        )
        self.assertNotIn("blocks", data["items"][0])
        self.assertNotIn("result", data["items"][0])

        second = self.client.get("/api/history?limit=2&offset=2").json()["data"]
        self.assertEqual(len(second["items"]), 1)
        self.assertEqual(second["items"][0]["record_id"], "20261208_100000_aaaaaaaa")

    def test_grouped_list(self) -> None:
        base = {"id": None, "label": "续报模拟", "fingerprint": "fp-renewal"}
        cases = (
            ("20261208_090000_dddddddd", "2026-12-08T09:00:00", {}),
            ("20261208_100000_aaaaaaaa", "2026-12-08T10:00:00", {"instance_id": "ins-1"}),
            ("20261208_110000_bbbbbbbb", "2026-12-08T11:00:00", {"instance_id": "ins-1"}),
            ("20261208_120000_cccccccc", "2026-12-08T12:00:00", {"instance_id": "ins-2"}),
        )
        for record_id, created_at, extra in cases:
            self.store.save(
                _record(record_id, created_at, dataset={**base, **extra})
            )
        response = self.client.get("/api/history?grouped=true")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["total_groups"], 3)
        self.assertEqual(data["total_records"], 4)
        self.assertEqual(
            [group["group_id"] for group in data["groups"]],
            ["ins:ins-2", "ins:ins-1", "legacy:fp-renewal"],
        )
        self.assertEqual(data["groups"][1]["count"], 2)
        self.assertTrue(data["groups"][2]["legacy"])

    def test_detail(self) -> None:
        record = _record("20261208_120000_abcd1234", "2026-12-08T12:00:00")
        self.store.save(record)
        response = self.client.get("/api/history/20261208_120000_abcd1234")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["record_id"], record["record_id"])
        self.assertEqual(data["card_id"], "prop_one_group")
        self.assertIn("blocks", data)
        self.assertIn("panel_snapshot", data)

    def test_detail_not_found(self) -> None:
        response = self.client.get("/api/history/20261208_120000_deadbeef")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_NOT_FOUND")

    def test_invalid_record_id(self) -> None:
        response = self.client.get("/api/history/bad-id")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_INVALID_ID")

    def test_corrupt_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "index.json").write_text("{bad json", encoding="utf-8")
        response = self.client.get("/api/history")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_INDEX_BROKEN")

    def test_corrupt_record(self) -> None:
        record = _record("20261208_120000_abcd1234", "2026-12-08T12:00:00")
        self.store.save(record)
        (self.root / "records" / f"{record['record_id']}.json").write_text(
            "{bad json", encoding="utf-8"
        )
        response = self.client.get(f"/api/history/{record['record_id']}")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_RECORD_BROKEN")

    def test_list_limit_and_offset_validation(self) -> None:
        self.assertEqual(self.client.get("/api/history?limit=0").status_code, 422)
        self.assertEqual(self.client.get("/api/history?offset=-1").status_code, 422)


if __name__ == "__main__":
    unittest.main()
