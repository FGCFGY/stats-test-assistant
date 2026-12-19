# -*- coding: utf-8 -*-
"""历史 AI 解读接口测试：选择校验、AI 失败、成功响应与不落盘。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.history_store import HistoryStore
from api.main import app
from stat_agent import llm_client

INTERPRETATION = "两条记录都描述同一数据集的工作情况。\n\n以上为 AI 非正式解读，需人工复核。"


def _record(record_id: str, fingerprint: str = "fp-1", **overrides) -> dict:
    payload = {
        "record_id": record_id,
        "created_at": "2026-12-09T12:00:00",
        "dataset": {"id": None, "label": "renewal_demo_6000.csv", "fingerprint": fingerprint},
        "card_id": "prop_one_group",
        "card_version": "v0.3",
        "card_type": "estimate",
        "intent": "risk",
        "title": "单组比例",
        "question": "事件比例是多少？",
        "status": "verified",
        "headline": "样本比例 20.67%，95% CI [19.66%, 21.71%]。",
        "method": {"method": "wilson", "label": "Wilson", "why": "正式方法固定为 Wilson。"},
        "result": {
            "p_hat": 0.20666666666666667,
            "ci_wilson": [0.19661035386921336, 0.21709834844361933],
            "ci_clopper_pearson": [0.19648228838424633, 0.21713701648580166],
            "n_analysis": 6000,
            "events": 1240,
            "non_events": 4760,
            "method": "wilson",
        },
        "blocks": {
            "descriptive": {"column": "renewed", "event_level_label": "1", "n_analysis": 6000},
            "preconditions": [],
            "caliber": {},
            "boundary": ["本卡不输出 p 值。"],
        },
        "card_extras": None,
        "sample_flow": {"n_total_raw": 6000, "n_analysis": 6000},
        "panel_snapshot": {"precision": {}, "coverage": {}},
        "panel_error": None,
        "evidence": {"available": True, "files": ["evidence", "report"]},
        "source": {"session_id": "s1", "app_version": "v0.1"},
        "raw_rows": [{"secret": "SECRET_RAW_CELL_42"}],
    }
    payload.update(overrides)
    return payload


def _dataset(instance_id: str | None = None, fingerprint: str = "fp-1") -> dict:
    return {
        "id": None,
        "label": "renewal_demo_6000.csv",
        "fingerprint": fingerprint,
        "instance_id": instance_id,
    }


class ApiHistoryInterpretTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "history"
        self.store = HistoryStore(self.root)
        patcher = patch("api.routes_history.HISTORY_ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)

    def _save(self, record_id: str, fingerprint: str = "fp-1", **overrides) -> None:
        self.store.save(_record(record_id, fingerprint=fingerprint, **overrides))

    def _interpret(self, record_ids: list[str]):
        return self.client.post("/api/history/interpret", json={"record_ids": record_ids})

    def _files(self) -> list[str]:
        return sorted(str(path.relative_to(self.root)) for path in self.root.rglob("*"))

    def test_empty_selection(self) -> None:
        response = self._interpret([])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_SELECTION_EMPTY")

    def test_too_many_records(self) -> None:
        ids = [f"20261209_12000{i}_abcdef0{i}" for i in range(6)]
        for record_id in ids:
            self._save(record_id)
        response = self._interpret(ids)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_SELECTION_TOO_MANY")

    def test_not_found(self) -> None:
        response = self._interpret(["20261209_120000_deadbeef"])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_NOT_FOUND")

    def test_invalid_record_id(self) -> None:
        response = self._interpret(["bad-id"])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_INVALID_ID")

    def test_not_verified(self) -> None:
        records_dir = self.root / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        record = _record("20261209_120000_deadbeef", status="failed")
        (records_dir / f"{record['record_id']}.json").write_text(
            json.dumps(record, ensure_ascii=False), encoding="utf-8"
        )
        response = self._interpret([record["record_id"]])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_NOT_VERIFIED")

    def test_dataset_mismatch(self) -> None:
        self._save("20261209_120000_aaaaaaaa", fingerprint="fp-1")
        self._save("20261209_120001_bbbbbbbb", fingerprint="fp-2")
        response = self._interpret(
            ["20261209_120000_aaaaaaaa", "20261209_120001_bbbbbbbb"]
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_DATASET_MISMATCH")

    def test_same_fingerprint_different_instance_mismatch(self) -> None:
        self._save("20261209_120000_aaaaaaaa", dataset=_dataset("ins-1"))
        self._save("20261209_120001_bbbbbbbb", dataset=_dataset("ins-2"))
        response = self._interpret(
            ["20261209_120000_aaaaaaaa", "20261209_120001_bbbbbbbb"]
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_DATASET_MISMATCH")

    def test_mixed_legacy_and_instance_mismatch(self) -> None:
        self._save("20261209_120000_aaaaaaaa", dataset=_dataset("ins-1"))
        self._save("20261209_120001_bbbbbbbb", dataset=_dataset(None))
        response = self._interpret(
            ["20261209_120000_aaaaaaaa", "20261209_120001_bbbbbbbb"]
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "HISTORY_DATASET_MISMATCH")

    def test_same_instance_allowed(self) -> None:
        self._save("20261209_120000_aaaaaaaa", dataset=_dataset("ins-1"))
        self._save("20261209_120001_bbbbbbbb", dataset=_dataset("ins-1"))
        with patch("api.history_interpret.llm_client.is_configured", return_value=True), patch(
            "api.history_interpret.llm_client.load_config",
            return_value={"model": "deepseek-chat"},
        ), patch(
            "api.history_interpret.llm_client.chat", return_value=INTERPRETATION
        ):
            response = self._interpret(
                ["20261209_120000_aaaaaaaa", "20261209_120001_bbbbbbbb"]
            )
        self.assertEqual(response.status_code, 200, response.text)

    def test_ai_not_configured(self) -> None:
        self._save("20261209_120000_aaaaaaaa")
        with patch("api.history_interpret.llm_client.is_configured", return_value=False):
            response = self._interpret(["20261209_120000_aaaaaaaa"])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "AI_UNAVAILABLE")

    def test_ai_failure(self) -> None:
        self._save("20261209_120000_aaaaaaaa")
        with patch("api.history_interpret.llm_client.is_configured", return_value=True), patch(
            "api.history_interpret.llm_client.chat",
            side_effect=llm_client.LLMError("offline"),
        ):
            response = self._interpret(["20261209_120000_aaaaaaaa"])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "AI_UNAVAILABLE")
        self.assertIn("offline", response.json()["error"]["message"])

    def test_success_and_no_disk_write(self) -> None:
        self._save("20261209_120000_aaaaaaaa")
        self._save("20261209_120001_bbbbbbbb")
        before = self._files()
        with patch("api.history_interpret.llm_client.is_configured", return_value=True), patch(
            "api.history_interpret.llm_client.load_config",
            return_value={"model": "deepseek-chat"},
        ), patch(
            "api.history_interpret.llm_client.chat", return_value=INTERPRETATION
        ) as chat:
            response = self._interpret(
                ["20261209_120000_aaaaaaaa", "20261209_120001_bbbbbbbb"]
            )

        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(
            [item["record_id"] for item in data["records"]],
            ["20261209_120000_aaaaaaaa", "20261209_120001_bbbbbbbb"],
        )
        self.assertTrue(data["facts"])
        for fact in data["facts"]:
            self.assertEqual(
                set(fact), {"record_id", "fact_id", "label", "value", "display"}
            )
        p_hat = next(item for item in data["facts"] if item["fact_id"] == "p_hat")
        self.assertEqual(p_hat["display"], "20.67%")
        self.assertEqual(data["interpretation"]["text"], INTERPRETATION)
        self.assertEqual(data["interpretation"]["model"], "deepseek-chat")
        self.assertIn("非正式", data["interpretation"]["disclaimer"])
        self.assertTrue(data["interpretation"]["generated_at"])

        messages = chat.call_args[0][0]
        prompt = json.dumps(messages, ensure_ascii=False)
        self.assertNotIn("SECRET_RAW_CELL_42", prompt)
        self.assertNotIn("api_key", prompt)
        self.assertIn("确定性事实表", prompt)
        self.assertEqual(before, self._files())


if __name__ == "__main__":
    unittest.main()
