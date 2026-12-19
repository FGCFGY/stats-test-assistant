# -*- coding: utf-8 -*-
"""历史记录组装与写入的单测。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from api.history_records import build_history_record, save_history
from api.history_store import HistoryStore


def _session():
    return SimpleNamespace(
        session_id="s1",
        path=Path("renewal_demo_6000.csv"),
        context=SimpleNamespace(data_fingerprint="fp-renewal"),
    )


def _summary():
    return {
        "status": "verified",
        "card_id": "prop_one_group",
        "card_version": "v0.3",
        "card_type": "estimate",
        "intent": "risk",
        "explanation": {"text": "样本比例 20.67%，95% CI [17.0%, 23.4%]。"},
        "method": {"method": "wilson", "label": "Wilson"},
        "result": {"p_hat": 0.2067, "ci_wilson": [0.17, 0.234]},
        "blocks": {"estimate": {"value": 0.2067}},
        "card_extras": {"method_comparison": {"primary": "wilson"}},
        "sample_flow": {"n_after_a": 6000},
        "evidence": {"available": True, "files": ["evidence", "report"]},
    }


class HistoryRecordsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = HistoryStore(Path(self._tmp.name) / "history")

    def test_build_record(self) -> None:
        record = build_history_record(
            _session(),
            _summary(),
            "prop_one_group",
            panel_snapshot={"precision": {"current_n": 6000}},
        )
        self.assertEqual(record["card_id"], "prop_one_group")
        self.assertEqual(record["card_version"], "v0.3")
        self.assertEqual(record["card_type"], "estimate")
        self.assertEqual(record["intent"], "risk")
        self.assertEqual(record["title"], "单组比例")
        self.assertEqual(record["status"], "verified")
        self.assertIn("样本比例", record["headline"])
        self.assertEqual(record["dataset"]["fingerprint"], "fp-renewal")
        self.assertEqual(record["dataset"]["label"], "renewal_demo_6000.csv")
        self.assertIsNone(record["dataset"]["instance_id"])
        self.assertIsNone(record["dataset"]["a_summary"])
        self.assertIn("panel_snapshot", record)
        self.assertTrue(record["evidence"]["available"])
        self.assertNotIn("raw_df", record)
        self.assertEqual(record["source"]["session_id"], "s1")

    def test_build_record_with_instance_and_a_summary(self) -> None:
        session = SimpleNamespace(
            session_id="s1",
            path=Path("renewal_demo_6000.csv"),
            context=SimpleNamespace(
                data_fingerprint="fp-renewal",
                dataset_instance_id="ins-abc",
                preprocess_config=SimpleNamespace(
                    target="renewed",
                    positive=1,
                    type_overrides={"edu_level": "ordinal"},
                    dedup_mode="drop",
                    duplicate_id_column=None,
                    sentinel_enabled=True,
                    sentinel_codes=("-1", "-9"),
                    sentinel_overrides={},
                ),
            ),
        )
        record = build_history_record(session, _summary(), "prop_one_group")
        self.assertEqual(record["dataset"]["instance_id"], "ins-abc")
        summary = record["dataset"]["a_summary"]
        self.assertEqual(summary["target"], "renewed")
        self.assertEqual(summary["positive"], "1")
        self.assertEqual(summary["dedup_mode"], "drop")
        self.assertTrue(summary["sentinel_enabled"])
        self.assertEqual(summary["sentinel_codes_count"], 2)
        self.assertEqual(summary["type_overrides_count"], 1)

    def test_build_missing_record_meta(self) -> None:
        summary = {
            "status": "verified",
            "card_version": "v0.1",
            "card_type": "check",
            "intent": "quality",
            "explanation": {"text": "本次检查 14 列，完整行 4390 行。"},
            "result": {"n_columns": 14, "n_after_a": 6000},
            "blocks": {"descriptive": {}},
            "sample_flow": {"n_after_a": 6000},
            "evidence": {"available": True, "files": ["evidence", "report"]},
        }
        record = build_history_record(
            _session(), summary, "missing_profile", panel_snapshot=None
        )
        self.assertEqual(record["title"], "缺失率与模式")
        self.assertEqual(record["card_type"], "check")
        self.assertEqual(record["intent"], "quality")
        self.assertIsNone(record["panel_snapshot"])
        self.assertIn("本次检查", record["headline"])

    def test_save_and_read(self) -> None:
        result = save_history(
            _session(),
            _summary(),
            "prop_one_group",
            panel_snapshot={"precision": {"current_n": 6000}},
            store=self.store,
        )
        self.assertTrue(result["saved"], result["error"])
        record_id = result["record_id"]
        stored = self.store.get(record_id)
        self.assertIsNotNone(stored)
        self.assertEqual(stored["card_id"], "prop_one_group")
        self.assertEqual(self.store.list()["total"], 1)

    def test_save_failure_is_returned(self) -> None:
        self.store.root.mkdir(parents=True, exist_ok=True)
        (self.store.index_path).write_text("{bad json", encoding="utf-8")
        result = save_history(
            _session(),
            _summary(),
            "prop_one_group",
            store=self.store,
        )
        self.assertFalse(result["saved"])
        self.assertIsNone(result["record_id"])
        self.assertIn("索引", result["error"])

    def test_panel_error_is_kept(self) -> None:
        result = save_history(
            _session(),
            _summary(),
            "prop_one_group",
            panel_snapshot=None,
            panel_error="面板快照失败：测试",
            store=self.store,
        )
        record = self.store.get(result["record_id"])
        self.assertIsNone(record["panel_snapshot"])
        self.assertIn("面板快照失败", record["panel_error"])


if __name__ == "__main__":
    unittest.main()
