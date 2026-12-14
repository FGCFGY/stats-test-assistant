# -*- coding: utf-8 -*-
"""质量卡缺失率与模式 API 测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions


class ApiMissingTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = patch("api.routes_result.OUTPUT_ROOT", Path(self._tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _session(self) -> str:
        response = self.client.post("/api/sessions/demo")
        self.assertEqual(response.status_code, 200, response.text)
        session_id = response.json()["data"]["session_id"]
        intent = self.client.post(
            f"/api/sessions/{session_id}/intent", json={"intent": "quality"}
        )
        self.assertEqual(intent.status_code, 200, intent.text)
        return session_id

    def _prepare(self, session_id: str, columns: list[str] | None = None):
        return self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={
                "columns": columns
                or ["renewed", "monthly_spend", "satisfaction_score"]
            },
        )

    def test_quality_intent_supported(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/intent", json={"intent": "quality"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["data"]["intent"], "quality")

    def test_variables_returns_all_columns(self) -> None:
        session_id = self._session()
        data = self.client.get(f"/api/sessions/{session_id}/variables").json()["data"]
        self.assertEqual(data["intent"], "quality")
        names = [item["name"] for item in data["quality_columns"]]
        self.assertEqual(data["default_columns"], names)
        self.assertIn("renewed", names)
        self.assertIn("monthly_spend", names)
        self.assertIn("channel", names)
        self.assertIn("learner_id", names)
        self.assertTrue(all(item["default_selected"] for item in data["quality_columns"]))
        by_name = {item["name"]: item for item in data["quality_columns"]}
        self.assertTrue(by_name["renewed"]["is_target"])

    def test_prepare_returns_facts(self) -> None:
        session_id = self._session()
        response = self._prepare(session_id)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["card_id"], "missing_profile")
        self.assertEqual(data["card_type"], "check")
        self.assertFalse(data["blocked"])
        self.assertEqual(
            data["selected_columns"],
            ["renewed", "monthly_spend", "satisfaction_score"],
        )
        self.assertEqual(len(data["columns"]), 3)
        self.assertIn("patterns", data)
        self.assertIn("complete_case", data)
        self.assertEqual(data["sample_flow"]["n_after_a"], 6000)
        self.assertIn("summary", data)
        self.assertNotIn("method", data)

    def test_prepare_requires_columns(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/prepare", json={"columns": []}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SELECTION")

    def test_prepare_rejects_unknown_column(self) -> None:
        session_id = self._session()
        response = self._prepare(session_id, ["renewed", "not_a_column"])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SELECTION")

    def test_run_result_and_evidence(self) -> None:
        session_id = self._session()
        self._prepare(session_id)
        response = self.client.post(f"/api/sessions/{session_id}/run", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["status"], "verified")
        self.assertEqual(data["run_status"], "verified")
        self.assertEqual(data["card_id"], "missing_profile")
        self.assertEqual(data["card_version"], "v0.1")
        self.assertEqual(
            set(data["blocks"]),
            {"descriptive", "caliber", "boundary"},
        )
        self.assertNotIn("test", data["blocks"])
        self.assertNotIn("estimate", data["blocks"])
        self.assertNotIn("p_value", json.dumps(data["blocks"], ensure_ascii=False))
        self.assertTrue(data["evidence"]["available"])
        self.assertTrue(all(item["passed"] for item in data["invariants"]))
        self.assertTrue(data["history"]["saved"], data["history"]["error"])

        stored = self.client.get(f"/api/sessions/{session_id}/result").json()["data"]
        self.assertEqual(stored["status"], "verified")
        self.assertEqual(stored["card_id"], "missing_profile")

        report = self.client.get(f"/api/sessions/{session_id}/evidence/report")
        self.assertEqual(report.status_code, 200)
        self.assertIn("缺失率与模式", report.text)
        self.assertIn("按列缺失", report.text)
        self.assertIn("完整行", report.text)

        evidence_files = list(Path(self._tmp.name).rglob("evidence.json"))
        self.assertEqual(len(evidence_files), 1)
        payload = json.loads(evidence_files[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["card_id"], "missing_profile")
        self.assertEqual(payload["card_version"], "v0.1")
        self.assertEqual(payload["card_type"], "check")
        self.assertIn("facts", payload)
        self.assertNotIn("panel", payload)
        self.assertNotIn('"p_value":', json.dumps(payload, ensure_ascii=False))

    def test_result_requires_run(self) -> None:
        session_id = self._session()
        self._prepare(session_id)
        response = self.client.get(f"/api/sessions/{session_id}/result")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "RESULT_NOT_FOUND")

    def test_panel_unavailable(self) -> None:
        session_id = self._session()
        options = self.client.get(f"/api/sessions/{session_id}/panel/options")
        self.assertEqual(options.status_code, 400)
        self.assertEqual(options.json()["error"]["code"], "PANEL_UNAVAILABLE")
        self._prepare(session_id)
        panel = self.client.post(f"/api/sessions/{session_id}/panel", json={})
        self.assertEqual(panel.status_code, 400)
        self.assertEqual(panel.json()["error"]["code"], "PANEL_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
