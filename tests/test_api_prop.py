# -*- coding: utf-8 -*-
"""单组比例 API 测试：risk 意图、二分类候选、prepare、run/result/evidence、面板。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions


class ApiPropTest(unittest.TestCase):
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
            f"/api/sessions/{session_id}/intent", json={"intent": "risk"}
        )
        self.assertEqual(intent.status_code, 200, intent.text)
        return session_id

    def _prepare(self, session_id: str, column: str = "renewed", level: int = 1):
        return self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"column": column, "event_level_index": level},
        )

    def test_intent_risk_is_supported(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/intent", json={"intent": "risk"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["data"]["intent"], "risk")

    def test_variables_returns_binary_candidates(self) -> None:
        session_id = self._session()
        data = self.client.get(f"/api/sessions/{session_id}/variables").json()["data"]
        self.assertEqual(data["intent"], "risk")
        self.assertEqual(data["default_column"], "renewed")
        by_name = {item["name"]: item for item in data["binary_candidates"]}
        self.assertIn("renewed", by_name)
        self.assertIn("auto_renew", by_name)
        self.assertNotIn("channel", by_name)
        self.assertNotIn("monthly_spend", by_name)
        self.assertTrue(by_name["renewed"]["is_target"])
        self.assertEqual(
            [item["value"] for item in by_name["renewed"]["levels"]], [0, 1]
        )
        self.assertEqual(by_name["renewed"]["default_event_level_index"], 1)

    def test_prepare_returns_facts_and_method(self) -> None:
        session_id = self._session()
        response = self._prepare(session_id)
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertFalse(data["blocked"])
        self.assertIsNone(data["block_reason"])
        self.assertEqual(data["card_id"], "prop_one_group")
        self.assertEqual(data["card_type"], "estimate")
        self.assertEqual(data["method"]["method"], "wilson")
        self.assertEqual(data["facts"]["n_analysis"], 6000)
        self.assertEqual(data["facts"]["events"], 1240)
        self.assertAlmostEqual(data["facts"]["p_hat"], 1240 / 6000)
        self.assertTrue(data["preconditions"])

    def test_prepare_rejects_unknown_column(self) -> None:
        session_id = self._session()
        response = self._prepare(session_id, column="channel")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SELECTION")

    def test_prepare_requires_event_level(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"column": "renewed"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SELECTION")

    def test_prepare_rejects_invalid_event_level(self) -> None:
        session_id = self._session()
        response = self._prepare(session_id, level=2)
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
        self.assertEqual(data["card_id"], "prop_one_group")
        self.assertEqual(data["card_version"], "v0.3")
        self.assertEqual(data["method"]["method"], "wilson")
        self.assertAlmostEqual(data["result"]["p_hat"], 1240 / 6000)
        self.assertEqual(
            set(data["blocks"]),
            {"estimate", "descriptive", "preconditions", "caliber", "boundary"},
        )
        self.assertNotIn("test", data["blocks"])
        self.assertNotIn("p_value", data["blocks"]["estimate"])
        self.assertIn("method_comparison", data["card_extras"])
        self.assertTrue(data["evidence"]["available"])
        self.assertTrue(all(item["passed"] for item in data["invariants"]))
        self.assertTrue(data["history"]["saved"], data["history"]["error"])

        stored = self.client.get(f"/api/sessions/{session_id}/result").json()["data"]
        self.assertEqual(stored["status"], "verified")
        self.assertAlmostEqual(stored["result"]["p_hat"], 1240 / 6000)

        report = self.client.get(f"/api/sessions/{session_id}/evidence/report")
        self.assertEqual(report.status_code, 200)
        self.assertIn("单组比例", report.text)
        self.assertIn("Wilson", report.text)
        self.assertIn("Clopper-Pearson", report.text)

        evidence_files = list(Path(self._tmp.name).rglob("evidence.json"))
        self.assertEqual(len(evidence_files), 1)
        payload = json.loads(evidence_files[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["card_id"], "prop_one_group")
        self.assertEqual(payload["card_version"], "v0.3")
        self.assertEqual(payload["card_type"], "estimate")
        self.assertIn("card_extras", payload)
        self.assertNotIn("panel", payload)

    def test_result_requires_run(self) -> None:
        session_id = self._session()
        self._prepare(session_id)
        response = self.client.get(f"/api/sessions/{session_id}/result")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "RESULT_NOT_FOUND")

    def test_panel_options_and_modes(self) -> None:
        session_id = self._session()
        options = self.client.get(
            f"/api/sessions/{session_id}/panel/options"
        ).json()["data"]
        self.assertEqual(
            [item["value"] for item in options["modes"]],
            ["precision", "coverage"],
        )

        self._prepare(session_id)
        precision = self.client.post(
            f"/api/sessions/{session_id}/panel", json={"mode": "precision"}
        )
        self.assertEqual(precision.status_code, 200, precision.text)
        precision_data = precision.json()["data"]
        self.assertEqual(precision_data["mode"], "precision")
        self.assertEqual(len(precision_data["points"]), 50)
        self.assertEqual(precision_data["current_n"], 6000)

        coverage = self.client.post(
            f"/api/sessions/{session_id}/panel",
            json={"mode": "coverage", "seed": 42},
        )
        self.assertEqual(coverage.status_code, 200, coverage.text)
        coverage_data = coverage.json()["data"]
        self.assertEqual(coverage_data["seed"], 42)
        self.assertEqual(len(coverage_data["intervals"]), 100)
        self.assertEqual(
            coverage_data["covered"] + coverage_data["missed"], 100
        )

        coverage_again = self.client.post(
            f"/api/sessions/{session_id}/panel",
            json={"mode": "coverage", "seed": 42},
        ).json()["data"]
        self.assertEqual(
            coverage_data["intervals"], coverage_again["intervals"]
        )

    def test_panel_requires_prepared(self) -> None:
        session_id = self._session()
        response = self.client.post(f"/api/sessions/{session_id}/panel", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "PREPARED_REQUIRED")


if __name__ == "__main__":
    unittest.main()
