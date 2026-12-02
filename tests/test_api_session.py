# -*- coding: utf-8 -*-
"""API 层测试：健康检查、示例载入、A 摘要、未知会话信封。"""

from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions, get_session
from stat_agent.data_layer import DATA_RULES_VERSION

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "人工测试数据" / "renewal_demo_6000.csv"
LEGACY = ROOT / "examples" / "credit_risk_numeric.csv"
TYPE_ENUM = {
    "continuous", "count", "binary", "categorical", "ordinal",
    "id", "constant", "text", "datetime",
}


class ApiSessionTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)

    def _load_demo(self) -> dict:
        response = self.client.post("/api/sessions/demo")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["ok"])
        return body["data"]

    def test_health_returns_envelope_and_no_key(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["ok"])
        data = body["data"]
        self.assertIsInstance(data["llm_configured"], bool)
        self.assertEqual(data["data_rules_version"], DATA_RULES_VERSION)
        lowered = response.text.lower()
        self.assertNotIn("api_key", lowered)
        self.assertNotIn("sk-", lowered)

    def test_demo_returns_session_and_file_contract(self) -> None:
        data = self._load_demo()
        raw = pd.read_csv(DEMO, encoding="utf-8-sig")
        context = data["context"]

        self.assertTrue(data["session_id"])
        self.assertEqual(context["file"]["name"], DEMO.name)
        self.assertEqual(context["file"]["n_total"], len(raw))
        self.assertEqual(context["file"]["n_columns"], raw.shape[1])
        self.assertEqual(context["data_rules_version"], DATA_RULES_VERSION)

        instance_id = context["dataset_instance_id"]
        self.assertEqual(len(instance_id), 16)
        self.assertEqual(context["dataset_instance_short"], instance_id[:8])

    def test_demo_context_covers_target_and_all_columns(self) -> None:
        context = self._load_demo()["context"]
        target = context["target"]
        self.assertEqual(target["column"], "renewed")
        self.assertEqual(target["positive"], 1)
        self.assertEqual(
            target["n_positive"] + target["n_negative"] + target["n_missing"],
            context["file"]["n_total"],
        )

        self.assertEqual(len(context["columns"]), context["file"]["n_columns"])
        for column in context["columns"]:
            self.assertIn(column["type"], TYPE_ENUM)
            self.assertGreaterEqual(column["missing_rate"], 0.0)
            self.assertLessEqual(column["missing_rate"], 1.0)

    def test_context_endpoint_returns_same_a(self) -> None:
        data = self._load_demo()
        response = self.client.get(f"/api/sessions/{data['session_id']}/context")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["data"]["session_id"], data["session_id"])
        self.assertEqual(body["data"]["context"], data["context"])

    def test_unknown_session_returns_error_envelope(self) -> None:
        response = self.client.get("/api/sessions/not-a-session/context")
        self.assertEqual(response.status_code, 404)
        body = response.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "SESSION_NOT_FOUND")
        self.assertTrue(body["error"]["message"])

    def test_each_demo_call_creates_new_session(self) -> None:
        first = self._load_demo()
        second = self._load_demo()
        self.assertNotEqual(first["session_id"], second["session_id"])

    def test_datasets_lists_synthetic_first(self) -> None:
        response = self.client.get("/api/datasets")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["default"], "renewal_demo")
        items = data["items"]
        self.assertEqual(
            [item["id"] for item in items],
            ["renewal_demo", "corr_demo", "credit_sample"],
        )
        self.assertEqual(items[0]["kind"], "synthetic")
        self.assertEqual(items[1]["kind"], "synthetic")
        self.assertEqual(items[2]["kind"], "legacy")
        expected_rows = {
            "renewal_demo": 6000,
            "corr_demo": 3000,
            "credit_sample": 5000,
        }
        for item in items:
            self.assertTrue(item["available"], item["id"])
            self.assertEqual(item["n_total"], expected_rows[item["id"]])

    def test_demo_dataset_param_loads_requested_file(self) -> None:
        response = self.client.post("/api/sessions/demo", params={"dataset": "credit_sample"})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["dataset"]["id"], "credit_sample")
        self.assertEqual(data["context"]["file"]["name"], LEGACY.name)
        self.assertEqual(data["context"]["target"]["column"], "RiskStatus")

    def test_demo_unknown_dataset_returns_error(self) -> None:
        response = self.client.post("/api/sessions/demo", params={"dataset": "nope"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "DATASET_NOT_FOUND")

    def test_expired_session_is_purged_on_new_session(self) -> None:
        data = self._load_demo()
        session_id = data["session_id"]
        session = get_session(session_id)
        session.created_at = session.created_at - timedelta(hours=3)

        self._load_demo()
        response = self.client.get(f"/api/sessions/{session_id}/context")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "SESSION_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
