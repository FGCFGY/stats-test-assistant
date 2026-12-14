# -*- coding: utf-8 -*-
"""API 方案层测试：意图闸门、变量候选、prepare 摘要与 A 失效。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions

BLOCK_CSV = """grp,x,status
0,1.25,0
0,2.25,0
1,3.25,1
1,4.25,1
0,5.25,
1,6.25,
0,7.25,
1,8.25,
0,9.25,
1,10.25,
"""


class ApiAnalysisTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)

    def _demo(self) -> dict:
        response = self.client.post("/api/sessions/demo")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def _intent(self, session_id: str, intent: str = "compare"):
        return self.client.post(
            f"/api/sessions/{session_id}/intent", json={"intent": intent}
        )

    def _variables(self, session_id: str) -> dict:
        response = self.client.get(f"/api/sessions/{session_id}/variables")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def _prepare(self, session_id: str, group: str, variable: str, use_llm: bool = False):
        return self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"group": group, "variable": variable, "use_llm": use_llm},
        )

    def test_all_four_intents_supported(self) -> None:
        session_id = self._demo()["session_id"]
        for intent in ("compare", "relation", "risk", "quality"):
            with self.subTest(intent=intent):
                self.assertEqual(
                    self._intent(session_id, intent).status_code, 200
                )
        unsupported = self._intent(session_id, "unknown")
        self.assertEqual(unsupported.status_code, 400)
        self.assertEqual(unsupported.json()["error"]["code"], "INTENT_UNSUPPORTED")

    def test_variables_returns_candidates(self) -> None:
        session_id = self._demo()["session_id"]
        self._intent(session_id)
        data = self._variables(session_id)

        self.assertEqual(data["default_group"], "renewed")
        group_names = [item["column"] for item in data["group_candidates"]]
        self.assertIn("renewed", group_names)
        self.assertTrue(all(item["allowed_for_mean"] for item in data["group_candidates"]))

        variable_names = [item["name"] for item in data["variable_candidates"]]
        self.assertIn("monthly_spend", variable_names)
        self.assertNotIn("renewed", variable_names)
        self.assertEqual(data["default_variable"], variable_names[0])

    def test_prepare_requires_intent(self) -> None:
        session_id = self._demo()["session_id"]
        data = self._variables(session_id)
        response = self._prepare(session_id, data["default_group"], data["default_variable"])
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INTENT_REQUIRED")

    def test_prepare_returns_method_and_bootstrap(self) -> None:
        session_id = self._demo()["session_id"]
        self._intent(session_id)
        data = self._variables(session_id)

        response = self._prepare(session_id, data["default_group"], data["default_variable"])
        self.assertEqual(response.status_code, 200, response.text)
        prepared = response.json()["data"]

        self.assertIsNone(prepared["block_reason"])
        self.assertIsNotNone(prepared["method"])
        self.assertIn(prepared["method"]["method"], {"welch_t", "permutation_mean"})
        self.assertTrue(prepared["method"]["why"])
        self.assertEqual(prepared["bootstrap"]["B"], 1000)
        self.assertEqual(prepared["bootstrap"]["source"], "default")
        self.assertAlmostEqual(prepared["bootstrap"]["p_resolution"], 1 / 1001)

        facts = prepared["facts"]
        self.assertEqual(facts["group"], data["default_group"])
        self.assertEqual(facts["variable"], data["default_variable"])
        self.assertGreater(facts["group1"]["n"], 0)
        self.assertLessEqual(prepared["sample_flow"]["n_analysis"], 6000)
        self.assertTrue(prepared["preconditions"])
        self.assertTrue(prepared["boundary"])
        self.assertIsInstance(prepared["warnings"], list)

    def test_prepare_rejects_unknown_variable(self) -> None:
        session_id = self._demo()["session_id"]
        self._intent(session_id)
        data = self._variables(session_id)
        response = self._prepare(session_id, data["default_group"], "不存在的列")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SELECTION")

    def test_prepared_cleared_after_a_change(self) -> None:
        session_id = self._demo()["session_id"]
        self._intent(session_id)
        data = self._variables(session_id)
        self.assertEqual(
            self._prepare(session_id, data["default_group"], data["default_variable"]).status_code,
            200,
        )
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/prepared").status_code, 200
        )

        applied = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json={
                "dedup_mode": "keep",
                "type_overrides": {"monthly_spend": "categorical"},
                "target": "renewed",
                "positive": 1,
            },
        )
        self.assertEqual(applied.status_code, 200, applied.text)
        self.assertTrue(applied.json()["data"]["a_changed"])
        missing = self.client.get(f"/api/sessions/{session_id}/prepared")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "PREPARED_NOT_FOUND")

    def test_prepare_rejects_llm_without_configuration(self) -> None:
        session_id = self._demo()["session_id"]
        self._intent(session_id)
        data = self._variables(session_id)
        with patch("api.routes_analysis.is_configured", return_value=False):
            response = self._prepare(
                session_id, data["default_group"], data["default_variable"], use_llm=True
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "LLM_NOT_CONFIGURED")

    def test_prepare_blocked_by_target_missing(self) -> None:
        response = self.client.post(
            "/api/sessions/upload",
            files={"file": ("blocked.csv", BLOCK_CSV.encode("utf-8"), "text/csv")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        session_id = response.json()["data"]["session_id"]
        self._intent(session_id)

        prepared = self._prepare(session_id, "grp", "x")
        self.assertEqual(prepared.status_code, 200, prepared.text)
        data = prepared.json()["data"]
        self.assertIsNotNone(data["block_reason"])
        self.assertIn("目标缺失", data["block_reason"])
        self.assertIsNone(data["method"])
        self.assertIsNone(data["bootstrap"]["B"])


if __name__ == "__main__":
    unittest.main()
