# -*- coding: utf-8 -*-
"""API 结果层测试：run、result、panel、evidence 与 blocked 边界。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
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


class ApiResultTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = patch("api.routes_result.OUTPUT_ROOT", Path(self._tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _demo_session(self) -> str:
        response = self.client.post("/api/sessions/demo")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]["session_id"]

    def _prepare_demo(self, variable: str = "monthly_spend") -> str:
        session_id = self._demo_session()
        self.client.post(f"/api/sessions/{session_id}/intent", json={"intent": "compare"})
        response = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"group": "renewed", "variable": variable},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return session_id

    def _blocked_session(self) -> str:
        response = self.client.post(
            "/api/sessions/upload",
            files={"file": ("blocked.csv", BLOCK_CSV.encode("utf-8"), "text/csv")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        session_id = response.json()["data"]["session_id"]
        self.client.post(f"/api/sessions/{session_id}/intent", json={"intent": "compare"})
        prepared = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"group": "grp", "variable": "x"},
        )
        self.assertEqual(prepared.status_code, 200, prepared.text)
        self.assertIsNotNone(prepared.json()["data"]["block_reason"])
        return session_id

    def test_run_requires_prepared(self) -> None:
        session_id = self._demo_session()
        response = self.client.post(f"/api/sessions/{session_id}/run", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "PREPARED_REQUIRED")

    def test_run_verified_returns_result_and_evidence(self) -> None:
        session_id = self._prepare_demo()
        response = self.client.post(f"/api/sessions/{session_id}/run", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["status"], "verified")
        self.assertEqual(data["run_status"], "verified")
        self.assertIn(data["method"]["method"], {"welch_t", "permutation_mean"})
        self.assertIsNotNone(data["test"]["p_value"])
        self.assertTrue(data["invariants"])
        self.assertTrue(all(item["passed"] for item in data["invariants"]))
        self.assertEqual(data["evidence"]["available"], True)
        self.assertEqual(
            data["evidence"]["files"], ["data_profile", "evidence", "report"]
        )
        self.assertIsNotNone(data["fragility"])
        self.assertTrue(data["history"]["saved"], data["history"]["error"])

        stored = self.client.get(f"/api/sessions/{session_id}/result")
        self.assertEqual(stored.status_code, 200, stored.text)
        self.assertEqual(stored.json()["data"]["status"], "verified")

        report = self.client.get(f"/api/sessions/{session_id}/evidence/report")
        self.assertEqual(report.status_code, 200)
        self.assertIn("text/markdown", report.headers["content-type"])
        self.assertIn("#", report.text)

        missing = self.client.get(f"/api/sessions/{session_id}/evidence/unknown")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "EVIDENCE_NOT_AVAILABLE")

    def test_blocked_run_has_no_numbers_or_evidence(self) -> None:
        session_id = self._blocked_session()
        response = self.client.post(f"/api/sessions/{session_id}/run", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertIsNone(data["status"])
        self.assertEqual(data["run_status"], "blocked")
        self.assertIn("目标缺失", data["block_reason"])
        self.assertEqual(data["evidence"]["available"], False)
        self.assertNotIn("test", data)

        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/result").status_code, 404
        )
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/evidence/report").status_code,
            404,
        )

    def test_panel_options_and_default_run(self) -> None:
        session_id = self._prepare_demo()

        options = self.client.get(f"/api/sessions/{session_id}/panel/options")
        self.assertEqual(options.status_code, 200, options.text)
        option_data = options.json()["data"]
        self.assertTrue(option_data["missing"])
        self.assertTrue(option_data["outlier"])
        self.assertEqual(option_data["default"]["missing"], "remove")
        self.assertEqual(option_data["default"]["outlier"], "keep")

        response = self.client.post(f"/api/sessions/{session_id}/panel", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(len(data["run"]["methods"]), 3)
        self.assertGreater(data["sample"]["n_after"], 0)
        self.assertIsNotNone(data["run"]["main_method_id"])
        self.assertTrue(
            any(method["null_values"] for method in data["run"]["methods"])
        )
        methods = {method["method_id"]: method for method in data["run"]["methods"]}
        for method in data["run"]["methods"]:
            crit = method["crit"]
            self.assertEqual(len(crit), 20)
            self.assertIn("0.05", crit)
            self.assertLess(crit["0.05"]["low"], crit["0.05"]["high"])
        for method_id in ("welch_t", "student_t"):
            curve = methods[method_id]["null_curve"]
            self.assertIsNotNone(curve)
            self.assertEqual(len(curve["x"]), len(curve["y"]))
            self.assertGreater(len(curve["x"]), 50)
            peak = max(range(len(curve["y"])), key=lambda index: curve["y"][index])
            span = max(curve["x"]) - min(curve["x"])
            self.assertLess(abs(curve["x"][peak]), span * 0.1)
            self.assertIsNone(methods[method_id]["null_values"])
        self.assertIsNone(methods["permutation_mean"]["null_curve"])
        self.assertTrue(methods["permutation_mean"]["null_values"])
        self.assertEqual(len(data["flip_matrix"]["alpha_grid"]), len(data["flip_matrix"]["rows"][0]["decisions"]))
        self.assertEqual(len(data["flip_matrix"]["rows"]), 3)
        self.assertEqual(data["options"]["default"]["missing"], "remove")

        invalid = self.client.post(
            f"/api/sessions/{session_id}/panel", json={"missing": "nope"}
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.json()["error"]["code"], "PANEL_CALIBER_INVALID")

        evaluation = self.client.post(
            f"/api/sessions/{session_id}/panel/evaluate", json={"alpha": 0.05}
        )
        self.assertEqual(evaluation.status_code, 200, evaluation.text)
        evaluated = evaluation.json()["data"]
        self.assertEqual(evaluated["alpha"], 0.05)
        self.assertEqual(len(evaluated["methods"]), 3)
        self.assertIn(evaluated["status"], {"stable", "fragile", "blocked"})
        self.assertGreaterEqual(
            evaluated["reject_count"] + evaluated["not_reject_count"], 1
        )
        self.assertIn(
            evaluated["methods"][0]["decision"], {"reject", "not_reject", "unavailable"}
        )

        bad_alpha = self.client.post(
            f"/api/sessions/{session_id}/panel/evaluate", json={"alpha": 1.5}
        )
        self.assertEqual(bad_alpha.status_code, 400)
        self.assertEqual(bad_alpha.json()["error"]["code"], "ALPHA_INVALID")

    def test_panel_evaluate_requires_panel(self) -> None:
        session_id = self._prepare_demo()
        response = self.client.post(
            f"/api/sessions/{session_id}/panel/evaluate", json={"alpha": 0.05}
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "PANEL_REQUIRED")

    def test_panel_unavailable_when_blocked(self) -> None:
        session_id = self._blocked_session()
        response = self.client.post(f"/api/sessions/{session_id}/panel", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "PANEL_UNAVAILABLE")

    def test_evidence_write_failure_keeps_result(self) -> None:
        session_id = self._prepare_demo()
        with patch("api.routes_result.write_evidence", side_effect=OSError("磁盘只读")):
            response = self.client.post(f"/api/sessions/{session_id}/run", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["status"], "verified")
        self.assertIsNotNone(data["test"]["p_value"])
        self.assertEqual(data["evidence"]["available"], False)
        self.assertIn("证据写入失败", data["evidence"]["message"])

        stored = self.client.get(f"/api/sessions/{session_id}/result").json()["data"]
        self.assertEqual(stored["evidence"]["available"], False)
        self.assertIn("证据写入失败", stored["evidence"]["message"])
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/evidence/report").status_code, 404
        )

    def test_result_cleared_after_a_change(self) -> None:
        session_id = self._prepare_demo()
        self.assertEqual(
            self.client.post(f"/api/sessions/{session_id}/run", json={}).status_code, 200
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
        missing = self.client.get(f"/api/sessions/{session_id}/result")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "RESULT_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
