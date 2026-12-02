# -*- coding: utf-8 -*-
"""相关三方法演示数据：变量名与方法对应，且能直接跑出预期方法。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions

PAIRS = (
    ("pearson_linear_x", "pearson_linear_y", "pearson"),
    ("spearman_monotonic_x", "spearman_monotonic_y", "spearman"),
    ("permutation_dependence_x", "permutation_dependence_y", "spearman"),
)


class CorrDemoDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = patch("api.routes_result.OUTPUT_ROOT", Path(self._tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _session(self) -> str:
        response = self.client.post(
            "/api/sessions/demo", params={"dataset": "corr_demo"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["dataset"]["id"], "corr_demo")
        self.assertEqual(data["context"]["file"]["name"], "corr_demo_3000.csv")
        session_id = data["session_id"]
        self.client.post(
            f"/api/sessions/{session_id}/intent", json={"intent": "relation"}
        )
        return session_id

    def test_candidates_include_method_named_columns(self) -> None:
        session_id = self._session()
        data = self.client.get(f"/api/sessions/{session_id}/variables").json()["data"]
        names = {item["name"] for item in data["x_candidates"]}
        for x, y, _ in PAIRS:
            self.assertIn(x, names)
            self.assertIn(y, names)

    def test_each_pair_runs_with_expected_method(self) -> None:
        for x, y, expected in PAIRS:
            session_id = self._session()
            prepared = self.client.post(
                f"/api/sessions/{session_id}/prepare",
                json={"x": x, "y": y},
            )
            self.assertEqual(prepared.status_code, 200, prepared.text)
            data = prepared.json()["data"]
            self.assertEqual(data["method"]["method"], expected, (x, data["method"]))
            self.assertEqual(data["sample"]["n_pairs"], 3000)

            run = self.client.post(f"/api/sessions/{session_id}/run", json={})
            self.assertEqual(run.status_code, 200, run.text)
            result = run.json()["data"]
            self.assertEqual(result["status"], "verified")
            self.assertLess(result["test"]["p_value"], 0.05)

    def test_permutation_pair_can_be_selected_manually(self) -> None:
        session_id = self._session()
        x, y = "permutation_dependence_x", "permutation_dependence_y"
        prepared = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": x, "y": y, "method": "permutation_corr"},
        )
        self.assertEqual(prepared.status_code, 200, prepared.text)
        data = prepared.json()["data"]
        self.assertEqual(data["method"]["method"], "permutation_corr")
        run = self.client.post(f"/api/sessions/{session_id}/run", json={})
        self.assertEqual(run.status_code, 200, run.text)
        result = run.json()["data"]
        self.assertEqual(result["status"], "verified")
        self.assertLess(result["test"]["p_value"], 0.05)


if __name__ == "__main__":
    unittest.main()
