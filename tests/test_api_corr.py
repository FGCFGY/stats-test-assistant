# -*- coding: utf-8 -*-
"""关系卡 API 测试：候选、方案、执行、结果、证据与面板拒绝。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions


class ApiCorrTest(unittest.TestCase):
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
        self.client.post(f"/api/sessions/{session_id}/intent", json={"intent": "relation"})
        return session_id

    def test_variables_returns_pair_candidates(self) -> None:
        session_id = self._session()
        data = self.client.get(f"/api/sessions/{session_id}/variables").json()["data"]

        self.assertEqual(data["intent"], "relation")
        self.assertEqual(data["x_candidates"], data["y_candidates"])
        names = [item["name"] for item in data["x_candidates"]]
        self.assertIn("tenure_months", names)
        self.assertNotIn("channel", names)
        self.assertNotEqual(data["default_x"], data["default_y"])

    def test_prepare_returns_method_and_sample(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "lesson_count_30d", "y": "tenure_months"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertIsNone(data["block_reason"])
        self.assertIn(data["method"]["method"], {"pearson", "spearman"})
        self.assertTrue(data["method"]["why"])
        self.assertEqual(data["sample"]["n_total"], 6000)
        self.assertGreater(data["sample"]["n_pairs"], 0)
        self.assertTrue(data["preconditions"])

    def test_prepare_rejects_unknown_variable(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "tenure_months", "y": "channel"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SELECTION")

    def test_prepare_same_column_is_blocked(self) -> None:
        session_id = self._session()
        response = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "tenure_months", "y": "tenure_months"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertIsNone(data["method"])
        self.assertIn("同一列", data["block_reason"])

    def test_prepare_llm_requires_key(self) -> None:
        session_id = self._session()
        with patch("api.routes_analysis.is_configured", return_value=False):
            response = self.client.post(
                f"/api/sessions/{session_id}/prepare",
                json={"x": "tenure_months", "y": "lesson_count_30d", "use_llm": True},
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "LLM_NOT_CONFIGURED")

    def test_prepare_llm_falls_back_when_model_unavailable(self) -> None:
        from stat_agent import llm_client

        session_id = self._session()
        with patch("api.routes_analysis.is_configured", return_value=True), patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat",
            side_effect=llm_client.LLMError("offline"),
        ):
            response = self.client.post(
                f"/api/sessions/{session_id}/prepare",
                json={"x": "tenure_months", "y": "lesson_count_30d", "use_llm": True},
            )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["method"]["source"], "rule")
        self.assertIn("AI 不可用", data["method"]["why"])

    def test_run_result_and_evidence(self) -> None:
        session_id = self._session()
        self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "lesson_count_30d", "y": "tenure_months"},
        )
        response = self.client.post(
            f"/api/sessions/{session_id}/run",
            json={
                "user_choices": {
                    "warnings_acknowledged": True,
                    "acknowledged_warnings": ["pre_skew"],
                }
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["status"], "verified")
        self.assertEqual(data["card_id"], "corr_two_vars")
        self.assertTrue(data["user_choices"]["warnings_acknowledged"])
        self.assertEqual(
            data["user_choices"]["acknowledged_warnings"], ["pre_skew"]
        )
        self.assertEqual(data["analysis_context"]["target"], "renewed")
        self.assertEqual(data["analysis_context"]["positive_class"], 1)
        self.assertIn("blocks", data)
        self.assertTrue(all(item["passed"] for item in data["invariants"]))
        self.assertTrue(data["evidence"]["available"])
        self.assertTrue(data["history"]["saved"], data["history"]["error"])

        stored = self.client.get(f"/api/sessions/{session_id}/result").json()["data"]
        self.assertEqual(stored["status"], "verified")

        report = self.client.get(f"/api/sessions/{session_id}/evidence/report")
        self.assertEqual(report.status_code, 200)
        self.assertIn("两变量相关", report.text)
        self.assertIn("不变量自检", report.text)
        self.assertIn("解释来源", report.text)

        evidence_files = list(Path(self._tmp.name).rglob("evidence.json"))
        self.assertEqual(len(evidence_files), 1)
        payload = json.loads(evidence_files[0].read_text(encoding="utf-8"))
        for key in (
            "analysis_context",
            "analysis_sample",
            "scatter",
            "explanation",
            "user_choices",
            "seed",
            "code_version",
            "timestamp",
        ):
            self.assertIn(key, payload)
        self.assertEqual(
            payload["analysis_sample"]["n_pairs"],
            data["sample_flow"]["n_pairs"],
        )
        self.assertEqual(
            len(payload["scatter"]["x"]), payload["scatter"]["n_points"]
        )
        self.assertEqual(
            len(payload["scatter"]["y"]), payload["scatter"]["n_points"]
        )
        self.assertIn("sentinel_config", payload["analysis_context"])
        self.assertIn("source", payload["explanation"])

        prepared = self.client.get(f"/api/sessions/{session_id}/prepared")
        self.assertEqual(prepared.status_code, 200)

    def test_pair_returns_sampled_points(self) -> None:
        session_id = self._session()
        data = self.client.get(
            f"/api/sessions/{session_id}/pair",
            params={"x": "lesson_count_30d", "y": "tenure_months"},
        ).json()["data"]

        self.assertEqual(data["n_pairs"], 6000)
        self.assertTrue(data["sampled"])
        self.assertEqual(data["n_points"], 800)
        self.assertEqual(len(data["points"]), 800)

        small = self.client.get(
            f"/api/sessions/{session_id}/pair",
            params={"x": "lesson_count_30d", "y": "tenure_months", "limit": 100},
        ).json()["data"]
        self.assertEqual(small["n_points"], 100)

    def test_pair_rejects_same_or_invalid_column(self) -> None:
        session_id = self._session()
        same = self.client.get(
            f"/api/sessions/{session_id}/pair",
            params={"x": "tenure_months", "y": "tenure_months"},
        )
        self.assertEqual(same.status_code, 400)

        invalid = self.client.get(
            f"/api/sessions/{session_id}/pair",
            params={"x": "tenure_months", "y": "channel"},
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.json()["error"]["code"], "TYPE_UNSUPPORTED")

    def test_panel_requires_prepared(self) -> None:
        session_id = self._session()
        response = self.client.post(f"/api/sessions/{session_id}/panel", json={})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "PREPARED_REQUIRED")

    def test_relation_panel_returns_alpha_matrix(self) -> None:
        session_id = self._session()
        self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "lesson_count_30d", "y": "tenure_months"},
        )
        response = self.client.post(f"/api/sessions/{session_id}/panel", json={})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]

        self.assertEqual(data["alpha_grid"], [0.01, 0.05, 0.1, 0.15, 0.2])
        self.assertEqual(
            [row["method"] for row in data["rows"]],
            ["pearson", "spearman", "permutation_corr"],
        )
        self.assertEqual(data["caliber"]["x_outlier"], "keep")
        self.assertEqual(data["caliber"]["n_panel"], data["n_main"])
        for row in data["rows"]:
            self.assertEqual(
                set(row["decision"]), {"0.01", "0.05", "0.10", "0.15", "0.20"}
            )
            self.assertIn("h0", row)
        for row in data["rows"][:2]:
            self.assertEqual(len(row["null_curve"]["x"]), len(row["null_curve"]["y"]))
            self.assertGreater(len(row["null_curve"]["x"]), 50)
            self.assertEqual(len(row["t_crit"]), 20)
            self.assertTrue(
                {"0.01", "0.05", "0.10", "0.15", "0.20"} <= set(row["t_crit"])
            )
            self.assertGreater(row["t_crit"]["0.05"], row["t_crit"]["0.10"])
        permutation = data["rows"][2]
        self.assertEqual(permutation["null_kind"], "simulated")
        self.assertTrue(permutation["null_values"])
        self.assertEqual(permutation["t_crit"], {})
        self.assertIn(data["current_method"], {"pearson", "spearman"})
        self.assertIn("不进正式证据包", data["note"])

    def test_relation_panel_applies_outlier_caliber(self) -> None:
        session_id = self._session()
        self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "lesson_count_30d", "y": "satisfaction_score"},
        )
        response = self.client.post(
            f"/api/sessions/{session_id}/panel",
            json={"x_outlier": "iqr", "y_outlier": "keep"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(data["caliber"]["x_outlier"], "iqr")
        self.assertLessEqual(data["caliber"]["n_panel"], data["n_main"])
        self.assertGreaterEqual(data["caliber"]["dropped_total"], 0)

        invalid = self.client.post(
            f"/api/sessions/{session_id}/panel",
            json={"x_outlier": "nope"},
        )
        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(invalid.json()["error"]["code"], "PANEL_CALIBER_INVALID")

    def test_prepare_applies_sentinel_codes(self) -> None:
        demo = self.client.post("/api/sessions/demo").json()["data"]
        session_id = demo["session_id"]
        target = demo["context"]["target"]
        self.client.post(
            f"/api/sessions/{session_id}/intent", json={"intent": "relation"}
        )
        applied = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json={
                "target": target["column"],
                "positive": target["positive"],
                "sentinel_enabled": True,
                "sentinel_codes": [0],
            },
        )
        self.assertEqual(applied.status_code, 200, applied.text)

        prepared = self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "ticket_count_90d", "y": "tenure_months"},
        )
        self.assertEqual(prepared.status_code, 200, prepared.text)
        sample = prepared.json()["data"]["sample"]
        self.assertGreater(sample["excluded_pair_missing_sentinel"], 0)
        self.assertEqual(
            sample["excluded_pair_missing"],
            sample["excluded_pair_missing_native"]
            + sample["excluded_pair_missing_sentinel"],
        )

        pair = self.client.get(
            f"/api/sessions/{session_id}/pair",
            params={"x": "ticket_count_90d", "y": "tenure_months"},
        )
        self.assertEqual(pair.status_code, 200, pair.text)
        pair_data = pair.json()["data"]
        self.assertEqual(pair_data["n_pairs"], sample["n_pairs"])
        self.assertEqual(
            pair_data["excluded_pair_missing_sentinel"],
            sample["excluded_pair_missing_sentinel"],
        )

    def test_a_change_clears_corr_downstream(self) -> None:
        session_id = self._session()
        self.client.post(
            f"/api/sessions/{session_id}/prepare",
            json={"x": "lesson_count_30d", "y": "tenure_months"},
        )
        self.client.post(f"/api/sessions/{session_id}/run", json={})

        applied = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json={"target": "renewed", "positive": 1, "dedup_mode": "drop"},
        )
        self.assertEqual(applied.status_code, 200, applied.text)
        self.assertTrue(applied.json()["data"]["a_changed"])
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/result").status_code, 404
        )
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/prepared").status_code, 404
        )


if __name__ == "__main__":
    unittest.main()
