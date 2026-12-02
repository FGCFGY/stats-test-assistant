# -*- coding: utf-8 -*-
"""服务边界测试：请求进、结果与可序列化摘要出。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stat_agent.data_layer import build_context, load_csv
from stat_agent.models import SentinelConfig
from stat_agent.panel import PanelCaliber
from stat_agent.service import (
    AnalysisRequest,
    prepare_analysis,
    response_to_json,
    run_analysis,
    run_panel,
)


class AnalysisServiceTest(unittest.TestCase):
    def _request(
        self, tmp: str, values: list, income: list | None = None
    ) -> AnalysisRequest:
        frame = pd.DataFrame({
            "target": values,
            "income": (
                np.arange(len(values), dtype=float) if income is None else income
            ),
        })
        path = Path(tmp) / "service.csv"
        frame.to_csv(path, index=False)
        loaded, _ = load_csv(path)
        config = SentinelConfig(enabled=False)
        context = build_context(loaded, path, "target", 1, config)
        return AnalysisRequest(
            df=loaded,
            context=context,
            target="target",
            group="target",
            variable="income",
            sentinel_config=config,
            bootstrap=200,
        )

    def test_run_returns_serializable_response_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self._request(tmp, [0] * 20 + [1] * 20)
            prepared = prepare_analysis(request)
            self.assertIsNone(prepared.block_reason)

            out_dir = Path(tmp) / "evidence"
            response = run_analysis(request, prepared=prepared, evidence_dir=out_dir)

            self.assertEqual(response.result.status, "verified")
            self.assertIsNotNone(response.fragility)
            self.assertEqual(set(response.evidence_paths), {"evidence", "report", "data_profile"})
            for path in response.evidence_paths.values():
                self.assertTrue(path.exists())

            summary = response.to_dict()
            self.assertEqual(summary["method"], prepared.method.method)
            self.assertEqual(summary["n_analysis"], 40)
            self.assertTrue(summary["invariants_passed"])
            json.dumps(summary, ensure_ascii=False)
            self.assertIn('"status": "verified"', response_to_json(response))

    def test_run_without_evidence_dir_keeps_paths_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self._request(tmp, [0] * 20 + [1] * 20)
            response = run_analysis(request, evidence_dir=None)
            self.assertEqual(response.evidence_paths, {})
            self.assertEqual(response.to_dict()["evidence_paths"], {})

    def test_blocked_request_returns_blocked_result_without_fragility(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self._request(tmp, [0, 0, 1, 1] + [None] * 6)
            response = run_analysis(request)

            self.assertEqual(response.result.status, "blocked")
            self.assertIsNone(response.fragility)
            summary = response.to_dict()
            self.assertEqual(summary["status"], "blocked")
            self.assertIsNone(summary["fragility"])
            json.dumps(summary, ensure_ascii=False)

    def test_run_panel_default_matches_formal_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self._request(tmp, [0] * 20 + [1] * 20)
            prepared = prepare_analysis(request)
            response = run_panel(request, prepared)

            self.assertIsNotNone(response.sample)
            self.assertTrue(response.sample.is_default)
            self.assertEqual(response.sample.n_after, 40)
            self.assertEqual(len(response.run.methods), 3)
            self.assertEqual(response.run.main_method_id, prepared.method.method)

            summary = response.to_dict()
            self.assertEqual(summary["sample"]["caliber"]["source"], "formal_default")
            json.dumps(summary, ensure_ascii=False)

    def test_run_panel_non_default_caliber_recomputes_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            values = [0] * 20 + [1] * 20
            income = [float(i) for i in range(36)] + [None] * 4
            request = self._request(tmp, values, income)
            prepared = prepare_analysis(request)

            default = run_panel(request, prepared)
            changed = run_panel(
                request, prepared, caliber=PanelCaliber(missing="mean")
            )

            self.assertEqual(default.sample.n_after, 36)
            self.assertEqual(changed.sample.n_after, 40)
            self.assertEqual(changed.sample.imputed, 4)
            self.assertFalse(changed.sample.is_default)
            self.assertEqual(changed.sample.caliber["source"], "panel")
            self.assertNotEqual(
                default.sample.panel_sample_id, changed.sample.panel_sample_id
            )
            self.assertEqual(len(changed.run.methods), 3)
            json.dumps(changed.to_dict(), ensure_ascii=False)

    def test_run_panel_blocked_prepared_returns_blocked_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = self._request(tmp, [0, 0, 1, 1] + [None] * 6)
            prepared = prepare_analysis(request)
            response = run_panel(request, prepared)

            self.assertIsNone(response.sample)
            self.assertEqual(response.run.status, "blocked")
            json.dumps(response.to_dict(), ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
