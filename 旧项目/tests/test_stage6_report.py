# -*- coding: utf-8 -*-
"""阶段 6 · 报告、agent4 解读与冻结。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from eda_agent import stage6_explain, stage6_facts, stage6_freeze, stage6_report, stage6_transform


def _build_session() -> Path:
    rng = np.random.default_rng(11)
    n = 120
    df = pd.DataFrame({
        "target": rng.integers(0, 2, n),
        "overdue": np.where(
            rng.random(n) < 0.2,
            rng.choice([96, 98], n),
            rng.integers(0, 4, n),
        ),
        "income": rng.normal(5000, 1000, n),
        "category_col": rng.choice(["A", "B", "C"], n),
    })
    session = Path(tempfile.mkdtemp())
    df.to_csv(session / "v1.csv", index=False, encoding="utf-8-sig")
    plan = {
        "target": "target",
        "index_columns": [],
        "mapping": [
            {"列名": "overdue", "变量族": "逾期类", "值类型": "计数", "0 是否合法": "是"},
            {"列名": "income", "变量族": "负债收入类", "值类型": "金额", "0 是否合法": "否"},
            {"列名": "category_col", "变量族": "人口属性类", "值类型": "类别", "合法类别": "A,B,C"},
        ],
    }
    (session / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    stage6_facts.build_facts(session)
    stage6_facts.confirm_types(session, {})
    stage6_transform.generate_v2(session, ["overdue"], overwrite=True)
    return session


class Stage6ReportTests(unittest.TestCase):
    def setUp(self):
        self.session = _build_session()
        self.frozen_root = self.session / "frozen"
        self.patcher = patch("eda_agent.stage6_freeze.FROZEN_ROOT", self.frozen_root)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def test_report(self):
        result = stage6_report.build_report(self.session)
        text = result["path"].read_text(encoding="utf-8")
        self.assertIn("阶段 6", text)
        self.assertIn("连续变量", text)
        self.assertIn("非连续变量", text)
        self.assertIn("可复现信息", text)
        self.assertIn("未做项", text)

    def test_explain_fallback(self):
        with patch("eda_agent.llm_client.is_configured", return_value=False):
            result = stage6_explain.run_agent4(self.session)
        self.assertEqual(result["source"], "program_fallback")
        self.assertTrue((self.session / "stage6" / "explanation.md").exists())
        self.assertIn("做了什么", result["text"])

    def test_freeze_and_reuse(self):
        stage6_report.build_report(self.session)
        with patch("eda_agent.llm_client.is_configured", return_value=False):
            stage6_explain.run_agent4(self.session)

        result = stage6_freeze.freeze(self.session)
        target = result["path"]
        meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "active")
        self.assertIn("facts.json", meta["files"])
        self.assertIn("report.md", meta["files"])

        again = stage6_freeze.freeze(self.session)
        self.assertTrue(again["reused"])

    def test_regenerate_creates_v2(self):
        stage6_report.build_report(self.session)
        with patch("eda_agent.llm_client.is_configured", return_value=False):
            stage6_explain.run_agent4(self.session)

        first = stage6_freeze.freeze(self.session)
        superseded = stage6_freeze.regenerate(self.session)
        self.assertEqual(len(superseded), 1)
        meta = json.loads((first["path"] / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "superseded")

        second = stage6_freeze.freeze(self.session)
        self.assertFalse(second["reused"])
        self.assertEqual(second["version"], "v2")


if __name__ == "__main__":
    unittest.main()
