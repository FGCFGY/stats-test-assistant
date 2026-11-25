# -*- coding: utf-8 -*-
"""阶段 6 · M6-1 类型标签与概括、伪值候选、下限登记。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from eda_agent import stage6_charts, stage6_facts


def _build_session() -> Path:
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame({
        "target": rng.integers(0, 2, n),
        "customer_id": [f"C{index}" for index in range(n)],
        "age": rng.integers(20, 60, n),
        "income": rng.normal(5000, 1000, n),
        "count_col": rng.poisson(3, n),
        "category_col": rng.choice(["A", "B", "C"], n),
        "binary_col": rng.integers(0, 2, n),
        "constant_col": 1,
        "all_missing": np.nan,
        "suspected_id": range(n),
        "overdue": np.where(
            rng.random(n) < 0.2,
            rng.choice([96, 98], n),
            rng.integers(0, 4, n),
        ),
        "lower_pile": np.where(rng.random(n) < 0.3, 0, rng.integers(100, 200, n)),
    })
    session = Path(tempfile.mkdtemp())
    df.to_csv(session / "v1.csv", index=False, encoding="utf-8-sig")
    mapping = [
        {"列名": "age", "变量族": "人口属性类", "值类型": "年龄", "合法下限": "18", "0 是否合法": "否"},
        {"列名": "income", "变量族": "负债收入类", "值类型": "金额", "合法下限": "0", "0 是否合法": "否"},
        {"列名": "count_col", "变量族": "账户数量类", "值类型": "计数", "0 是否合法": "是"},
        {"列名": "category_col", "变量族": "人口属性类", "值类型": "类别", "合法类别": "A,B,C"},
        {"列名": "binary_col", "变量族": "人口属性类", "值类型": "类别", "合法类别": "0,1"},
        {"列名": "constant_col", "变量族": "其他", "值类型": "不确定"},
        {"列名": "all_missing", "变量族": "其他", "值类型": "不确定"},
        {"列名": "suspected_id", "变量族": "其他", "值类型": "计数"},
        {"列名": "overdue", "变量族": "逾期类", "值类型": "计数", "0 是否合法": "是"},
        {"列名": "lower_pile", "变量族": "负债收入类", "值类型": "金额", "0 是否合法": "否"},
        {"列名": "customer_id", "变量族": "忽略", "值类型": "类别"},
    ]
    plan = {
        "target": "target",
        "index_columns": ["customer_id"],
        "mapping": mapping,
    }
    (session / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return session


class Stage6FactsTests(unittest.TestCase):
    def setUp(self):
        self.session = _build_session()
        self.facts = stage6_facts.build_facts(self.session)
        self.by = {item["column"]: item for item in self.facts["columns"]}

    def test_type_detection(self):
        self.assertEqual(self.by["income"]["type"], "continuous")
        self.assertEqual(self.by["count_col"]["type"], "count")
        self.assertEqual(self.by["category_col"]["type"], "categorical")
        self.assertEqual(self.by["binary_col"]["type"], "binary")
        self.assertEqual(self.by["constant_col"]["type"], "constant")
        self.assertEqual(self.by["all_missing"]["type"], "all_missing")
        self.assertEqual(self.by["suspected_id"]["type"], "suspected_id")
        self.assertNotIn("target", self.by)
        self.assertNotIn("customer_id", self.by)

    def test_continuous_summary(self):
        summary = self.by["income"]["summary"]
        self.assertIn("skew", summary)
        self.assertIn("outlier_method", summary)
        self.assertGreater(summary["n"], 0)

    def test_discrete_summary(self):
        summary = self.by["category_col"]["summary"]
        self.assertEqual(summary["nunique"], 3)
        self.assertTrue(summary["top_values"])
        self.assertTrue(summary["low_frequency"])

    def test_sentinel_candidates_high(self):
        candidates = self.by["overdue"]["pseudo_candidates"]
        sentinel = [item for item in candidates if item["value"] in ("96", "98")]
        self.assertTrue(sentinel)
        self.assertTrue(any(item["confidence"] == "high" for item in sentinel))
        self.assertTrue(any(item["allowed_to_transform"] for item in sentinel))

    def test_lower_pile_hit_and_not_transformable(self):
        lower = self.by["lower_pile"]["lower_pile"]
        self.assertTrue(lower["hit"])
        matched = [
            item for item in self.by["lower_pile"]["pseudo_candidates"]
            if item["value"] == "0" or item["value"] == "0.0"
        ]
        if matched:
            self.assertEqual(matched[0]["kind"], "lower_pile")
            self.assertFalse(matched[0]["allowed_to_transform"])

    def test_confirm_types(self):
        facts = stage6_facts.confirm_types(self.session, {"income": "count"})
        by = {item["column"]: item for item in facts["columns"]}
        self.assertTrue(facts["type_confirmed"])
        self.assertEqual(by["income"]["type"], "count")
        self.assertEqual(by["income"]["decided_by"], "user")

    def test_charts_render(self):
        rules = stage6_facts.load_rules()
        charts = stage6_charts.render_all(self.session, self.facts, rules)
        self.assertIsNotNone(charts["continuous"])
        self.assertIsNotNone(charts["discrete"])
        self.assertTrue(Path(charts["continuous"]["path"]).exists())
        self.assertTrue(Path(charts["discrete"]["path"]).exists())


ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "output" / "sessions" / "20261123-100009"


class Stage6AppTests(unittest.TestCase):
    def test_app_stage6_page(self):
        facts = stage6_facts.confirm_types(SESSION, {})
        stage6_charts.render_all(SESSION, facts, stage6_facts.load_rules())

        at = AppTest.from_file(str(ROOT / "eda_agent" / "app.py"), default_timeout=60)
        at.session_state["phase"] = "stage1_4"
        at.session_state["session_dir"] = SESSION
        at.session_state["file_name"] = "cs-training.csv"
        at.session_state["df"] = None
        at.session_state["stage_nav"] = {"current": "6", "view_mode": "edit", "completed": {}}
        at.session_state["stage_state"] = {
            "completed": True,
            "train": None,
            "cleaned": None,
            "target": "SeriousDlqin2yrs",
            "precision": "严格",
            "index_columns": [],
            "facts": None,
        }
        at.session_state["plan_meta"] = {
            "stages": [1, 3, 4, 5, 6, 7, 8, 9],
            "target": "SeriousDlqin2yrs",
        }
        at.session_state["sidebar_view"] = "workbench"
        at.run()
        self.assertEqual(len(at.exception), 0, [item.value for item in at.exception])
        self.assertTrue(len(at.radio) >= 1)


if __name__ == "__main__":
    unittest.main()
