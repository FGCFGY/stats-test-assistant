# -*- coding: utf-8 -*-
"""阶段 6 · M6-7 伪值转换、旗帜列与 v2。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from eda_agent import stage6_facts, stage6_transform


def _build_session() -> Path:
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "target": rng.integers(0, 2, n),
        "overdue": np.where(
            rng.random(n) < 0.2,
            rng.choice([96, 98], n),
            rng.integers(0, 4, n),
        ),
        "income": rng.normal(5000, 1000, n),
    })
    session = Path(tempfile.mkdtemp())
    df.to_csv(session / "v1.csv", index=False, encoding="utf-8-sig")
    plan = {
        "target": "target",
        "index_columns": [],
        "mapping": [
            {"列名": "overdue", "变量族": "逾期类", "值类型": "计数", "0 是否合法": "是"},
            {"列名": "income", "变量族": "负债收入类", "值类型": "金额", "0 是否合法": "否"},
        ],
    }
    (session / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    stage6_facts.build_facts(session)
    stage6_facts.confirm_types(session, {})
    return session


class Stage6TransformTests(unittest.TestCase):
    def setUp(self):
        self.session = _build_session()
        self.v1 = pd.read_csv(self.session / "v1.csv")

    def test_generate_v2_with_high_column(self):
        result = stage6_transform.generate_v2(self.session, ["overdue"])
        v2 = pd.read_csv(self.session / "v2.csv")
        self.assertEqual(len(v2), len(self.v1))
        self.assertIn("g_v_overdue", v2.columns)
        record = result["records"][0]
        self.assertGreater(record["rows"], 0)
        self.assertEqual(int(v2["g_v_overdue"].sum()), record["rows"])
        self.assertEqual(int(v2["overdue"].isna().sum()), record["rows"])

        original = pd.read_csv(self.session / "v1.csv")
        self.assertEqual(int(original["overdue"].isna().sum()), 0)

        missing = json.loads((self.session / "stage6" / "missing_list_v2.json").read_text(encoding="utf-8"))
        overdue = next(item for item in missing["columns"] if item["column"] == "overdue")
        self.assertEqual(overdue["pseudo_missing"], record["rows"])

        versions = json.loads((self.session / "versions.json").read_text(encoding="utf-8"))
        self.assertTrue(any(item.get("version") == "v2" for item in versions))

    def test_generate_v2_without_selection(self):
        result = stage6_transform.generate_v2(self.session, [])
        self.assertEqual(result["records"], [])
        v2 = pd.read_csv(self.session / "v2.csv")
        self.assertEqual(len(v2), len(self.v1))
        self.assertFalse(any(str(column).startswith("g_v_") for column in v2.columns))

    def test_medium_or_low_not_transformed(self):
        result = stage6_transform.generate_v2(self.session, ["income"])
        self.assertEqual(result["records"], [])

    def test_preview(self):
        rows = stage6_transform.preview(self.session, ["overdue"])
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]["影响行数"], 0)

    def test_no_overwrite(self):
        stage6_transform.generate_v2(self.session, [])
        with self.assertRaises(FileExistsError):
            stage6_transform.generate_v2(self.session, [])

    def test_rollback(self):
        stage6_transform.generate_v2(self.session, ["overdue"])
        stage6_transform.rollback_v2(self.session)
        self.assertFalse((self.session / "v2.csv").exists())
        self.assertTrue((self.session / "v1.csv").exists())
        versions = json.loads((self.session / "versions.json").read_text(encoding="utf-8"))
        self.assertFalse(any(item.get("version") == "v2" for item in versions))


if __name__ == "__main__":
    unittest.main()
