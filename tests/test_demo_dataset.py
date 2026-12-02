# -*- coding: utf-8 -*-
"""模拟示例数据的数据契约与校准目标带。

锁住 `人工测试数据/build_renewal_demo.py` 的产物：结构、类型、缺失分布，
以及四个演示轴的关键 p 值是否仍在目标带内。数据重生成后必须仍然通过。
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stat_agent import stats as engine_stats
from stat_agent.data_layer import infer_type
from stat_agent.panel import PanelCaliber, _apply_caliber

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "人工测试数据" / "renewal_demo_6000.csv"
TARGET = "renewed"


def _p(frame: pd.DataFrame, variable: str, missing: str = "remove", outlier: str = "keep") -> float:
    a, b, _ = _apply_caliber(frame, TARGET, variable, 1, 0, PanelCaliber(missing=missing, outlier=outlier))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    return float(engine_stats.welch_t(a, b)["p_value"])


class DemoDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = pd.read_csv(DEMO)

    def test_shape_and_target(self) -> None:
        self.assertEqual(self.frame.shape, (6000, 14))
        counts = self.frame[TARGET].value_counts().to_dict()
        self.assertEqual(counts, {0: 4760, 1: 1240})

    def test_types_match_contract(self) -> None:
        expected = {
            "learner_id": "id",
            TARGET: "binary",
            "lesson_count_30d": "count",
            "satisfaction_score": "continuous",
            "monthly_spend": "continuous",
            "tenure_months": "continuous",
            "ticket_count_90d": "count",
            "declared_income": "continuous",
            "channel": "categorical",
            "edu_level": "categorical",
            "auto_renew": "binary",
            "signup_date": "datetime",
            "record_source": "constant",
            "remark": "text",
        }
        for column, want in expected.items():
            self.assertEqual(infer_type(self.frame[column], column), want, column)

    def test_missing_only_in_satisfaction(self) -> None:
        missing = self.frame.isna().sum()
        missing = missing[missing > 0].to_dict()
        self.assertEqual(list(missing), ["satisfaction_score"])
        self.assertEqual(int(self.frame["satisfaction_score"].isna().sum()), 1610)

    def test_alpha_axis_band(self) -> None:
        p = _p(self.frame, "lesson_count_30d")
        self.assertGreater(p, 0.05)
        self.assertLess(p, 0.10)

    def test_missing_caliber_flip(self) -> None:
        p_remove = _p(self.frame, "satisfaction_score", "remove")
        p_median = _p(self.frame, "satisfaction_score", "median")
        self.assertLess(p_remove, 0.05)
        self.assertGreater(p_median, 0.15)

    def test_outlier_caliber_flip(self) -> None:
        p_keep = _p(self.frame, "monthly_spend", "remove", "keep")
        p_winsor = _p(self.frame, "monthly_spend", "remove", "winsorize")
        self.assertLess(p_keep, 0.05)
        self.assertGreater(p_winsor, 0.20)

    def test_sentinel_caliber_flip(self) -> None:
        raw = _p(self.frame, "declared_income")
        masked = self.frame.copy()
        masked["declared_income"] = masked["declared_income"].where(
            ~masked["declared_income"].isin([98, 99])
        )
        clean = _p(masked, "declared_income")
        self.assertLess(raw, 0.02)
        self.assertGreater(clean, 0.30)

    def test_stable_controls(self) -> None:
        self.assertLess(_p(self.frame, "tenure_months"), 0.001)
        self.assertGreater(_p(self.frame, "ticket_count_90d"), 0.30)

    def test_duplicates_removed_by_dedup(self) -> None:
        deduped = self.frame.drop_duplicates()
        self.assertEqual(len(deduped), 5960)
        self.assertGreater(_p(deduped, "monthly_spend"), 0.05)


if __name__ == "__main__":
    unittest.main()
