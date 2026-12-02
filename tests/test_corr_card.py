# -*- coding: utf-8 -*-
"""关系卡计算层测试：prepare 的方案与阻断、run 的 6 个结果块与不变量。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from stat_agent.cards.corr_two_vars.card import (
    CorrOptions,
    build_corr_panel,
    prepare_corr,
    run_corr,
)


def _context(x_type: str = "continuous", y_type: str = "continuous"):
    return SimpleNamespace(
        columns=[
            SimpleNamespace(name="x", inferred_type=x_type),
            SimpleNamespace(name="y", inferred_type=y_type),
        ]
    )


def _frame(x, y) -> pd.DataFrame:
    return pd.DataFrame({"x": x, "y": y})


def _clean_frame(n: int = 200, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 0.6 * x + rng.normal(size=n)
    return _frame(x, y)


class PrepareCorrTest(unittest.TestCase):
    def test_clean_data_prepares_pearson(self) -> None:
        prepared = prepare_corr(_clean_frame(), _context(), "x", "y")
        self.assertFalse(prepared.blocked)
        self.assertEqual(prepared.method.method, "pearson")
        self.assertEqual(prepared.method.source, "rule")
        self.assertEqual(len(prepared.x_values), prepared.facts.n_pairs)
        self.assertTrue(prepared.boundary)

    def test_same_column_blocks(self) -> None:
        prepared = prepare_corr(_clean_frame(), _context(), "x", "x")
        self.assertTrue(prepared.blocked)
        self.assertIn("同一列", prepared.block_reason)

    def test_invalid_type_blocks(self) -> None:
        prepared = prepare_corr(
            _clean_frame(), _context(x_type="categorical"), "x", "y"
        )
        self.assertTrue(prepared.blocked)
        self.assertIn("只开放连续与计数变量", prepared.block_reason)

    def test_skewed_data_prepares_spearman(self) -> None:
        rng = np.random.default_rng(22)
        x = np.exp(rng.normal(size=200))
        y = 0.5 * x + rng.normal(size=200)
        prepared = prepare_corr(_frame(x, y), _context(), "x", "y")
        self.assertEqual(prepared.method.method, "spearman")
        self.assertIn(prepared.method.source, {"rule"})

    def test_user_override_records_deviation(self) -> None:
        rng = np.random.default_rng(23)
        x = np.exp(rng.normal(size=200))
        y = 0.5 * x + rng.normal(size=200)
        prepared = prepare_corr(
            _frame(x, y), _context(), "x", "y", CorrOptions(method="pearson")
        )
        self.assertEqual(prepared.method.method, "pearson")
        self.assertEqual(prepared.method.source, "user")
        self.assertIn("改为", prepared.method.deviation_reason)

    def test_too_few_pairs_blocks(self) -> None:
        prepared = prepare_corr(_frame([1, 2], [3, 4]), _context(), "x", "y")
        self.assertTrue(prepared.blocked)
        self.assertIn("少于 3 对", prepared.block_reason)


class RunCorrTest(unittest.TestCase):
    def test_pearson_run_has_six_blocks(self) -> None:
        prepared = prepare_corr(_clean_frame(), _context(), "x", "y")
        run = run_corr(prepared)
        self.assertEqual(run.status, "verified")
        self.assertEqual(
            set(run.blocks), {"test", "estimate", "descriptive", "preconditions", "caliber", "boundary"}
        )
        self.assertTrue(all(item["passed"] for item in run.invariants))
        self.assertEqual(run.blocks["test"]["relation"], "线性")
        self.assertIn("ρ = 0", run.h0)
        self.assertEqual(run.blocks["estimate"]["direction"], "正相关")
        self.assertIn(run.blocks["estimate"]["strength"], {"弱", "中等", "强"})
        self.assertFalse(run.blocks["estimate"]["ci_crosses_zero"])
        self.assertIn("不跨 0", run.explanation["text"])
        ids = {item["id"] for item in run.invariants}
        self.assertTrue(
            {
                "inv_perfect_pos",
                "inv_perfect_neg",
                "inv_independent",
                "inv_monotonic_nonlinear",
                "inv_u_shape",
                "inv_small_n",
                "inv_constant",
                "inv_missing",
            }
            <= ids
        )
        self.assertEqual(run.explanation["source"], "template")
        self.assertTrue(run.explanation["text"])
        self.assertIn("pair_n", run.explanation["fact_refs"])
        self.assertEqual(run.user_choices, {})

    def test_spearman_run_reports_monotonic(self) -> None:
        rng = np.random.default_rng(24)
        x = np.exp(rng.normal(size=200))
        y = 0.5 * x + rng.normal(size=200)
        run = run_corr(prepare_corr(_frame(x, y), _context(), "x", "y"))
        self.assertEqual(run.method, "spearman")
        self.assertEqual(run.blocks["test"]["relation"], "单调")
        self.assertIn("ρ_s = 0", run.h0)

    def test_permutation_run_has_no_ci(self) -> None:
        prepared = prepare_corr(
            _clean_frame(), _context(), "x", "y",
            CorrOptions(method="permutation_corr"),
        )
        run = run_corr(prepared)
        self.assertEqual(run.method, "permutation_corr")
        self.assertIsNone(run.blocks["estimate"]["ci_low"])
        self.assertEqual(run.blocks["caliber"]["permutation_B"], 1000)
        self.assertEqual(run.blocks["test"]["relation"], "独立")

    def test_permutation_failure_falls_back_to_rule_method(self) -> None:
        prepared = prepare_corr(
            _clean_frame(), _context(), "x", "y",
            CorrOptions(method="permutation_corr"),
        )
        with patch(
            "stat_agent.cards.corr_two_vars.card.stats.permutation_corr",
            side_effect=ValueError("boom"),
        ):
            run = run_corr(prepared)
        self.assertEqual(run.method, "pearson")
        self.assertEqual(run.status, "verified")
        self.assertEqual(run.method_card["source"], "fallback")
        self.assertIn("置换不可用", run.method_card["deviation_reason"])
        self.assertIn("H0 不同", run.method_card["deviation_reason"])
        self.assertIn("置换不可用", run.blocks["test"]["fallback_note"])
        self.assertEqual(run.blocks["test"]["source"], "fallback")
        self.assertIsNone(run.blocks["caliber"]["permutation_B"])

    def test_permutation_p_missing_falls_back_to_rule_method(self) -> None:
        prepared = prepare_corr(
            _clean_frame(), _context(), "x", "y",
            CorrOptions(method="permutation_corr"),
        )
        with patch(
            "stat_agent.cards.corr_two_vars.card.stats.permutation_corr",
            return_value={"estimate": None, "p_value": None},
        ):
            run = run_corr(prepared)
        self.assertEqual(run.method, "pearson")
        self.assertIn("p 值不可用", run.method_card["deviation_reason"])

    def test_blocked_prepared_cannot_run(self) -> None:
        prepared = prepare_corr(_frame([1, 2], [3, 4]), _context(), "x", "y")
        with self.assertRaises(ValueError):
            run_corr(prepared)

    def test_descriptive_and_caliber_counts(self) -> None:
        df = _clean_frame()
        df.loc[0, "y"] = np.nan
        run = run_corr(prepare_corr(df, _context(), "x", "y"))
        self.assertEqual(run.sample_flow["excluded_pair_missing"], 1)
        self.assertEqual(run.blocks["descriptive"]["n_pairs"], 199)
        self.assertEqual(run.blocks["caliber"]["n_total"], 200)

    def test_perfect_correlation_marks_ci_degenerate(self) -> None:
        run = run_corr(
            prepare_corr(_frame([1, 2, 3, 4], [2, 4, 6, 8]), _context(), "x", "y")
        )
        estimate = run.blocks["estimate"]
        self.assertTrue(estimate["ci_degenerate"])
        self.assertIn("退化", estimate["ci_note"])

    def test_panel_marks_unavailable_when_p_missing(self) -> None:
        prepared = prepare_corr(
            _frame([1, 2, 3, 4], [5, 5, 5, 5]), _context(), "x", "y"
        )
        panel = build_corr_panel(prepared)
        for row in panel["rows"]:
            self.assertEqual(row["decision"]["0.05"], "unavailable")


class PanelPermutationBTest(unittest.TestCase):
    @staticmethod
    def _prepared(n: int):
        return SimpleNamespace(
            x_values=np.linspace(0.0, 1.0, n),
            y_values=np.linspace(0.0, 1.0, n) * 0.5 + 0.1,
            method=SimpleNamespace(method="pearson"),
        )

    def test_b_follows_panel_sample_size(self) -> None:
        fake = {"p_value": 0.5, "estimate": 0.1, "null_distribution": None}
        for n, expected in ((1000, 1000), (50001, 500)):
            with patch(
                "stat_agent.cards.corr_two_vars.card.stats.permutation_corr",
                return_value=fake,
            ) as mocked:
                panel = build_corr_panel(self._prepared(n))
            permutation = panel["rows"][2]
            self.assertEqual(permutation["B"], expected)
            self.assertEqual(panel["permutation_B"], expected)
            self.assertEqual(mocked.call_args.kwargs["B"], expected)


if __name__ == "__main__":
    unittest.main()
