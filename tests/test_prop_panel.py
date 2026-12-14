# -*- coding: utf-8 -*-
"""单组比例稳健性面板：04 精度曲线与 05 覆盖模拟的契约测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from stat_agent import stats
from stat_agent.cards.prop_one_group import card as prop_card


def _context(column_type: str = "binary") -> SimpleNamespace:
    return SimpleNamespace(
        columns=[SimpleNamespace(name="event", inferred_type=column_type)],
        n_total_raw=100,
        n_total=100,
        excluded_duplicates=0,
        data_fingerprint="fp-test",
        dataset_instance_id="di-test",
        data_rules_version="v0.1",
        target=None,
        target_confirmed=True,
        sentinel_config=None,
        preprocess_config=None,
    )


def _prepare(df: pd.DataFrame, event_level_index: int = 1, **kwargs):
    return prop_card.prepare_prop(
        df,
        _context(**kwargs),
        "event",
        event_level_index,
    )


class PrecisionPanelTest(unittest.TestCase):
    def test_precision_shape(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        panel = prop_card.build_prop_panel(prepared, mode="precision")
        self.assertEqual(panel["card_id"], "prop_one_group")
        self.assertEqual(panel["mode"], "precision")
        self.assertAlmostEqual(panel["p_hat"], 0.2)
        self.assertEqual(panel["current_n"], 100)
        self.assertAlmostEqual(
            panel["current_half_width"],
            stats.wilson_half_width(0.2, 100),
            places=12,
        )
        self.assertEqual(panel["n_min"], 10)
        self.assertEqual(panel["n_max"], 10000)
        self.assertEqual(len(panel["points"]), 50)
        self.assertEqual(panel["points"][0]["n"], 10)
        self.assertEqual(panel["points"][-1]["n"], 10000)
        self.assertTrue(all(item["half_width"] >= 0 for item in panel["points"]))
        self.assertIn("假设情景", panel["note"])

    def test_precision_small_n_lower_bound_extends(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 2 + [0] * 3}))
        panel = prop_card.build_prop_panel(prepared, mode="precision")
        self.assertEqual(panel["current_n"], 5)
        self.assertEqual(panel["n_min"], 5)
        self.assertEqual(panel["points"][0]["n"], 5)
        self.assertAlmostEqual(
            panel["current_half_width"],
            stats.wilson_half_width(0.4, 5),
            places=12,
        )

    def test_precision_hypothetical(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        panel = prop_card.build_prop_panel(
            prepared, mode="precision", hypothetical_n=600
        )
        self.assertEqual(panel["hypothetical"]["n"], 600)
        self.assertAlmostEqual(
            panel["hypothetical"]["half_width"],
            stats.wilson_half_width(0.2, 600),
            places=12,
        )
        with self.assertRaises(ValueError):
            prop_card.build_prop_panel(
                prepared, mode="precision", hypothetical_n=0
            )


class CoveragePanelTest(unittest.TestCase):
    def test_coverage_defaults(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        panel = prop_card.build_prop_panel(prepared, mode="coverage")
        self.assertEqual(panel["mode"], "coverage")
        self.assertAlmostEqual(panel["true_p"], 0.2)
        self.assertEqual(panel["sim_n"], 100)
        self.assertEqual(panel["seed"], 42)
        self.assertEqual(panel["replicates"], 100)
        self.assertEqual(len(panel["intervals"]), 100)
        self.assertEqual(panel["covered"] + panel["missed"], 100)
        self.assertAlmostEqual(panel["coverage_rate"], panel["covered"] / 100)
        self.assertFalse(panel["clamped"])
        for item in panel["intervals"]:
            self.assertLessEqual(0.0, item["low"])
            self.assertLessEqual(item["low"], item["high"])
            self.assertLessEqual(item["high"], 1.0)
            self.assertIsInstance(item["cover"], bool)
        self.assertEqual(
            panel["covered"],
            sum(1 for item in panel["intervals"] if item["cover"]),
        )
        self.assertIn("原理演示", panel["note"])

    def test_coverage_reproducible(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        first = prop_card.build_prop_panel(prepared, mode="coverage", seed=42)
        second = prop_card.build_prop_panel(prepared, mode="coverage", seed=42)
        third = prop_card.build_prop_panel(prepared, mode="coverage", seed=43)
        self.assertEqual(first["intervals"], second["intervals"])
        self.assertEqual(first["covered"], second["covered"])
        self.assertNotEqual(first["intervals"], third["intervals"])

    def test_coverage_clamps_true_p(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        zero = prop_card.build_prop_panel(prepared, mode="coverage", true_p=0)
        one = prop_card.build_prop_panel(prepared, mode="coverage", true_p=1)
        self.assertAlmostEqual(zero["true_p"], 0.001)
        self.assertTrue(zero["clamped"])
        self.assertAlmostEqual(one["true_p"], 0.999)
        self.assertTrue(one["clamped"])

    def test_invalid_sim_n_raises(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        for sim_n in (5, 501):
            with self.subTest(sim_n=sim_n):
                with self.assertRaises(ValueError):
                    prop_card.build_prop_panel(
                        prepared, mode="coverage", sim_n=sim_n
                    )


class PanelBoundaryTest(unittest.TestCase):
    def test_invalid_mode_raises(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        with self.assertRaises(ValueError):
            prop_card.build_prop_panel(prepared, mode="unknown")

    def test_blocked_prepared_raises(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [None] * 10}), event_level_index=0)
        self.assertTrue(prepared.blocked)
        with self.assertRaises(ValueError):
            prop_card.build_prop_panel(prepared, mode="precision")

    def test_panel_has_no_status_or_evidence(self) -> None:
        prepared = _prepare(pd.DataFrame({"event": [1] * 20 + [0] * 80}))
        before = prepared.facts.as_dict()
        panel = prop_card.build_prop_panel(prepared, mode="precision")
        self.assertNotIn("status", panel)
        self.assertNotIn("evidence", panel)
        self.assertEqual(prepared.facts.as_dict(), before)


if __name__ == "__main__":
    unittest.main()
