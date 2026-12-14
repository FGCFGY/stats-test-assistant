# -*- coding: utf-8 -*-
"""单组比例卡 run 层的契约测试：五块、card_extras、状态、不变量与证据。"""

from __future__ import annotations

import json
import tempfile
import unittest
from types import SimpleNamespace

import pandas as pd

from stat_agent.cards.prop_one_group import card as prop_card


def _context(
    column_type: str = "binary",
    n_total_raw: int = 100,
    excluded_duplicates: int = 0,
    target=None,
) -> SimpleNamespace:
    return SimpleNamespace(
        columns=[SimpleNamespace(name="event", inferred_type=column_type)],
        n_total_raw=n_total_raw,
        n_total=n_total_raw,
        excluded_duplicates=excluded_duplicates,
        data_fingerprint="fp-test",
        dataset_instance_id="di-test",
        data_rules_version="v0.1",
        target=target,
        target_confirmed=True,
        sentinel_config=None,
        preprocess_config=None,
    )


def _prepare(df: pd.DataFrame, event_level_index: int, **kwargs):
    return prop_card.prepare_prop(
        df,
        _context(**kwargs),
        "event",
        event_level_index,
    )


def _precondition(prepared, precondition_id: str):
    return next(item for item in prepared.preconditions if item.id == precondition_id)


class RunPropTest(unittest.TestCase):
    def test_clean_run_builds_five_blocks_and_extras(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = _prepare(df, 1)
        run = prop_card.run_prop(prepared)

        self.assertEqual(run.status, "verified")
        self.assertEqual(run.run_status, "verified")
        self.assertEqual(run.method, "wilson")
        self.assertIn("估计卡", run.h0)
        self.assertEqual(
            set(run.blocks),
            {"estimate", "descriptive", "preconditions", "caliber", "boundary"},
        )
        self.assertNotIn("test", run.blocks)

        self.assertAlmostEqual(run.result["p_hat"], 0.2)
        self.assertAlmostEqual(run.result["ci_wilson"][0], 0.133366933, places=9)
        self.assertAlmostEqual(run.result["ci_wilson"][1], 0.288829166, places=9)
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][0], 0.126655552, places=9
        )
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][1], 0.291842689, places=9
        )

        estimate = run.blocks["estimate"]
        self.assertAlmostEqual(estimate["value"], 0.2)
        self.assertEqual(estimate["ci_method"], "wilson")
        for key in ("p_value", "statistic", "df", "decision", "zero", "direction", "strength"):
            self.assertNotIn(key, estimate)

        descriptive = run.blocks["descriptive"]
        self.assertEqual(descriptive["n_analysis"], 100)
        self.assertEqual(descriptive["events"], 20)
        self.assertEqual(descriptive["non_events"], 80)
        self.assertEqual([item["value"] for item in descriptive["levels"]], [0, 1])

        caliber = run.blocks["caliber"]
        self.assertFalse(caliber["target_used_for_inference"])
        self.assertFalse(caliber["target_column_selected"])
        self.assertEqual(caliber["alpha"], 0.05)
        self.assertEqual(caliber["method"], "wilson")
        self.assertEqual(caliber["comparison_method"], "clopper_pearson")

        comparison = run.card_extras["method_comparison"]
        self.assertEqual(comparison["primary"], "wilson")
        self.assertEqual(len(comparison["methods"]), 2)
        self.assertEqual(
            [item["method"] for item in comparison["methods"]],
            ["wilson", "clopper_pearson"],
        )

        self.assertEqual(run.sample_flow["n_analysis"], 100)
        self.assertEqual(run.sample_flow["events"], 20)
        self.assertEqual(run.method_card["source"], "rule")
        self.assertIsNone(run.seed)
        self.assertTrue(all(item["passed"] for item in run.invariants))
        self.assertTrue(any(item["id"] == "inv_no_test_block" for item in run.invariants))

        self.assertEqual(run.explanation["source"], "template")
        self.assertIn("没有 H0", run.explanation["text"])
        self.assertIn("p 值", run.explanation["text"])
        self.assertIn("p_hat", run.explanation["fact_refs"])
        self.assertIn("no_p_value", run.explanation["boundary_refs"])

    def test_small_n_strong_warning(self) -> None:
        df = pd.DataFrame({"event": [1] * 2 + [0] * 3})
        prepared = _prepare(df, 1)
        run = prop_card.run_prop(prepared)
        self.assertEqual(run.status, "verified")
        self.assertAlmostEqual(run.result["p_hat"], 0.4)
        self.assertAlmostEqual(run.result["ci_wilson"][0], 0.117620774, places=9)
        self.assertAlmostEqual(run.result["ci_wilson"][1], 0.769275719, places=9)
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][0], 0.052744951, places=9
        )
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][1], 0.8533672, places=9
        )
        self.assertEqual(_precondition(prepared, "pre_sample_n").verdict, "warn")
        self.assertIn("强警示", run.explanation["text"])
        self.assertTrue(all(item["passed"] for item in run.invariants))

    def test_constant_zero_column_event_one(self) -> None:
        df = pd.DataFrame({"event": [0] * 100})
        prepared = _prepare(df, 1, column_type="constant")
        run = prop_card.run_prop(prepared)
        self.assertEqual(run.status, "verified")
        self.assertAlmostEqual(run.result["p_hat"], 0.0)
        self.assertEqual(run.result["ci_wilson"][0], 0.0)
        self.assertAlmostEqual(run.result["ci_wilson"][1], 0.036993498, places=9)
        self.assertEqual(run.result["ci_clopper_pearson"][0], 0.0)
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][1], 0.036216693, places=9
        )
        self.assertEqual(
            [item["value"] for item in run.blocks["descriptive"]["levels"]], [0, 1]
        )
        self.assertEqual(
            [item["count"] for item in run.blocks["descriptive"]["levels"]], [100, 0]
        )
        self.assertEqual(_precondition(prepared, "pre_constant").verdict, "warn")
        self.assertIn("只有一个有效水平", run.explanation["text"])

    def test_event_level_swap(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = _prepare(df, 0)
        run = prop_card.run_prop(prepared)
        self.assertAlmostEqual(run.result["p_hat"], 0.8)
        self.assertAlmostEqual(run.result["ci_wilson"][0], 0.711170834, places=9)
        self.assertAlmostEqual(run.result["ci_wilson"][1], 0.866633067, places=9)
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][0], 0.708157311, places=9
        )
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][1], 0.873344448, places=9
        )

    def test_blocked_prepared_raises(self) -> None:
        df = pd.DataFrame({"event": [None] * 10})
        prepared = _prepare(df, 0)
        self.assertTrue(prepared.blocked)
        with self.assertRaises(ValueError):
            prop_card.run_prop(prepared)

    def test_n_one(self) -> None:
        df = pd.DataFrame({"event": [1]})
        prepared = _prepare(df, 1)
        run = prop_card.run_prop(prepared)
        self.assertEqual(run.status, "verified")
        self.assertAlmostEqual(run.result["p_hat"], 1.0)
        self.assertAlmostEqual(run.result["ci_wilson"][0], 0.206549314, places=9)
        self.assertEqual(run.result["ci_wilson"][1], 1.0)
        self.assertAlmostEqual(
            run.result["ci_clopper_pearson"][0], 0.025, places=9
        )
        self.assertEqual(run.result["ci_clopper_pearson"][1], 1.0)
        self.assertIn("强警示", run.explanation["text"])

    def test_target_column_selected(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        target = SimpleNamespace(
            column="event",
            positive_value=1,
            positive_label="1",
            negative_label="0",
        )
        prepared = _prepare(df, 1, target=target)
        run = prop_card.run_prop(prepared)
        self.assertTrue(run.blocks["caliber"]["target_column_selected"])
        self.assertFalse(run.blocks["caliber"]["target_used_for_inference"])
        self.assertTrue(run.analysis_context["target_column_selected"])

    def test_no_p_value_or_test_block_anywhere(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        run = prop_card.run_prop(_prepare(df, 1))

        def keys(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    yield key
                    yield from keys(item)
            elif isinstance(value, list):
                for item in value:
                    yield from keys(item)

        all_keys = set(keys(run.result)) | set(keys(run.blocks)) | set(keys(run.card_extras))
        self.assertNotIn("p_value", all_keys)
        self.assertNotIn("decision", all_keys)
        self.assertNotIn("test", run.blocks)

    def test_evidence_writer(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = _prepare(df, 1)
        run = prop_card.run_prop(prepared)
        with tempfile.TemporaryDirectory() as tmp:
            paths = prop_card.write_prop_evidence(run, prepared, tmp)
            self.assertTrue(paths["evidence"].exists())
            self.assertTrue(paths["report"].exists())
            payload = json.loads(paths["evidence"].read_text(encoding="utf-8"))
            self.assertEqual(payload["card_id"], "prop_one_group")
            self.assertEqual(payload["card_version"], "v0.3")
            self.assertEqual(payload["card_type"], "estimate")
            self.assertEqual(payload["status"], "verified")
            self.assertEqual(payload["method"], "wilson")
            self.assertIn("card_extras", payload)
            self.assertIn("method_comparison", payload["card_extras"])
            self.assertNotIn("panel", payload)
            report = paths["report"].read_text(encoding="utf-8")
            self.assertIn("Wilson", report)
            self.assertIn("Clopper-Pearson", report)


if __name__ == "__main__":
    unittest.main()
