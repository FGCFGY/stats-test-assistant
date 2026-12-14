# -*- coding: utf-8 -*-
"""缺失率与模式 run / 三个块 / 证据写入的单测。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stat_agent.cards.missing_profile.card import (
    CARD_ID,
    CARD_VERSION,
    run_missing_profile,
    write_missing_evidence,
)
from stat_agent.cards.missing_profile.facts import compute_missing_facts


def _context() -> dict:
    return {
        "data_fingerprint": "fp-missing-test",
        "data_rules_version": "v0.1",
        "dedup_mode": "drop",
        "sentinel_enabled": True,
        "sentinel_config": {"enabled": True},
    }


def _facts(df: pd.DataFrame, columns: list[str], **kwargs):
    return compute_missing_facts(
        df,
        columns,
        column_types=kwargs.pop("column_types", {}),
        target=kwargs.pop("target", None),
        **kwargs,
    )


class MissingRunTest(unittest.TestCase):
    def test_verified_blocks(self) -> None:
        facts = _facts(
            pd.DataFrame({
                "a": [1, None, None, 4],
                "b": [1, 2, None, 4],
                "c": [1, 2, 3, 4],
            }),
            ["a", "b", "c"],
            column_types={"a": "continuous", "b": "count", "c": "binary"},
            target="c",
        )
        run = run_missing_profile(facts, _context(), {"selected_columns": ["a", "b", "c"]})
        self.assertEqual(run.status, "verified")
        self.assertEqual(run.run_status, "verified")
        self.assertEqual(run.card_id, CARD_ID)
        self.assertEqual(run.card_version, CARD_VERSION)
        self.assertEqual(run.card_type, "check")
        self.assertEqual(set(run.blocks), {"descriptive", "caliber", "boundary"})
        self.assertNotIn("test", run.blocks)
        self.assertNotIn("estimate", run.blocks)
        self.assertNotIn("preconditions", run.blocks)
        self.assertEqual(len(run.blocks["descriptive"]["columns"]), 3)
        self.assertIn("patterns", run.blocks["descriptive"])
        self.assertIn("complete_case", run.blocks["descriptive"])
        self.assertEqual(run.result["n_columns"], 3)
        self.assertEqual(run.result["n_after_a"], 4)
        self.assertEqual(run.explanation["source"], "template")
        self.assertEqual(run.user_choices["selected_columns"], ["a", "b", "c"])
        self.assertTrue(all(item["passed"] for item in run.invariants))
        self.assertNotIn("p_value", json.dumps(run.blocks, ensure_ascii=False))

    def test_caliber_and_data_rules(self) -> None:
        facts = _facts(
            pd.DataFrame({"a": [1, None], "b": [1, 2]}),
            ["a", "b"],
            column_types={"a": "continuous", "b": "binary"},
            target="b",
            n_total_raw=4,
            excluded_duplicates=2,
            native_missing={"a": 0},
        )
        run = run_missing_profile(facts, _context())
        caliber = run.blocks["caliber"]
        self.assertEqual(caliber["intent"], "quality")
        self.assertEqual(caliber["card_type"], "check")
        self.assertEqual(caliber["selected_columns"], ["a", "b"])
        self.assertEqual(caliber["target"], "b")
        self.assertFalse(caliber["target_used_for_inference"])
        self.assertEqual(caliber["n_total_raw"], 4)
        self.assertEqual(caliber["excluded_duplicates"], 2)
        self.assertEqual(caliber["n_after_a"], 2)
        self.assertEqual(caliber["dedup_mode"], "drop")
        self.assertTrue(caliber["sentinel_enabled"])
        self.assertEqual(run.sample_flow["n_after_a"], 2)
        self.assertEqual(run.sample_flow["n_complete"], 1)
        self.assertEqual(run.sample_flow["n_excluded"], 1)

    def test_blocked_when_no_rows(self) -> None:
        facts = _facts(pd.DataFrame({"a": pd.Series(dtype="float64")}), ["a"])
        run = run_missing_profile(facts, _context())
        self.assertIsNone(run.status)
        self.assertEqual(run.run_status, "blocked")
        self.assertEqual(run.blocks, {})
        self.assertEqual(run.facts, {})
        self.assertIsNotNone(run.block_reason)
        self.assertIn("没有可用行", run.block_reason)
        self.assertEqual(run.invariants, [])

    def test_top_missing_in_explanation(self) -> None:
        facts = _facts(
            pd.DataFrame({
                "a": [1, 2, 3, 4],
                "b": [None, None, None, 4],
            }),
            ["a", "b"],
        )
        run = run_missing_profile(facts, _context())
        self.assertIn("b", run.explanation["text"])
        self.assertIn("75.0%", run.explanation["text"])
        self.assertEqual(run.result["n_excluded"], 3)
        self.assertAlmostEqual(run.result["excluded_rate"], 0.75)

    def test_context_optional(self) -> None:
        facts = _facts(pd.DataFrame({"a": [1, None]}), ["a"])
        run = run_missing_profile(facts)
        self.assertEqual(run.analysis_context, {})
        self.assertEqual(run.blocks["caliber"]["dedup_mode"], "unknown")
        self.assertFalse(run.blocks["caliber"]["sentinel_enabled"])


class MissingEvidenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.facts = _facts(
            pd.DataFrame({
                "a": [1, None, None, 4],
                "b": [1, 2, None, 4],
            }),
            ["a", "b"],
            column_types={"a": "continuous", "b": "count"},
        )
        self.run = run_missing_profile(self.facts, _context())
        self.target = Path(self._tmp.name) / "run_evidence"

    def test_write_evidence(self) -> None:
        paths = write_missing_evidence(self.run, self.target)
        self.assertTrue(paths["evidence"].exists())
        self.assertTrue(paths["report"].exists())
        payload = json.loads(paths["evidence"].read_text(encoding="utf-8"))
        self.assertEqual(payload["card_id"], CARD_ID)
        self.assertEqual(payload["card_version"], CARD_VERSION)
        self.assertEqual(payload["card_type"], "check")
        self.assertEqual(payload["intent"], "quality")
        self.assertIn("columns", payload["facts"])
        self.assertIn("patterns", payload["facts"])
        self.assertIn("complete_case", payload["facts"])
        self.assertIn("boundary", payload)
        self.assertIn("invariants", payload)
        self.assertNotIn("panel", payload)
        self.assertNotIn("p_value", json.dumps(payload, ensure_ascii=False))
        self.assertNotIn("method_comparison", payload)

        report = paths["report"].read_text(encoding="utf-8")
        self.assertIn("缺失率与模式", report)
        self.assertIn("完整行", report)
        self.assertIn("边界", report)
        self.assertIn("不变量", report)
        self.assertIn("按列缺失", report)

    def test_write_blocked_raises(self) -> None:
        blocked = run_missing_profile(
            _facts(pd.DataFrame({"a": pd.Series(dtype="float64")}), ["a"]),
            _context(),
        )
        with self.assertRaises(ValueError):
            write_missing_evidence(blocked, self.target)


if __name__ == "__main__":
    unittest.main()
