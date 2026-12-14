# -*- coding: utf-8 -*-
"""缺失率与模式 facts 单测：只验证计数，不涉及 API / 证据 / 判定。"""

from __future__ import annotations

import unittest

import pandas as pd

from stat_agent.cards.missing_profile.facts import (
    compute_missing_facts,
    missing_severity,
)


def _facts(df: pd.DataFrame, columns: list[str], **kwargs):
    return compute_missing_facts(df, columns, **kwargs)


class NoMissingTest(unittest.TestCase):
    def test_no_missing(self) -> None:
        df = pd.DataFrame({
            "a": [1, 2, 3, 4],
            "b": ["x", "y", "z", "w"],
        })
        facts = _facts(
            df,
            ["a", "b"],
            column_types={"a": "continuous", "b": "categorical"},
        )
        self.assertEqual(facts.n_after_a, 4)
        self.assertEqual(facts.n_total_raw, 4)
        self.assertEqual(len(facts.columns), 2)
        for column in facts.columns:
            self.assertEqual(column.n_missing_total, 0)
            self.assertEqual(column.missing_rate, 0.0)
            self.assertEqual(column.severity, "low")
            self.assertEqual(column.n_non_missing, 4)
        self.assertEqual(facts.patterns["n_patterns_total"], 1)
        self.assertEqual(facts.patterns["top_patterns"][0]["missing_columns"], [])
        self.assertEqual(facts.patterns["top_patterns"][0]["n_rows"], 4)
        self.assertEqual(facts.patterns["all_missing_rows"], 0)
        self.assertEqual(facts.patterns["no_missing_rows"], 4)
        self.assertEqual(facts.complete_case["n_complete"], 4)
        self.assertEqual(facts.complete_case["n_excluded"], 0)

    def test_unique_non_missing(self) -> None:
        df = pd.DataFrame({"a": [1, 1, None, 2]})
        facts = _facts(df, ["a"])
        self.assertEqual(facts.columns[0].n_unique_non_missing, 2)
        self.assertEqual(facts.columns[0].n_non_missing, 3)


class AllMissingTest(unittest.TestCase):
    def test_single_column_all_missing(self) -> None:
        df = pd.DataFrame({"a": [None, None, None]})
        facts = _facts(df, ["a"])
        column = facts.columns[0]
        self.assertEqual(column.n_missing_total, 3)
        self.assertEqual(column.missing_rate, 1.0)
        self.assertEqual(column.severity, "very_high")
        self.assertEqual(column.n_non_missing, 0)
        self.assertEqual(facts.patterns["all_missing_rows"], 3)
        self.assertEqual(facts.patterns["no_missing_rows"], 0)
        self.assertEqual(facts.patterns["top_patterns"][0]["missing_columns"], ["a"])
        self.assertEqual(facts.complete_case["n_complete"], 0)
        self.assertEqual(facts.complete_case["n_excluded"], 3)
        self.assertEqual(facts.complete_case["excluded_rate"], 1.0)

    def test_all_columns_all_missing(self) -> None:
        df = pd.DataFrame({"a": [None, None], "b": [None, None]})
        facts = _facts(df, ["a", "b"])
        self.assertTrue(
            all(item.missing_rate == 1.0 for item in facts.columns)
        )
        self.assertEqual(facts.patterns["n_patterns_total"], 1)
        self.assertEqual(
            facts.patterns["top_patterns"][0]["missing_columns"], ["a", "b"]
        )
        self.assertEqual(facts.patterns["all_missing_rows"], 2)
        self.assertEqual(facts.complete_case["n_complete"], 0)


class PatternTest(unittest.TestCase):
    def test_co_missing_patterns_and_other(self) -> None:
        df = pd.DataFrame({
            "a": [1, None, None, 4, None],
            "b": [1, None, 3, 4, None],
            "c": [1, 2, 3, 4, 5],
        })
        facts = _facts(df, ["a", "b", "c"], top_k=2)
        self.assertEqual(facts.patterns["n_patterns_total"], 3)
        top = facts.patterns["top_patterns"]
        self.assertEqual(len(top), 2)
        self.assertEqual({item["n_rows"] for item in top}, {2})
        missing_sets = {tuple(item["missing_columns"]) for item in top}
        self.assertIn((), missing_sets)
        self.assertIn(("a", "b"), missing_sets)
        other = facts.patterns["other_patterns"]
        self.assertEqual(other["n_patterns"], 1)
        self.assertEqual(other["n_rows"], 1)
        self.assertAlmostEqual(other["row_share"], 0.2)
        self.assertEqual(facts.patterns["all_missing_rows"], 0)
        self.assertEqual(facts.patterns["no_missing_rows"], 2)
        self.assertEqual(facts.complete_case["n_complete"], 2)
        self.assertEqual(facts.complete_case["n_excluded"], 3)
        self.assertAlmostEqual(facts.complete_case["excluded_rate"], 0.6)

    def test_top_k_one(self) -> None:
        df = pd.DataFrame({
            "a": [1, None, None, 4, None],
            "b": [1, None, 3, 4, None],
            "c": [1, 2, 3, 4, 5],
        })
        facts = _facts(df, ["a", "b", "c"], top_k=1)
        self.assertEqual(len(facts.patterns["top_patterns"]), 1)
        self.assertEqual(facts.patterns["top_patterns"][0]["n_rows"], 2)
        self.assertEqual(facts.patterns["other_patterns"]["n_patterns"], 2)
        self.assertEqual(facts.patterns["other_patterns"]["n_rows"], 3)
        total_rows = (
            facts.patterns["top_patterns"][0]["n_rows"]
            + facts.patterns["other_patterns"]["n_rows"]
        )
        self.assertEqual(total_rows, facts.n_after_a)

    def test_pattern_row_shares_sum_to_one(self) -> None:
        df = pd.DataFrame({
            "a": [1, None, None, 4, None],
            "b": [1, None, 3, 4, None],
        })
        facts = _facts(df, ["a", "b"])
        shares = [item["row_share"] for item in facts.patterns["top_patterns"]]
        shares.append(facts.patterns["other_patterns"]["row_share"])
        self.assertAlmostEqual(sum(shares), 1.0)

    def test_column_order_by_missing_rate(self) -> None:
        df = pd.DataFrame({
            "a": [1, 2, 3, 4, 5],
            "b": [None, None, None, 4, 5],
        })
        facts = _facts(df, ["a", "b"])
        self.assertEqual([item.name for item in facts.columns], ["b", "a"])


class SentinelSplitTest(unittest.TestCase):
    def test_native_and_sentinel_split(self) -> None:
        df = pd.DataFrame({"a": [1, None, None, 4]})
        facts = _facts(df, ["a"], native_missing={"a": 1})
        column = facts.columns[0]
        self.assertEqual(column.n_missing_total, 2)
        self.assertEqual(column.n_missing_native, 1)
        self.assertEqual(column.n_missing_sentinel, 1)
        self.assertEqual(column.missing_rate, 0.5)
        self.assertEqual(column.severity, "very_high")

    def test_invalid_native_missing_raises(self) -> None:
        df = pd.DataFrame({"a": [1, None, None, 4]})
        with self.assertRaises(ValueError):
            _facts(df, ["a"], native_missing={"a": 3})
        with self.assertRaises(ValueError):
            _facts(df, ["a"], native_missing={"a": -1})


class SampleFlowTest(unittest.TestCase):
    def test_dedup_sample_flow(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7, 8]})
        facts = _facts(
            df,
            ["a"],
            n_total_raw=10,
            excluded_duplicates=2,
        )
        self.assertEqual(facts.sample_flow["n_total_raw"], 10)
        self.assertEqual(facts.sample_flow["excluded_duplicates"], 2)
        self.assertEqual(facts.sample_flow["n_after_a"], 8)
        self.assertEqual(facts.sample_flow["n_complete"], 8)
        self.assertEqual(facts.sample_flow["n_excluded"], 0)

    def test_n_total_raw_default_and_validation(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3]})
        facts = _facts(df, ["a"], excluded_duplicates=2)
        self.assertEqual(facts.n_total_raw, 5)
        with self.assertRaises(ValueError):
            _facts(df, ["a"], n_total_raw=2)
        with self.assertRaises(ValueError):
            _facts(df, ["a"], excluded_duplicates=-1)


class EmptyDataFrameTest(unittest.TestCase):
    def test_empty_dataframe(self) -> None:
        df = pd.DataFrame({"a": pd.Series(dtype="float64")})
        facts = _facts(df, ["a"])
        self.assertEqual(facts.n_after_a, 0)
        self.assertEqual(facts.columns[0].n_total, 0)
        self.assertEqual(facts.columns[0].missing_rate, 0.0)
        self.assertEqual(facts.patterns["n_patterns_total"], 0)
        self.assertEqual(facts.patterns["top_patterns"], [])
        self.assertEqual(facts.patterns["all_missing_rows"], 0)
        self.assertEqual(facts.patterns["no_missing_rows"], 0)
        self.assertEqual(facts.complete_case["n_complete"], 0)
        self.assertEqual(facts.complete_case["excluded_rate"], 0.0)


class ValidationTest(unittest.TestCase):
    def test_empty_selection_raises(self) -> None:
        with self.assertRaises(ValueError):
            _facts(pd.DataFrame({"a": [1]}), [])

    def test_unknown_column_raises(self) -> None:
        with self.assertRaises(ValueError):
            _facts(pd.DataFrame({"a": [1]}), ["missing"])

    def test_duplicate_selection_deduplicates(self) -> None:
        facts = _facts(pd.DataFrame({"a": [1, 2]}), ["a", "a"])
        self.assertEqual(facts.selected_columns, ("a",))
        self.assertEqual(len(facts.columns), 1)

    def test_top_k_validation(self) -> None:
        with self.assertRaises(ValueError):
            _facts(pd.DataFrame({"a": [1]}), ["a"], top_k=0)

    def test_target_id_constant_flags(self) -> None:
        df = pd.DataFrame({
            "target": [1, 0],
            "uid": [1, 2],
            "flag": [1, 1],
        })
        facts = _facts(
            df,
            ["target", "uid", "flag"],
            column_types={
                "target": "binary",
                "uid": "id",
                "flag": "constant",
            },
            target="target",
        )
        by_name = {item.name: item for item in facts.columns}
        self.assertTrue(by_name["target"].is_target)
        self.assertTrue(by_name["uid"].is_id)
        self.assertTrue(by_name["flag"].is_constant)


class SeverityTest(unittest.TestCase):
    def test_severity_boundaries(self) -> None:
        self.assertEqual(missing_severity(0.0), "low")
        self.assertEqual(missing_severity(0.099), "low")
        self.assertEqual(missing_severity(0.10), "medium")
        self.assertEqual(missing_severity(0.299), "medium")
        self.assertEqual(missing_severity(0.30), "high")
        self.assertEqual(missing_severity(0.499), "high")
        self.assertEqual(missing_severity(0.50), "very_high")
        self.assertEqual(missing_severity(1.0), "very_high")


class PayloadTest(unittest.TestCase):
    def test_as_dict_has_no_test_fields(self) -> None:
        facts = _facts(pd.DataFrame({"a": [1, None]}), ["a"])
        payload = facts.as_dict()
        self.assertEqual(
            set(payload),
            {
                "selected_columns",
                "columns",
                "patterns",
                "complete_case",
                "sample_flow",
                "n_after_a",
                "n_total_raw",
                "excluded_duplicates",
                "target",
                "top_k",
                "severity_bands_version",
            },
        )
        text = str(payload)
        self.assertNotIn("p_value", text)
        self.assertNotIn("statistic", text)
        self.assertNotIn("ci_low", text)


if __name__ == "__main__":
    unittest.main()
