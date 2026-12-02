# -*- coding: utf-8 -*-
"""关系卡事实层与规则层的测试：成对样本、事实计算、R1–R5 推荐与前提判定。"""

from __future__ import annotations

import unittest

import numpy as np

from stat_agent.cards.corr_two_vars.facts import build_corr_facts
from stat_agent.cards.corr_two_vars.rules import (
    METHOD_LABELS,
    build_preconditions,
    recommend_method,
)


def _facts(x, y, *, n_total=None, x_type="continuous", y_type="continuous"):
    return build_corr_facts(
        x,
        y,
        x_name="x",
        y_name="y",
        x_type=x_type,
        y_type=y_type,
        n_total=n_total,
    )


class CorrFactsTest(unittest.TestCase):
    def test_pairwise_complete(self) -> None:
        facts = _facts([1, 2, 3, 4, 5, None], [2, 4, 6, 8, 10, 12], n_total=6)
        self.assertEqual(facts.n_pairs, 5)
        self.assertEqual(facts.excluded_pair_missing, 1)
        self.assertAlmostEqual(facts.missing_pair_rate, 1 / 6, places=9)
        self.assertAlmostEqual(facts.r_pearson, 1.0, places=9)
        self.assertAlmostEqual(facts.linearity_gap, 0.0, places=9)

    def test_too_few_pairs_records_note(self) -> None:
        facts = _facts([1, 2], [3, 4])
        self.assertIsNone(facts.r_pearson)
        self.assertTrue(any("少于 3 对" in item for item in facts.notes))

    def test_sentinel_split_fields(self) -> None:
        facts = build_corr_facts(
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            x_name="x",
            y_name="y",
            x_type="continuous",
            y_type="continuous",
            n_total=6,
            excluded_pair_missing_native=1,
            excluded_pair_missing_sentinel=1,
            sentinel_converted={"x": 1},
        )
        self.assertEqual(facts.excluded_pair_missing, 2)
        self.assertEqual(facts.excluded_pair_missing_native, 1)
        self.assertEqual(facts.excluded_pair_missing_sentinel, 1)
        self.assertEqual(facts.sentinel_converted, {"x": 1})
        self.assertTrue(any("哨兵转缺失" in note for note in facts.notes))
        self.assertEqual(
            facts.as_dict()["excluded_pair_missing_sentinel"], 1
        )

    def test_ties_and_count_flag(self) -> None:
        facts = _facts([1, 1, 2, 2, 3, 3], [2, 3, 4, 5, 6, 7], x_type="count")
        self.assertGreater(facts.ties_x, 0.4)
        self.assertTrue(facts.has_count_column)

    def test_skew_and_outlier_facts(self) -> None:
        rng = np.random.default_rng(3)
        y = np.concatenate([rng.normal(0, 1, 180), np.full(20, 30.0)])
        x = rng.normal(0, 1, 200)
        facts = _facts(x, y)
        self.assertGreater(facts.outlier_y, 0.05)
        self.assertIn(facts.outlier_rule_y, {"IQR", "3SD"})

    def test_missing_note_when_rows_dropped(self) -> None:
        facts = _facts([1, 2, 3, 4], [1, 2, 3, None], n_total=5)
        self.assertEqual(facts.n_pairs, 3)
        self.assertTrue(any("成对缺失" in item for item in facts.notes))


class RecommendTest(unittest.TestCase):
    def test_clean_data_recommends_pearson(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(size=300)
        y = 0.5 * x + rng.normal(size=300)
        rec = recommend_method(_facts(x, y))
        self.assertEqual(rec.method, "pearson")
        self.assertEqual(rec.level, "default")
        self.assertIn("Pearson 适合", rec.why)

    def test_skew_recommends_spearman(self) -> None:
        rng = np.random.default_rng(12)
        x = np.exp(rng.normal(size=300))
        y = 0.5 * x + rng.normal(size=300)
        rec = recommend_method(_facts(x, y))
        self.assertEqual(rec.method, "spearman")
        self.assertIn(rec.level, {"warn", "ack"})
        self.assertIn("偏度", rec.why)

    def test_outlier_recommends_spearman(self) -> None:
        rng = np.random.default_rng(13)
        x = rng.normal(size=200)
        y = rng.normal(size=200)
        y[:20] = 30.0
        rec = recommend_method(_facts(x, y))
        self.assertEqual(rec.method, "spearman")
        self.assertIn(rec.level, {"warn", "ack"})

    def test_nonlinear_gap_recommends_spearman(self) -> None:
        x = np.linspace(-1, 1, 300)
        y = x ** 5  # 单调、对称、无离群，但 Pearson 与 Spearman 差距明显
        facts = _facts(x, y)
        self.assertGreater(facts.linearity_gap, 0.15)
        rec = recommend_method(facts)
        self.assertEqual(rec.method, "spearman")
        self.assertIn("非线性", rec.why)

    def test_small_non_normal_recommends_spearman(self) -> None:
        rng = np.random.default_rng(14)
        x = np.concatenate([rng.normal(-1, 0.15, 10), rng.normal(1, 0.15, 10)])
        y = x + rng.normal(0, 0.05, 20)
        facts = _facts(x, y)
        self.assertLess(facts.max_abs_skew, 1.0)
        self.assertLess(facts.n_pairs, 30)
        rec = recommend_method(facts)
        self.assertEqual(rec.method, "spearman")
        self.assertIn("小样本", rec.why)

    def test_permutation_never_recommended(self) -> None:
        rng = np.random.default_rng(15)
        x = rng.normal(size=100)
        y = rng.normal(size=100)
        self.assertNotEqual(recommend_method(_facts(x, y)).method, "permutation_corr")

    def test_method_labels_cover_whitelist(self) -> None:
        self.assertEqual(
            set(METHOD_LABELS), {"pearson", "spearman", "permutation_corr"}
        )


class PreconditionTest(unittest.TestCase):
    def test_small_pair_count_fails(self) -> None:
        facts = _facts([1, 2], [3, 4])
        items = {item.id: item for item in build_preconditions(facts)}
        self.assertEqual(items["pre_pair_n"].verdict, "fail")

    def test_constant_column_fails(self) -> None:
        facts = _facts([1, 2, 3, 4], [5, 5, 5, 5])
        items = {item.id: item for item in build_preconditions(facts)}
        self.assertEqual(items["pre_constant"].verdict, "fail")

    def test_missing_pairs_warn(self) -> None:
        facts = _facts([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, None], n_total=10)
        items = {item.id: item for item in build_preconditions(facts)}
        self.assertEqual(items["pre_missing"].verdict, "warn")
        self.assertGreaterEqual(items["pre_missing"].fact["missing_pair_rate"], 0.3)

    def test_count_type_only_when_count(self) -> None:
        plain = {item.id for item in build_preconditions(_facts([1, 2, 3, 4], [2, 4, 6, 8]))}
        self.assertNotIn("pre_count_type", plain)
        with_count = {
            item.id
            for item in build_preconditions(
                _facts([1, 2, 3, 4], [2, 4, 6, 8], x_type="count")
            )
        }
        self.assertIn("pre_count_type", with_count)

    def test_ties_only_for_spearman(self) -> None:
        facts = _facts([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        ids_pearson = {item.id for item in build_preconditions(facts, "pearson")}
        ids_spearman = {item.id for item in build_preconditions(facts, "spearman")}
        self.assertNotIn("pre_ties", ids_pearson)
        self.assertIn("pre_ties", ids_spearman)

    def test_independence_warns_on_duplicates(self) -> None:
        facts = _facts(list(range(20)), [item * 2 for item in range(20)])
        items = {
            item.id: item
            for item in build_preconditions(
                facts, "pearson", independence={"id_duplicate_rate": 0.03}
            )
        }
        self.assertEqual(items["pre_independence"].verdict, "warn")
        self.assertIn("强提示", items["pre_independence"].handling)

    def test_independence_prompt_tiers(self) -> None:
        facts = _facts(list(range(20)), [item * 2 for item in range(20)])
        mild = {
            item.id: item
            for item in build_preconditions(
                facts, "pearson", independence={"id_duplicate_rate": 0.005}
            )
        }
        self.assertEqual(mild["pre_independence"].verdict, "warn")
        self.assertNotIn("强提示", mild["pre_independence"].handling)

        clean = {
            item.id: item
            for item in build_preconditions(
                facts, "pearson", independence={"id_duplicate_rate": 0.0}
            )
        }
        self.assertEqual(clean["pre_independence"].verdict, "info")

    def test_skew_and_outlier_prompt_tiers(self) -> None:
        facts = _facts(list(range(100)), [item * 2 for item in range(100)])
        facts.skew_x = 1.5
        facts.outlier_x = 0.07
        items = {item.id: item for item in build_preconditions(facts)}
        self.assertEqual(items["pre_skew"].verdict, "info")
        self.assertEqual(items["pre_outlier"].verdict, "info")

        facts.skew_x = 2.5
        facts.outlier_x = 0.12
        items = {item.id: item for item in build_preconditions(facts)}
        self.assertEqual(items["pre_skew"].verdict, "warn")
        self.assertEqual(items["pre_outlier"].verdict, "warn")


if __name__ == "__main__":
    unittest.main()
