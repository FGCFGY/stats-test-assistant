# -*- coding: utf-8 -*-
"""相关卡方法层的契约测试：成对完整、三种方法、Fisher z 置信区间与退化场景。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from stat_agent import stats


class PairArraysTest(unittest.TestCase):
    def test_drops_pairs_with_missing(self) -> None:
        x, y = stats.pair_arrays([1, 2, None, 4], [1, None, 3, 4])
        self.assertEqual(len(x), 2)
        self.assertEqual(list(x), [1.0, 4.0])
        self.assertEqual(list(y), [1.0, 4.0])

    def test_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            stats.pair_arrays([1, 2], [1])


class PearsonTest(unittest.TestCase):
    def test_known_value(self) -> None:
        result = stats.pearson_corr([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        self.assertAlmostEqual(result["estimate"], 0.7745966692, places=6)
        self.assertGreater(result["p_value"], 0.10)
        self.assertLess(result["p_value"], 0.15)
        self.assertLess(result["ci_low"], result["estimate"])
        self.assertGreater(result["ci_high"], result["estimate"])

    def test_perfect_positive_degenerates(self) -> None:
        result = stats.pearson_corr([1, 2, 3, 4], [2, 4, 6, 8])
        self.assertAlmostEqual(result["estimate"], 1.0, places=9)
        self.assertEqual(result["ci_low"], 1.0)
        self.assertEqual(result["ci_high"], 1.0)
        self.assertTrue(any("退化" in item for item in result["warnings"]))

    def test_perfect_negative(self) -> None:
        result = stats.pearson_corr([1, 2, 3, 4], [8, 6, 4, 2])
        self.assertAlmostEqual(result["estimate"], -1.0, places=9)

    def test_constant_column_blocks(self) -> None:
        result = stats.pearson_corr([1, 2, 3, 4], [5, 5, 5, 5])
        self.assertIsNone(result["p_value"])
        self.assertTrue(any("方差为 0" in item for item in result["warnings"]))

    def test_too_few_pairs_blocks(self) -> None:
        result = stats.pearson_corr([1, 2], [3, 4])
        self.assertIsNone(result["estimate"])
        self.assertIsNone(result["p_value"])

    def test_three_pairs_gives_p_without_ci(self) -> None:
        result = stats.pearson_corr([1, 2, 3], [1, 3, 6])
        self.assertIsNotNone(result["p_value"])
        self.assertIsNone(result["ci_low"])
        self.assertTrue(any("少于 4 对" in item for item in result["warnings"]))


class SpearmanTest(unittest.TestCase):
    def test_monotonic_nonlinear_is_perfect_in_rank(self) -> None:
        x = np.linspace(1, 5, 50)
        y = x ** 3
        pearson = stats.pearson_corr(x, y)
        spearman = stats.spearman_corr(x, y)
        self.assertAlmostEqual(spearman["estimate"], 1.0, places=9)
        self.assertLess(pearson["estimate"], 0.99)

    def test_ties_warning(self) -> None:
        x = [1, 1, 2, 2, 3, 3, 4, 4]
        y = [2, 3, 4, 5, 6, 7, 8, 9]
        result = stats.spearman_corr(x, y)
        self.assertTrue(any("并列" in item for item in result["warnings"]))

    def test_u_shape_has_no_rank_relation(self) -> None:
        x = np.arange(-10, 11, dtype=float)
        y = x ** 2
        pearson = stats.pearson_corr(x, y)
        spearman = stats.spearman_corr(x, y)
        self.assertLess(abs(pearson["estimate"]), 0.05)
        self.assertLess(abs(spearman["estimate"]), 0.15)


class NormalityTest(unittest.TestCase):
    def test_below_5000_uses_shapiro(self) -> None:
        values = np.random.default_rng(7).normal(size=4999)
        _, name = stats.normality_p(values)
        self.assertEqual(name, "Shapiro-Wilk")

    def test_at_5000_uses_dagostino(self) -> None:
        values = np.random.default_rng(7).normal(size=5000)
        _, name = stats.normality_p(values)
        self.assertEqual(name, "D'Agostino")


class PermutationTest(unittest.TestCase):
    def _normal_sample(self, n: int = 200, seed: int = 7):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=n)
        y = 0.4 * x + rng.normal(size=n)
        return x, y

    def test_close_to_pearson_p(self) -> None:
        x, y = self._normal_sample()
        pearson = stats.pearson_corr(x, y)
        permutation = stats.permutation_corr(x, y, B=1000, seed=42)
        self.assertAlmostEqual(
            permutation["p_value"], pearson["p_value"], delta=0.03
        )
        self.assertIsNone(permutation["ci_low"])

    def test_reproducible_with_same_seed(self) -> None:
        x, y = self._normal_sample()
        first = stats.permutation_corr(x, y, B=500, seed=42)
        second = stats.permutation_corr(x, y, B=500, seed=42)
        self.assertEqual(first["p_value"], second["p_value"])

    def test_independent_sample_not_significant(self) -> None:
        rng = np.random.default_rng(2026)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        result = stats.pearson_corr(x, y)
        self.assertGreater(result["p_value"], 0.05)

    def test_null_distribution_optional(self) -> None:
        x, y = self._normal_sample(n=100)
        result = stats.permutation_corr(x, y, B=200, seed=1, return_null=True)
        self.assertEqual(len(result["null_distribution"]), 200)
        self.assertTrue(all(math.isfinite(item) for item in result["null_distribution"]))


if __name__ == "__main__":
    unittest.main()
