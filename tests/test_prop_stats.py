# -*- coding: utf-8 -*-
"""单组比例方法层的契约测试：Wilson / Clopper-Pearson 已知值与边界。"""

from __future__ import annotations

import unittest

from stat_agent import stats


class ProportionCITest(unittest.TestCase):
    def test_wilson_known_values(self) -> None:
        cases = [
            (0, 100, 0.0, 0.036993),
            (5, 10, 0.236593, 0.763407),
            (15, 30, 0.331541, 0.668459),
            (120, 600, 0.169947, 0.233870),
            (500, 1000, 0.469070, 0.530930),
        ]
        for x, n, low, high in cases:
            with self.subTest(x=x, n=n):
                got_low, got_high = stats.wilson_ci(x, n)
                self.assertAlmostEqual(got_low, low, places=6)
                self.assertAlmostEqual(got_high, high, places=6)

    def test_clopper_pearson_known_values(self) -> None:
        cases = [
            (0, 100, 0.0, 0.036217),
            (5, 10, 0.187086, 0.812914),
            (15, 30, 0.312970, 0.687030),
            (120, 600, 0.168702, 0.234283),
            (500, 1000, 0.468549, 0.531451),
        ]
        for x, n, low, high in cases:
            with self.subTest(x=x, n=n):
                got_low, got_high = stats.clopper_pearson_ci(x, n)
                self.assertAlmostEqual(got_low, low, places=6)
                self.assertAlmostEqual(got_high, high, places=6)

    def test_ci_contains_point_and_stays_in_unit_interval(self) -> None:
        for x, n in [(0, 1), (1, 1), (0, 100), (5, 10), (120, 600)]:
            with self.subTest(x=x, n=n):
                p_hat = x / n
                for low, high in (
                    stats.wilson_ci(x, n),
                    stats.clopper_pearson_ci(x, n),
                ):
                    self.assertLessEqual(0.0, low)
                    self.assertLessEqual(low, p_hat)
                    self.assertLessEqual(p_hat, high)
                    self.assertLessEqual(high, 1.0)

    def test_event_swap_symmetry(self) -> None:
        for x, n in [(0, 10), (3, 10), (10, 10), (120, 600)]:
            with self.subTest(x=x, n=n):
                w_low, w_high = stats.wilson_ci(x, n)
                w_swap_low, w_swap_high = stats.wilson_ci(n - x, n)
                self.assertAlmostEqual(w_low, 1 - w_swap_high, places=9)
                self.assertAlmostEqual(w_high, 1 - w_swap_low, places=9)

                cp_low, cp_high = stats.clopper_pearson_ci(x, n)
                cp_swap_low, cp_swap_high = stats.clopper_pearson_ci(n - x, n)
                self.assertAlmostEqual(cp_low, 1 - cp_swap_high, places=9)
                self.assertAlmostEqual(cp_high, 1 - cp_swap_low, places=9)

    def test_n_one_boundaries(self) -> None:
        w_zero = stats.wilson_ci(0, 1)
        self.assertEqual(w_zero[0], 0.0)
        self.assertAlmostEqual(w_zero[1], 0.793450686, places=9)

        w_full = stats.wilson_ci(1, 1)
        self.assertAlmostEqual(w_full[0], 0.206549314, places=9)
        self.assertEqual(w_full[1], 1.0)

        cp_zero = stats.clopper_pearson_ci(0, 1)
        self.assertEqual(cp_zero[0], 0.0)
        self.assertAlmostEqual(cp_zero[1], 0.975, places=9)

        cp_full = stats.clopper_pearson_ci(1, 1)
        self.assertAlmostEqual(cp_full[0], 0.025, places=9)
        self.assertEqual(cp_full[1], 1.0)

    def test_zero_and_full_events_have_nonzero_width(self) -> None:
        w_zero = stats.wilson_ci(0, 100)
        cp_zero = stats.clopper_pearson_ci(0, 100)
        self.assertEqual(w_zero[0], 0.0)
        self.assertGreater(w_zero[1], 0.0)
        self.assertEqual(cp_zero[0], 0.0)
        self.assertGreater(cp_zero[1], 0.0)

        w_full = stats.wilson_ci(100, 100)
        cp_full = stats.clopper_pearson_ci(100, 100)
        self.assertEqual(w_full[1], 1.0)
        self.assertLess(w_full[0], 1.0)
        self.assertEqual(cp_full[1], 1.0)
        self.assertLess(cp_full[0], 1.0)

    def test_wilson_half_width_known_values(self) -> None:
        cases = [
            (0.2, 100, 0.0777311165),
            (0.5, 10, 0.263406909),
            (0.2, 600, 0.0319611415),
        ]
        for p_hat, n, expected in cases:
            with self.subTest(p_hat=p_hat, n=n):
                self.assertAlmostEqual(
                    stats.wilson_half_width(p_hat, n), expected, places=9
                )

    def test_wilson_half_width_invalid_inputs_raise(self) -> None:
        for p_hat in (-0.1, 1.1):
            with self.subTest(p_hat=p_hat):
                with self.assertRaises(ValueError):
                    stats.wilson_half_width(p_hat, 100)
        with self.assertRaises(ValueError):
            stats.wilson_half_width(0.2, 0)
        with self.assertRaises(ValueError):
            stats.wilson_half_width(0.2, 100, alpha=0)

    def test_alpha_changes_width(self) -> None:
        w90 = stats.wilson_ci(20, 100, alpha=0.10)
        w95 = stats.wilson_ci(20, 100, alpha=0.05)
        cp90 = stats.clopper_pearson_ci(20, 100, alpha=0.10)
        cp95 = stats.clopper_pearson_ci(20, 100, alpha=0.05)
        self.assertLess(w90[1] - w90[0], w95[1] - w95[0])
        self.assertLess(cp90[1] - cp90[0], cp95[1] - cp95[0])

    def test_invalid_inputs_raise(self) -> None:
        invalid_cases = [
            (0, 0),
            (-1, 10),
            (11, 10),
            (1.5, 10),
            (1, 10.5),
        ]
        for x, n in invalid_cases:
            with self.subTest(x=x, n=n):
                with self.assertRaises(ValueError):
                    stats.wilson_ci(x, n)
                with self.assertRaises(ValueError):
                    stats.clopper_pearson_ci(x, n)

        for alpha in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    stats.wilson_ci(1, 10, alpha=alpha)
                with self.assertRaises(ValueError):
                    stats.clopper_pearson_ci(1, 10, alpha=alpha)


if __name__ == "__main__":
    unittest.main()
