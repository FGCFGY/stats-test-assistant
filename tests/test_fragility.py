# -*- coding: utf-8 -*-
"""稳健性面板方法对比的最小测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stat_agent.data_layer import (
    build_context,
    build_sample_flow,
    detect_independence,
    load_csv,
)
from stat_agent.fragility import build_flip_matrix, evaluate_at_alpha
from stat_agent.mean_card import MeanOptions, build_method_runs, prepare_mean_diff
from stat_agent.models import FragilityReport, MethodRun, SentinelConfig


class FragilityMethodRunsTest(unittest.TestCase):
    def _prepared(
        self,
        n0: int = 120,
        n1: int = 100,
        mean1: float = 1.0,
        sd0: float = 1.0,
        sd1: float = 1.0,
        n1_small: int | None = None,
    ):
        rng = np.random.default_rng(123)
        n1 = n1_small if n1_small is not None else n1
        values0 = rng.normal(0.0, sd0, n0)
        values1 = rng.normal(mean1, sd1, n1)
        df = pd.DataFrame({
            "target": [0] * n0 + [1] * n1,
            "income": np.concatenate([values0, values1]),
            "客户ID": [f"id-{i}" for i in range(n0 + n1)],
        })
        temp_dir = tempfile.TemporaryDirectory()
        path = Path(temp_dir.name) / "demo.csv"
        df.to_csv(path, index=False)
        loaded, _ = load_csv(path)
        config = SentinelConfig(global_codes=(96, 98, -1))
        context = build_context(loaded, path, "target", 1, config)
        flow = build_sample_flow(loaded, "target", "target", "income", config)
        independence = detect_independence(loaded, context, confirmation="assumed")
        prepared = prepare_mean_diff(
            loaded, context, "target", "income", flow, independence,
            MeanOptions(bootstrap=200, seed=42, use_llm=False),
        )
        return temp_dir, prepared

    def test_three_methods_all_generated_and_main_marked(self):
        temp_dir, prepared = self._prepared()
        try:
            report = build_method_runs(prepared)
            self.assertEqual(
                [item.method_id for item in report.methods],
                ["welch_t", "student_t", "permutation_mean"],
            )
            self.assertEqual(report.main_method_id, prepared.method.method)
            self.assertEqual(sum(1 for item in report.methods if item.is_main), 1)
        finally:
            temp_dir.cleanup()

    def test_student_variance_failure_is_kept_as_comparison(self):
        temp_dir, prepared = self._prepared(n0=80, n1=80, sd0=1.0, sd1=4.0)
        try:
            report = build_method_runs(prepared)
            student = next(item for item in report.methods if item.method_id == "student_t")
            variance = next(item for item in student.preconditions if item.name == "方差齐")
            self.assertEqual(variance.status, "fail")
            self.assertEqual(student.status, "ok")
            self.assertIsNotNone(student.p_value)
        finally:
            temp_dir.cleanup()

    def test_permutation_has_null_distribution(self):
        temp_dir, prepared = self._prepared()
        try:
            report = build_method_runs(prepared)
            permutation = next(
                item for item in report.methods if item.method_id == "permutation_mean"
            )
            self.assertEqual(permutation.null_kind, "permutation")
            self.assertIsNotNone(permutation.null_values)
            self.assertEqual(len(permutation.null_values), prepared.bootstrap_B)
            self.assertIsNotNone(permutation.p_value)
        finally:
            temp_dir.cleanup()

    def test_welch_has_standard_error(self):
        temp_dir, prepared = self._prepared()
        try:
            report = build_method_runs(prepared)
            welch = next(item for item in report.methods if item.method_id == "welch_t")
            self.assertIsNotNone(welch.standard_error)
        finally:
            temp_dir.cleanup()

    def test_flip_points_match_p_values(self):
        temp_dir, prepared = self._prepared()
        try:
            report = build_method_runs(prepared)
            for item in report.methods:
                self.assertEqual(report.flip_points[item.method_id], item.p_value)
        finally:
            temp_dir.cleanup()

    def test_normal_case_is_stable(self):
        temp_dir, prepared = self._prepared(n0=120, n1=100, mean1=1.0)
        try:
            report = build_method_runs(prepared)
            self.assertEqual(report.status, "stable")
            self.assertEqual(len(report.methods), 3)
        finally:
            temp_dir.cleanup()

    def test_blocked_prepared_returns_blocked_report(self):
        temp_dir, prepared = self._prepared(n1_small=3)
        try:
            report = build_method_runs(prepared)
            self.assertEqual(report.status, "blocked")
            self.assertEqual(report.methods, [])
            self.assertIsNone(report.main_method_id)
        finally:
            temp_dir.cleanup()


class AlphaEvaluationTest(unittest.TestCase):
    def _report(self) -> FragilityReport:
        methods = [
            MethodRun(
                "welch_t", "Welch t", True, 1.0, 0.03, 0.5, 10.0, 50, 50,
                -0.1, 2.1, "t",
            ),
            MethodRun(
                "student_t", "Student t", False, 1.0, 0.08, 0.5, 10.0, 50, 50,
                -0.1, 2.1, "t",
            ),
            MethodRun(
                "permutation_mean", "置换均值检验", False, 1.0, 0.12, None, None,
                50, 50, None, None, "permutation",
                null_values=[-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],
            ),
        ]
        return FragilityReport(
            main_method_id="welch_t",
            methods=methods,
            alpha=0.05,
            status="fragile",
            summary="",
            flip_points={item.method_id: item.p_value for item in methods},
        )

    def test_alpha_decision_counts_and_flips(self):
        report = self._report()
        at_01 = evaluate_at_alpha(report, 0.01)
        at_05 = evaluate_at_alpha(report, 0.05)
        at_10 = evaluate_at_alpha(report, 0.10)
        at_20 = evaluate_at_alpha(report, 0.20)

        self.assertEqual(at_01.reject_count, 0)
        self.assertEqual(at_01.status, "stable")
        self.assertEqual(at_05.reject_count, 1)
        self.assertEqual(at_05.status, "fragile")
        self.assertEqual(at_10.reject_count, 2)
        self.assertEqual(at_10.status, "fragile")
        self.assertEqual(at_20.reject_count, 3)
        self.assertEqual(at_20.status, "stable")

    def test_alpha_does_not_change_p_or_estimate(self):
        report = self._report()
        evaluated = evaluate_at_alpha(report, 0.10)
        original = {item.method_id: item for item in report.methods}
        for item in evaluated.methods:
            self.assertEqual(item.p_value, original[item.method_id].p_value)
            self.assertEqual(item.estimate, original[item.method_id].estimate)

    def test_critical_values_are_available(self):
        evaluated = evaluate_at_alpha(self._report(), 0.05)
        self.assertTrue(all(item.critical_low is not None for item in evaluated.methods))
        self.assertTrue(all(item.critical_high is not None for item in evaluated.methods))

    def test_flip_matrix_matches_decisions(self):
        matrix = build_flip_matrix(self._report(), [0.01, 0.05, 0.10, 0.20])
        self.assertEqual(len(matrix.rows), 3)
        self.assertEqual(matrix.alpha_grid, [0.01, 0.05, 0.10, 0.20])

        welch = next(item for item in matrix.rows if item.method_id == "welch_t")
        student = next(item for item in matrix.rows if item.method_id == "student_t")
        permutation = next(item for item in matrix.rows if item.method_id == "permutation_mean")

        self.assertEqual(welch.decisions, ["not_reject", "reject", "reject", "reject"])
        self.assertEqual(student.decisions, ["not_reject", "not_reject", "reject", "reject"])
        self.assertEqual(permutation.decisions, ["not_reject", "not_reject", "not_reject", "reject"])
        self.assertEqual(welch.flip_point, 0.03)
        self.assertEqual(student.flip_point, 0.08)
        self.assertEqual(permutation.flip_point, 0.12)

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            evaluate_at_alpha(self._report(), 0.0)
        with self.assertRaises(ValueError):
            build_flip_matrix(self._report(), [0.05, 1.0])


if __name__ == "__main__":
    unittest.main()
