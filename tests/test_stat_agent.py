# -*- coding: utf-8 -*-
"""第一张切片的单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stat_agent import stats
from stat_agent.data_layer import (
    build_context,
    build_sample_flow,
    detect_independence,
    infer_type,
    load_csv,
)
from stat_agent.evidence import write_evidence
from stat_agent.mean_card import (
    MeanOptions,
    apply_permutation_choice,
    execute_mean_diff,
    prepare_mean_diff,
    resolve_bootstrap,
    run_mean_diff,
)
from stat_agent.models import SentinelConfig
from stat_agent.report import render_report


def _series(values):
    return pd.Series(values)


class TypeInferenceTest(unittest.TestCase):
    def test_continuous(self):
        self.assertEqual(infer_type(_series(np.linspace(0, 1, 100)), "Income"), "continuous")

    def test_count(self):
        values = list(range(10)) * 10
        self.assertEqual(infer_type(_series(values), "逾期次数"), "count")

    def test_categorical(self):
        values = [1, 2, 3] * 10
        self.assertEqual(infer_type(_series(values), "Education"), "categorical")

    def test_age_group_is_categorical(self):
        values = [1, 2, 3] * 20
        self.assertEqual(infer_type(_series(values), "AgeGroup"), "categorical")

    def test_binary(self):
        values = [0, 1] * 20
        self.assertEqual(infer_type(_series(values), "Gender"), "binary")

    def test_id(self):
        values = list(range(100))
        self.assertEqual(infer_type(_series(values), "客户ID"), "id")

    def test_constant(self):
        self.assertEqual(infer_type(_series([5] * 10), "constant_col"), "constant")

    def test_all_missing(self):
        self.assertEqual(infer_type(_series([np.nan] * 10), "empty_col"), "all_missing")

    def test_datetime(self):
        values = pd.date_range("2024-01-01", periods=20)
        self.assertEqual(infer_type(_series(values), "申请日期"), "datetime")


class PipelineTest(unittest.TestCase):
    def _dataset(self, n0=300, n1=200, mean1=1.0, lognormal=False, n1_small=None,
                 confirmation="assumed"):
        rng = np.random.default_rng(123)
        n1 = n1_small if n1_small is not None else n1
        if lognormal:
            values0 = rng.lognormal(0.0, 1.0, n0)
            values1 = rng.lognormal(0.6, 1.0, n1)
        else:
            values0 = rng.normal(0.0, 1.0, n0)
            values1 = rng.normal(mean1, 1.0, n1)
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
        independence = detect_independence(loaded, context, confirmation)
        return temp_dir, loaded, context, flow, independence

    def _build(self, n0=300, n1=200, mean1=1.0, lognormal=False, n1_small=None,
               confirmation="assumed"):
        temp_dir, loaded, context, flow, independence = self._dataset(
            n0, n1, mean1, lognormal, n1_small, confirmation
        )
        result = run_mean_diff(
            loaded, context, "target", "income", flow, independence,
            MeanOptions(bootstrap=200, seed=42),
        )
        return temp_dir, result

    def _prepare(self, n0=300, n1=200, mean1=1.0, lognormal=False, confirmation="assumed"):
        temp_dir, loaded, context, flow, independence = self._dataset(
            n0, n1, mean1, lognormal, None, confirmation
        )
        prepared = prepare_mean_diff(
            loaded, context, "target", "income", flow, independence,
            MeanOptions(seed=42, use_llm=False),
        )
        return temp_dir, prepared

    def test_end_to_end(self):
        temp_dir, result = self._build()
        try:
            self.assertEqual(result.status, "verified")
            self.assertIsNotNone(result.result)
            self.assertLess(result.result.p_value, 0.05)
            self.assertEqual(result.method.method, "welch_t")
            for key in ("test", "estimate", "descriptive", "preconditions", "sample_flow", "boundary"):
                self.assertIn(key, result.blocks)
            self.assertGreater(result.result.effect_sizes[0].value, 0)
        finally:
            temp_dir.cleanup()

    def test_skew_selects_permutation(self):
        temp_dir, result = self._build(lognormal=True)
        try:
            self.assertEqual(result.method.method, "permutation_mean")
        finally:
            temp_dir.cleanup()

    def test_small_group_blocked(self):
        temp_dir, result = self._build(n1_small=3)
        try:
            self.assertEqual(result.status, "blocked")
            self.assertIsNone(result.result)
            self.assertIsNone(result.blocks.get("test"))
        finally:
            temp_dir.cleanup()

    def test_independence_no_block(self):
        temp_dir, result = self._build(confirmation="confirmed_not_independent")
        try:
            self.assertNotEqual(result.status, "blocked")
            self.assertIsNotNone(result.result)
            independence = next(
                item for item in result.preconditions if item.id == "pre_independence"
            )
            self.assertEqual(independence.verdict, "warn")
        finally:
            temp_dir.cleanup()

    def test_prepare_execute(self):
        temp_dir, prepared = self._prepare()
        try:
            self.assertIsNotNone(prepared.method)
            self.assertEqual(prepared.bootstrap_B, 1000)
            result = execute_mean_diff(prepared)
            self.assertEqual(result.status, "verified")
            self.assertIsNotNone(result.result)
        finally:
            temp_dir.cleanup()

    def test_permutation_choice(self):
        temp_dir, prepared = self._prepare(lognormal=True)
        try:
            self.assertEqual(prepared.method.method, "permutation_mean")
            faster = apply_permutation_choice(prepared, True)
            self.assertEqual(faster.method, "welch_t")
            self.assertEqual(faster.source, "user")
            self.assertIn("放弃置换", faster.deviation_reason or "")
            keep = apply_permutation_choice(prepared, False)
            self.assertEqual(keep.method, "permutation_mean")
        finally:
            temp_dir.cleanup()

    def test_adapter_fallback(self):
        temp_dir, prepared = self._prepare()
        try:
            with patch("stat_agent.mean_card._run_adapter", side_effect=RuntimeError("boom")):
                result = execute_mean_diff(prepared)
            self.assertEqual(result.execution_source, "fallback")
            self.assertEqual(result.result.effect_sizes, [])
            self.assertTrue(any("adapter" in item for item in result.result.warnings))
        finally:
            temp_dir.cleanup()

    def test_report_sections(self):
        temp_dir, result = self._build()
        try:
            report = render_report(result)
            self.assertIn("## 3. 检验结果", report)
            self.assertIn("## 4. 效应量", report)
            self.assertIn("## 7. 结论与边界", report)
            self.assertIn("Welch t", report)
        finally:
            temp_dir.cleanup()

    def test_evidence_files(self):
        temp_dir, result = self._build()
        try:
            out_dir = Path(temp_dir.name) / "evidence"
            paths = write_evidence(result, out_dir)
            for path in paths.values():
                self.assertTrue(path.exists())
            data = json.loads(paths["evidence"].read_text(encoding="utf-8"))
            self.assertEqual(data["card_id"], "mean_diff_2group")
            self.assertEqual(data["status"], "verified")
            self.assertIn("method_card", data)
            self.assertIn("analysis_context", data)
            self.assertEqual(data["analysis_context"]["variable"], "income")
            self.assertIn("analysis_sample", data)
            self.assertEqual(data["run_status"], "ok")
        finally:
            temp_dir.cleanup()


class StatsTest(unittest.TestCase):
    def test_welch_significant(self):
        rng = np.random.default_rng(7)
        a = rng.normal(0.0, 1.0, 300)
        b = rng.normal(0.8, 1.0, 300)
        result = stats.welch_t(a, b)
        self.assertLess(result["p_value"], 0.05)
        self.assertLess(result["estimate"], 0)
        self.assertLess(result["ci_high"], 0)

    def test_permutation_significant(self):
        rng = np.random.default_rng(7)
        a = rng.normal(0.0, 1.0, 100)
        b = rng.normal(0.8, 1.0, 100)
        result = stats.permutation_mean_test(a, b, B=300, seed=7)
        self.assertLess(result["p_value"], 0.05)

    def test_progress_callback(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0.0, 1.0, 100)
        b = rng.normal(0.3, 1.0, 100)
        calls = []
        stats.permutation_mean_test(
            a, b, B=60, seed=7,
            progress_callback=lambda stage, done, total: calls.append((stage, done, total)),
        )
        self.assertTrue(calls)
        self.assertEqual(calls[-1], ("permutation", 60, 60))

        calls.clear()
        stats.bootstrap_effect_cis(
            a, b, B=60, seed=7,
            progress_callback=lambda stage, done, total: calls.append((stage, done, total)),
        )
        self.assertTrue(calls)
        self.assertEqual(calls[-1], ("bootstrap", 60, 60))

    def test_auc_direction(self):
        rng = np.random.default_rng(7)
        a = rng.normal(1.0, 1.0, 200)
        b = rng.normal(0.0, 1.0, 200)
        effect = stats.auc(a, b, B=100, seed=7)
        self.assertGreater(effect.value, 0.5)

    def test_bootstrap_effect_cis(self):
        rng = np.random.default_rng(7)
        a = rng.normal(1.0, 1.0, 100)
        b = rng.normal(0.0, 1.0, 100)
        combined = stats.bootstrap_effect_cis(a, b, B=100, seed=7)
        self.assertLess(combined["mean_diff"][0], combined["mean_diff"][1])
        self.assertGreater(combined["hedges_g_value"], 0)
        self.assertGreater(combined["auc_value"], 0.5)
        self.assertIsNotNone(combined["hedges_g"][0])
        self.assertIsNotNone(combined["auc"][0])
        self.assertEqual(combined["valid_counts"]["mean_diff"], 100)


class BootstrapPolicyTest(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(resolve_bootstrap(MeanOptions(), 4804), (1000, "default"))
        self.assertEqual(resolve_bootstrap(MeanOptions(), 60000), (500, "capped_large_n"))
        self.assertEqual(
            resolve_bootstrap(MeanOptions(bootstrap=2000), 60000), (2000, "user")
        )
        with self.assertRaises(ValueError):
            resolve_bootstrap(MeanOptions(bootstrap=100), 4804)


if __name__ == "__main__":
    unittest.main()
