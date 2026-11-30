# -*- coding: utf-8 -*-
"""第一张切片的单元测试。"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stat_agent import cli, stats
from stat_agent.data_layer import (
    _match_value,
    analysis_mask,
    apply_sentinel_to_missing,
    build_context,
    build_sample_flow,
    count_duplicate_rows,
    detect_independence,
    drop_duplicate_rows,
    drop_exact_duplicates,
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
from stat_agent.panel import (
    MEAN_DIFF_PANEL_SPEC,
    PanelCaliber,
    build_panel_facts,
    build_panel_run,
    build_panel_sample,
)
from stat_agent.report import render_report


class DataPreprocessingTest(unittest.TestCase):
    def test_drop_exact_duplicates(self):
        frame = pd.DataFrame({
            "a": [1, 1, 2, 2],
            "b": ["x", "x", "y", "z"],
        })
        cleaned, removed = drop_exact_duplicates(frame)
        self.assertEqual(removed, 1)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(list(cleaned.index), [0, 1, 2])

    def test_no_duplicates(self):
        frame = pd.DataFrame({"a": [1, 2, 3]})
        cleaned, removed = drop_exact_duplicates(frame)
        self.assertEqual(removed, 0)
        self.assertEqual(len(cleaned), 3)

    def test_duplicates_ignoring_id_column(self):
        frame = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "a": [1, 1, 2, 3],
            "b": ["x", "x", "y", "z"],
        })
        self.assertEqual(count_duplicate_rows(frame), 0)
        self.assertEqual(count_duplicate_rows(frame, ["id"]), 1)
        cleaned, removed = drop_duplicate_rows(frame, ["id"])
        self.assertEqual(removed, 1)
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(list(cleaned["id"]), [1, 3, 4])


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

    def test_time_named_count_is_not_datetime(self):
        values = ([0, 1, 2, 3, 5, 7, 10] * 20)
        name = "NumberOfTime30-59DaysPastDueNotWorse"
        self.assertEqual(infer_type(_series(values), name), "count")

    def test_datetime_string_still_detected(self):
        values = ["2024-01-01", "2024-02-01", "2024-03-01"] * 10
        self.assertEqual(infer_type(_series(values), "申请日期"), "datetime")

    def test_type_override_source(self):
        df = pd.DataFrame({
            "target": [0, 1, 0, 1, 0, 1],
            "amount": [1, 2, 3, 4, 5, 6],
        })
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "demo.csv"
            df.to_csv(path, index=False)
            context = build_context(
                df,
                path,
                type_overrides={"amount": "count"},
                type_override_sources={"amount": "llm"},
            )
        profile = next(item for item in context.columns if item.name == "amount")
        self.assertEqual(profile.auto_type, "continuous")
        self.assertEqual(profile.inferred_type, "count")
        self.assertEqual(profile.type_source, "llm")
        self.assertEqual(context.type_override_sources, {"amount": "llm"})


class SentinelConfigTest(unittest.TestCase):
    def test_disabled_by_default(self):
        config = SentinelConfig(global_codes=(0, 96, 98, -1))
        self.assertEqual(config.codes_for("Income"), ())

    def test_enabled_returns_codes(self):
        config = SentinelConfig(global_codes=(0, 96, 98, -1), enabled=True)
        self.assertEqual(config.codes_for("Income"), (0, 96, 98, -1))

    def test_column_override_can_disable(self):
        config = SentinelConfig(
            global_codes=(96, 98), overrides={"Income": []}, enabled=True
        )
        self.assertEqual(config.codes_for("Income"), ())
        self.assertEqual(config.codes_for("Age"), (96, 98))


class DataMaskConsistencyTest(unittest.TestCase):
    def _frame(self):
        return pd.DataFrame({
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
            "variable": [1.0, 2.0, None, 4.0, 96.0, 6.0, 7.0, 8.0],
            "group": ["a", "a", "a", "a", "b", "b", "b", "b"],
        })

    def test_mask_matches_sample_flow(self):
        frame = self._frame()
        config = SentinelConfig(global_codes=(96,), enabled=True)
        mask = analysis_mask(frame, "target", "group", "variable", config)
        flow = build_sample_flow(frame, "target", "group", "variable", config)
        self.assertEqual(int(mask.sum()), flow.n_analysis)
        self.assertEqual(flow.n_analysis, 6)
        self.assertEqual(sum(flow.group_n.values()), flow.n_analysis)

    def test_group_equals_target(self):
        frame = self._frame()
        config = SentinelConfig(global_codes=(96,), enabled=True)
        mask = analysis_mask(frame, "target", "target", "variable", config)
        flow = build_sample_flow(frame, "target", "target", "variable", config)
        self.assertEqual(int(mask.sum()), flow.n_analysis)
        self.assertEqual(flow.n_analysis, 6)

    def test_sentinel_disabled_keeps_value(self):
        frame = self._frame()
        config = SentinelConfig(enabled=False)
        mask = analysis_mask(frame, "target", "group", "variable", config)
        self.assertEqual(int(mask.sum()), 7)

    def test_sample_flow_dedup_and_missing_split(self):
        frame = self._frame()
        config = SentinelConfig(global_codes=(96,), enabled=True)
        flow = build_sample_flow(
            frame,
            "target",
            "group",
            "variable",
            config,
            n_total_raw=10,
            dedup_mode="drop",
            duplicate_id_column="id",
            excluded_duplicates=2,
        )
        self.assertEqual(flow.n_total_raw, 10)
        self.assertEqual(flow.duplicate_mode, "drop")
        self.assertEqual(flow.duplicate_id_column, "id")
        self.assertEqual(flow.excluded_duplicates, 2)
        self.assertEqual(flow.excluded_variable_missing_native, 1)
        self.assertEqual(flow.excluded_variable_missing_sentinel, 1)
        self.assertEqual(flow.excluded_variable_missing_total, 2)
        self.assertEqual(flow.excluded_variable_missing, 1)
        self.assertEqual(flow.excluded_sentinel, 1)
        self.assertEqual(flow.sentinel_converted, {"variable": 1})

    def test_apply_sentinel_to_missing(self):
        frame = pd.DataFrame({
            "x": [1.0, 96.0, 3.0],
            "y": ["a", "b", "c"],
        })
        config = SentinelConfig(global_codes=(96,), enabled=True)
        converted, counts = apply_sentinel_to_missing(frame, config, ["x"])
        self.assertEqual(counts, {"x": 1})
        self.assertTrue(pd.isna(converted.loc[1, "x"]))
        self.assertEqual(frame.loc[1, "x"], 96.0)


class PreprocessConfigTest(unittest.TestCase):
    def _context(self, path, **kwargs):
        frame, _ = load_csv(path)
        return build_context(frame, path, "target", 1, **kwargs)

    def _write(self, tmp):
        path = Path(tmp) / "demo.csv"
        pd.DataFrame({
            "target": [0, 1, 0, 1],
            "income": [1.0, 2.0, 3.0, 4.0],
            "group": ["a", "a", "b", "b"],
        }).to_csv(path, index=False)
        return path

    def test_dataset_instance_id_stable_and_config_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp)
            base = self._context(
                path,
                sentinel_config=SentinelConfig(enabled=False),
                dedup_mode="drop",
                duplicate_id_column=None,
                excluded_duplicates=1,
                n_total_raw=4,
            )
            same = self._context(
                path,
                sentinel_config=SentinelConfig(enabled=False),
                dedup_mode="drop",
                duplicate_id_column=None,
                excluded_duplicates=1,
                n_total_raw=4,
            )
            self.assertEqual(base.dataset_instance_id, same.dataset_instance_id)
            self.assertEqual(len(base.dataset_instance_id), 16)
            self.assertEqual(base.data_rules_version, "v0.2-draft")
            self.assertEqual(base.preprocess_config.dedup_mode, "drop")
            self.assertEqual(base.n_total_raw, 4)
            self.assertEqual(base.n_after_a, 4)
            self.assertEqual(base.excluded_duplicates, 1)

            kept = self._context(
                path,
                sentinel_config=SentinelConfig(enabled=False),
                dedup_mode="keep",
                excluded_duplicates=0,
                n_total_raw=4,
            )
            self.assertNotEqual(base.dataset_instance_id, kept.dataset_instance_id)

            sentinel = self._context(
                path,
                sentinel_config=SentinelConfig(global_codes=(96,), enabled=True),
                dedup_mode="drop",
                excluded_duplicates=1,
                n_total_raw=4,
            )
            self.assertNotEqual(base.dataset_instance_id, sentinel.dataset_instance_id)

            typed = self._context(
                path,
                sentinel_config=SentinelConfig(enabled=False),
                dedup_mode="drop",
                excluded_duplicates=1,
                n_total_raw=4,
                type_overrides={"income": "categorical"},
            )
            self.assertNotEqual(base.dataset_instance_id, typed.dataset_instance_id)

    def test_counts_do_not_change_instance_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp)
            first = self._context(
                path,
                sentinel_config=SentinelConfig(enabled=False),
                dedup_mode="drop",
                excluded_duplicates=1,
                n_total_raw=4,
            )
            second = self._context(
                path,
                sentinel_config=SentinelConfig(enabled=False),
                dedup_mode="drop",
                excluded_duplicates=2,
                n_total_raw=5,
            )
            self.assertEqual(first.dataset_instance_id, second.dataset_instance_id)


class TargetMissingTest(unittest.TestCase):
    def _prepared(self, values):
        frame = pd.DataFrame({
            "target": values,
            "income": np.arange(len(values), dtype=float),
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "target_missing.csv"
            frame.to_csv(path, index=False)
            loaded, _ = load_csv(path)
            config = SentinelConfig(enabled=False)
            context = build_context(loaded, path, "target", 1, config)
            flow = build_sample_flow(
                loaded, "target", "target", "income", config
            )
            independence = detect_independence(loaded, context, "assumed")
            return prepare_mean_diff(
                loaded,
                context,
                "target",
                "income",
                flow,
                independence,
                MeanOptions(seed=42, use_llm=False),
            )

    def test_target_missing_40_percent_blocks(self):
        prepared = self._prepared([0, 0, 1, 1] + [None] * 6)
        self.assertIsNotNone(prepared.block_reason)
        self.assertIn("目标缺失", prepared.block_reason)
        result = execute_mean_diff(prepared)
        self.assertEqual(result.status, "blocked")

    def test_target_missing_20_percent_warns_without_blocking(self):
        prepared = self._prepared([0] * 20 + [1] * 20 + [None] * 10)
        self.assertIsNone(prepared.block_reason)
        preconditions = {item.id: item for item in prepared.preconditions}
        self.assertEqual(preconditions["pre_target_missing"].verdict, "warn")


class PanelSpecTest(unittest.TestCase):
    def test_mean_diff_spec(self):
        spec = MEAN_DIFF_PANEL_SPEC
        self.assertEqual(spec.card_id, "mean_diff_2group")
        self.assertEqual(len(spec.missing_options), 4)
        self.assertEqual(len(spec.outlier_options), 3)
        self.assertEqual(spec.signature()["iqr_multiplier"], 1.5)
        spec.validate_caliber(PanelCaliber())
        with self.assertRaises(ValueError):
            spec.validate_caliber(PanelCaliber(missing="bad"))


class PanelSampleTest(unittest.TestCase):
    def _dataset(self, extreme=False):
        frame = pd.DataFrame({
            "target": [0] * 20 + [1] * 20,
            "income": [float(i) for i in range(40)],
        })
        frame.loc[5, "income"] = np.nan
        frame.loc[25, "income"] = 96.0
        if extreme:
            frame.loc[10, "income"] = 1000.0
        temp_dir = tempfile.TemporaryDirectory()
        path = Path(temp_dir.name) / "panel.csv"
        frame.to_csv(path, index=False)
        loaded, _ = load_csv(path)
        config = SentinelConfig(global_codes=(96,), enabled=True)
        context = build_context(loaded, path, "target", 1, config)
        flow = build_sample_flow(loaded, "target", "target", "income", config)
        independence = detect_independence(loaded, context, "assumed")
        prepared = prepare_mean_diff(
            loaded, context, "target", "income", flow, independence,
            MeanOptions(seed=42, use_llm=False),
        )
        return temp_dir, loaded, context, prepared

    def _build(self):
        temp_dir, loaded, context, prepared = self._dataset()
        panel = build_panel_sample(loaded, context, "target", "income", prepared)
        return temp_dir, context, prepared, panel

    def _panel(self, caliber, extreme=False):
        temp_dir, loaded, context, prepared = self._dataset(extreme)
        panel = build_panel_sample(
            loaded, context, "target", "income", prepared, caliber=caliber
        )
        return temp_dir, prepared, panel

    def test_default_panel_sample_matches_formal(self):
        temp_dir, context, prepared, panel = self._build()
        try:
            self.assertIsNotNone(panel)
            self.assertTrue(panel.is_default)
            self.assertEqual(panel.card_id, "mean_diff_2group")
            self.assertEqual(panel.dataset_instance_id, context.dataset_instance_id)
            self.assertEqual(panel.n_after, len(prepared.a) + len(prepared.b))
            np.testing.assert_array_equal(panel.a, prepared.a)
            np.testing.assert_array_equal(panel.b, prepared.b)
            self.assertEqual(panel.excluded_missing, 2)
            self.assertEqual(panel.sentinel_converted, {"income": 1})
            self.assertEqual(len(panel.panel_sample_id), 16)
        finally:
            temp_dir.cleanup()

    def test_missing_mean_fill(self):
        temp_dir, prepared, panel = self._panel(PanelCaliber(missing="mean"))
        try:
            self.assertFalse(panel.is_default)
            self.assertEqual(panel.imputed, 2)
            self.assertEqual(panel.n_after, 40)
            self.assertFalse(np.isnan(panel.a).any())
            self.assertFalse(np.isnan(panel.b).any())
        finally:
            temp_dir.cleanup()

    def test_outlier_iqr(self):
        temp_dir, prepared, panel = self._panel(
            PanelCaliber(outlier="iqr"), extreme=True
        )
        try:
            self.assertEqual(panel.outliers_removed, 1)
            self.assertEqual(panel.n_after, 37)
            self.assertLess(max(panel.a.max(), panel.b.max()), 1000.0)
        finally:
            temp_dir.cleanup()

    def test_outlier_winsorize(self):
        temp_dir, prepared, panel = self._panel(
            PanelCaliber(outlier="winsorize"), extreme=True
        )
        try:
            self.assertGreaterEqual(panel.outliers_winsorized, 1)
            self.assertEqual(panel.n_after, 38)
            self.assertLess(max(panel.a.max(), panel.b.max()), 1000.0)
        finally:
            temp_dir.cleanup()

    def test_empirical_fill_reproducible(self):
        temp_dir, loaded, context, prepared = self._dataset()
        try:
            caliber = PanelCaliber(missing="empirical", seed=7)
            first = build_panel_sample(
                loaded, context, "target", "income", prepared, caliber=caliber
            )
            second = build_panel_sample(
                loaded, context, "target", "income", prepared, caliber=caliber
            )
            self.assertEqual(first.imputed, 2)
            np.testing.assert_array_equal(first.a, second.a)
            np.testing.assert_array_equal(first.b, second.b)
        finally:
            temp_dir.cleanup()

    def test_invalid_caliber(self):
        temp_dir, loaded, context, prepared = self._dataset()
        try:
            with self.assertRaises(ValueError):
                build_panel_sample(
                    loaded,
                    context,
                    "target",
                    "income",
                    prepared,
                    caliber=PanelCaliber(missing="bad"),
                )
        finally:
            temp_dir.cleanup()

    def test_panel_facts_and_run_use_panel_sample(self):
        temp_dir, prepared, panel = self._panel(PanelCaliber(missing="mean"))
        try:
            facts = build_panel_facts(panel, prepared)
            self.assertEqual(facts.group1["n"], 20)
            report = build_panel_run(panel, prepared, facts)
            self.assertEqual(len(report.methods), 3)
            self.assertTrue(
                all(m.n1 == 20 and m.n2 == 20 for m in report.methods)
            )
        finally:
            temp_dir.cleanup()

    def test_panel_run_default_uses_formal_sample(self):
        temp_dir, context, prepared, panel = self._build()
        try:
            report = build_panel_run(panel, prepared)
            self.assertEqual(len(report.methods), 3)
            self.assertTrue(
                all(
                    m.n1 == len(prepared.a) and m.n2 == len(prepared.b)
                    for m in report.methods
                )
            )
        finally:
            temp_dir.cleanup()

    def test_blocked_formal_returns_none(self):
        class Prepared:
            block_reason = "blocked"
            method = None

        self.assertIsNone(
            build_panel_sample(pd.DataFrame(), None, "group", "x", Prepared())
        )


class PositiveMatchTest(unittest.TestCase):
    def test_numeric_and_string_equivalence(self):
        self.assertEqual(_match_value([0.0, 1.0], "1"), 1.0)
        self.assertEqual(_match_value([1, 0], "1.0"), 1)
        self.assertEqual(_match_value(["no", "yes"], "yes"), "yes")


class CliBlockedTest(unittest.TestCase):
    def test_blocked_target_missing_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blocked.csv"
            pd.DataFrame({
                "target": [0, 0, 1, 1] + [None] * 6,
                "income": np.arange(10, dtype=float),
            }).to_csv(path, index=False)
            output = io.StringIO()
            with redirect_stdout(output):
                code = cli.main([
                    "--data", str(path),
                    "--target", "target",
                    "--positive", "1",
                    "--variable", "income",
                    "--no-llm",
                    "--out", str(Path(tmp) / "out"),
                ])
            text = output.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("已阻断", text)
            self.assertNotIn("报告：", text)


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
            self.assertIn("哨兵转缺失排除", report)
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
            self.assertIn("dataset_instance_id", data["analysis_context"])
            self.assertIn("preprocess_config", data["analysis_context"])
            self.assertEqual(
                data["analysis_context"]["preprocess_config"]["dedup_mode"], "keep"
            )
            self.assertEqual(
                data["analysis_context"]["data_rules_version"], "v0.2-draft"
            )
            self.assertIn("analysis_sample", data)
            self.assertIn("excluded_duplicates", data["analysis_sample"])
            self.assertIn(
                "excluded_variable_missing_native", data["analysis_sample"]
            )
            self.assertIn(
                "excluded_variable_missing_sentinel", data["analysis_sample"]
            )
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
