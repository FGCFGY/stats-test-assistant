# -*- coding: utf-8 -*-
"""agent1 / agent4 的受约束调用测试（全部使用 mock，不消耗真实 API）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stat_agent import agents
from stat_agent.data_layer import (
    build_context,
    build_sample_flow,
    detect_independence,
    load_csv,
)
from stat_agent.mean_card import MeanOptions, run_mean_diff
from stat_agent.models import EffectSize, MethodSelection, SentinelConfig, TestResult


def _facts():
    return {
        "group1": {
            "n": 300, "mean": 1.0, "median": 1.0, "sd": 1.0,
            "skewness": 0.1, "outlier_rate": 0.0, "normality_p": 0.5,
            "normality_test": "Shapiro-Wilk",
        },
        "group2": {
            "n": 200, "mean": 0.0, "median": 0.0, "sd": 1.0,
            "skewness": 0.1, "outlier_rate": 0.0, "normality_p": 0.5,
            "normality_test": "Shapiro-Wilk",
        },
        "variance_ratio": 1.0,
        "max_abs_skew": 0.1,
        "max_outlier_rate": 0.0,
        "any_small_sample_non_normal": False,
        "minority_n": 200,
        "minority_share": 0.4,
        "missing_rates": {"group": 0.0, "variable": 0.0},
    }


def _fallback():
    return MethodSelection("welch_t", {"alpha": 0.05, "tail": "two-sided"}, "规则默认", ["group_n"], "rule")


def _result():
    return TestResult(
        method="Welch t",
        estimate=1.0,
        ci_low=0.5,
        ci_high=1.5,
        statistic=4.0,
        df=498.0,
        p_value=0.01,
        effect_sizes=[
            EffectSize("hedges_g", 0.5, 0.2, 0.8),
            EffectSize("auc", 0.7, 0.6, 0.8),
        ],
        n={"group1": 300, "group2": 200},
    )


def _blocks():
    return {
        "test": {"method": "Welch t", "p_value": 0.01, "decision": "拒绝 H0"},
        "estimate": {"estimate": 1.0, "ci": [0.5, 1.5]},
        "descriptive": {"groups": []},
        "sample_flow": {"n_total": 500, "n_analysis": 500},
        "boundary": ["不能说明因果"],
    }


class Agent1Test(unittest.TestCase):
    def test_selects_allowed_method(self):
        response = json.dumps({
            "method": "permutation_mean",
            "params": {"alpha": 0.05, "tail": "two-sided", "B": 500, "seed": 42},
            "why": "两组样本量足够，但用户更关心稳健性。",
            "fact_refs": ["group_n", "skewness"],
            "deviation_reason": None,
        })
        with patch("stat_agent.llm_client.chat", return_value=response):
            selected = agents.agent1_select_method(_facts(), [], _fallback())
        self.assertIsNotNone(selected)
        self.assertEqual(selected.method, "permutation_mean")
        self.assertEqual(selected.source, "agent1")

    def test_rejects_unknown_method(self):
        response = json.dumps({
            "method": "mann_whitney",
            "params": {"alpha": 0.05},
            "why": "随便选一个",
            "fact_refs": ["group_n"],
            "deviation_reason": None,
        })
        with patch("stat_agent.llm_client.chat", return_value=response):
            selected = agents.agent1_select_method(_facts(), [], _fallback())
        self.assertIsNone(selected)

    def test_rejects_student_with_bad_variance(self):
        facts = _facts()
        facts["variance_ratio"] = 3.0
        response = json.dumps({
            "method": "student_t",
            "params": {"alpha": 0.05, "tail": "two-sided"},
            "why": "两组样本量足够，选择等方差。",
            "fact_refs": ["group_n", "variance_ratio"],
            "deviation_reason": None,
        })
        with patch("stat_agent.llm_client.chat", return_value=response):
            selected = agents.agent1_select_method(facts, [], _fallback())
        self.assertIsNone(selected)


class TypeAgentTest(unittest.TestCase):
    def _columns(self):
        return [
            {
                "column": "NumberOfTime30-59DaysPastDueNotWorse",
                "dtype": "int64",
                "auto_type": "count",
                "n_unique": 12,
                "missing_rate": 0.0,
                "sample_values": ["0", "1", "2"],
            },
            {
                "column": "客户备注",
                "dtype": "object",
                "auto_type": "text",
                "n_unique": 100,
                "missing_rate": 0.1,
                "sample_values": ["无", "已联系"],
            },
        ]

    def test_accepts_allowed_types(self):
        response = json.dumps({
            "types": {
                "NumberOfTime30-59DaysPastDueNotWorse": "count",
                "客户备注": "text",
            }
        })
        with patch("stat_agent.llm_client.chat", return_value=response):
            types = agents.agent_type_suggest(self._columns())
        self.assertEqual(types["NumberOfTime30-59DaysPastDueNotWorse"], "count")
        self.assertEqual(types["客户备注"], "text")

    def test_rejects_illegal_type(self):
        response = json.dumps({"types": {"客户备注": "free_text"}})
        with patch("stat_agent.llm_client.chat", return_value=response):
            types = agents.agent_type_suggest(self._columns())
        self.assertIsNone(types)

    def test_llm_error_returns_none(self):
        with patch(
            "stat_agent.llm_client.chat",
            side_effect=agents.llm_client.LLMError("no key"),
        ):
            types = agents.agent_type_suggest(self._columns())
        self.assertIsNone(types)


class Agent4Test(unittest.TestCase):
    def test_accepts_clean_text(self):
        response = json.dumps({
            "text": "两组均值存在差异，具体数值见结果块；本结果不说明因果。",
            "fact_refs": ["group_n"],
            "boundary_refs": ["no_causality"],
        })
        with patch("stat_agent.llm_client.chat", return_value=response):
            explanation = agents.agent4_explain(_result(), _blocks(), _facts(), {})
        self.assertIsNotNone(explanation)
        self.assertEqual(explanation["source"], "agent4")

    def test_rejects_fabricated_number(self):
        response = json.dumps({
            "text": "均值差为 999999，p=0.01，两组差异显著。",
            "fact_refs": ["group_n"],
            "boundary_refs": ["no_causality"],
        })
        with patch("stat_agent.llm_client.chat", return_value=response):
            explanation = agents.agent4_explain(_result(), _blocks(), _facts(), {})
        self.assertIsNone(explanation)


class IntegrationTest(unittest.TestCase):
    def test_mean_card_uses_agents(self):
        rng = np.random.default_rng(123)
        df = pd.DataFrame({
            "target": [0] * 300 + [1] * 200,
            "income": np.concatenate([rng.normal(0, 1, 300), rng.normal(1, 1, 200)]),
        })
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "demo.csv"
            df.to_csv(path, index=False)
            loaded, _ = load_csv(path)
            config = SentinelConfig(global_codes=(96, 98, -1))
            context = build_context(loaded, path, "target", 1, config)
            flow = build_sample_flow(loaded, "target", "target", "income", config)
            independence = detect_independence(loaded, context, "assumed")
            agent1_response = json.dumps({
                "method": "welch_t",
                "params": {"alpha": 0.05, "tail": "two-sided"},
                "why": "两组样本量足够，偏度低，选择 Welch t。",
                "fact_refs": ["group_n", "skewness"],
                "deviation_reason": None,
            })
            agent4_response = json.dumps({
                "text": "两组均值存在差异，具体数值见结果块；本结果不说明因果。",
                "fact_refs": ["group_n"],
                "boundary_refs": ["no_causality"],
            })
            with patch("stat_agent.llm_client.is_configured", return_value=True), \
                 patch("stat_agent.llm_client.chat", side_effect=[agent1_response, agent4_response]):
                result = run_mean_diff(
                    loaded, context, "target", "income", flow, independence,
                    MeanOptions(use_llm=True, bootstrap=200, seed=42),
                )
            self.assertEqual(result.method.source, "agent1")
            self.assertEqual(result.explanation.get("source"), "agent4")


if __name__ == "__main__":
    unittest.main()
