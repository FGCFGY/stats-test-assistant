# -*- coding: utf-8 -*-
"""关系卡 agent1 选方法的测试：白名单、参数注入、校验失败重试与回退。"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from stat_agent.cards.corr_two_vars.ai import (
    agent1_select_corr_method,
    agent4_explain_corr,
)
from stat_agent.cards.corr_two_vars.card import CorrOptions, prepare_corr, run_corr
from stat_agent.cards.corr_two_vars.facts import build_corr_facts
from stat_agent.cards.corr_two_vars.rules import BOUNDARY_ITEMS
from types import SimpleNamespace


def _facts(n: int = 200, seed: int = 31, skew: bool = False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 0.6 * x + rng.normal(size=n)
    if skew:
        x = np.exp(x)
        y = 0.5 * x + rng.normal(size=n)
    return build_corr_facts(
        x, y, x_name="x", y_name="y", x_type="continuous", y_type="continuous", n_total=n
    )


def _reply(**overrides) -> str:
    payload = {
        "method": "spearman",
        "params": {"alpha": 0.05, "tail": "two-sided"},
        "why": "数据偏态明显，秩相关更稳。",
        "fact_refs": ["pair_n", "skewness"],
        "deviation_reason": None,
    }
    payload.update(overrides)
    return json.dumps(payload)


class Agent1CorrTest(unittest.TestCase):
    def test_valid_reply_returns_selection(self) -> None:
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=_reply()
        ):
            selection = agent1_select_corr_method(_facts(skew=True), [])
        self.assertIsNotNone(selection)
        self.assertEqual(selection.method, "spearman")
        self.assertEqual(selection.source, "agent1")
        self.assertNotIn("B", selection.params)

    def test_permutation_gets_system_params(self) -> None:
        reply = _reply(method="permutation_corr", params={"alpha": 0.05}, fact_refs=["pair_n"])
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=reply
        ):
            selection = agent1_select_corr_method(_facts(), [])
        self.assertEqual(selection.method, "permutation_corr")
        self.assertEqual(selection.params["B"], 1000)
        self.assertEqual(selection.params["seed"], 42)

    def test_invalid_then_valid_retries(self) -> None:
        bad = _reply(method="pearson")  # 偏态数据下选 pearson 且无 deviation_reason
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", side_effect=[bad, _reply()]
        ) as chat:
            selection = agent1_select_corr_method(_facts(skew=True), [])
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(selection.method, "spearman")

    def test_always_invalid_returns_none(self) -> None:
        bad = _reply(method="not_allowed")
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=bad
        ) as chat:
            selection = agent1_select_corr_method(_facts(), [])
        self.assertIsNone(selection)
        self.assertEqual(chat.call_count, 2)

    def test_pearson_with_deviation_reason_accepted(self) -> None:
        reply = _reply(method="pearson", deviation_reason="坚持看线性关系。")
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=reply
        ):
            selection = agent1_select_corr_method(_facts(skew=True), [])
        self.assertEqual(selection.method, "pearson")
        self.assertEqual(selection.deviation_reason, "坚持看线性关系。")

    def test_spearman_needs_ten_pairs(self) -> None:
        reply = _reply()
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=reply
        ):
            selection = agent1_select_corr_method(_facts(n=8, skew=True), [])
        self.assertIsNone(selection)

    def test_formal_alpha_is_not_overridden_by_model(self) -> None:
        reply = _reply(params={"alpha": 0.10, "tail": "two-sided"})
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=reply
        ):
            selection = agent1_select_corr_method(_facts(), [], alpha=0.05)
        self.assertEqual(selection.params["alpha"], 0.05)


class Agent4CorrTest(unittest.TestCase):
    def _run(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=200)
        y = 0.6 * x + rng.normal(size=200)
        context = SimpleNamespace(
            columns=[
                SimpleNamespace(name="x", inferred_type="continuous"),
                SimpleNamespace(name="y", inferred_type="continuous"),
            ]
        )
        prepared = prepare_corr(pd.DataFrame({"x": x, "y": y}), context, "x", "y")
        return prepared, run_corr(prepared)

    def test_template_explanation_has_fact_and_boundary_refs(self) -> None:
        _, run = self._run()
        self.assertEqual(run.explanation["source"], "template")
        self.assertTrue(run.explanation["fact_refs"])
        self.assertTrue(run.explanation["boundary_refs"])

    def test_agent4_output_accepted(self) -> None:
        prepared, run = self._run()
        reply = json.dumps({
            "text": "本次使用 Pearson 相关检验两变量的线性关系；相关不等于因果，结论需结合样本与业务判断。",
            "fact_refs": ["pair_n", "pearson_r"],
            "boundary_refs": ["no_causality", "linear_vs_monotonic"],
        })
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=reply
        ):
            explanation = agent4_explain_corr(
                prepared.facts,
                run.test,
                run.blocks,
                run.method_card,
                run.explanation,
                BOUNDARY_ITEMS,
            )
        self.assertIsNotNone(explanation)
        self.assertEqual(explanation["source"], "agent4")

    def test_agent4_rejects_fabricated_number(self) -> None:
        prepared, run = self._run()
        reply = json.dumps({
            "text": "本次成对样本 12345，相关系数 0.99。",
            "fact_refs": ["pair_n"],
            "boundary_refs": ["no_causality"],
        })
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=reply
        ):
            explanation = agent4_explain_corr(
                prepared.facts,
                run.test,
                run.blocks,
                run.method_card,
                run.explanation,
                BOUNDARY_ITEMS,
                max_attempts=1,
            )
        self.assertIsNone(explanation)


class PrepareWithLLMTest(unittest.TestCase):
    def _context(self):
        return SimpleNamespace(
            columns=[
                SimpleNamespace(name="x", inferred_type="continuous"),
                SimpleNamespace(name="y", inferred_type="continuous"),
            ]
        )

    def _frame(self, skew: bool = False):
        import pandas as pd

        rng = np.random.default_rng(33)
        x = rng.normal(size=200)
        y = 0.6 * x + rng.normal(size=200)
        if skew:
            x = np.exp(x)
            y = 0.5 * x + rng.normal(size=200)
        return pd.DataFrame({"x": x, "y": y})

    def test_prepare_uses_agent1_selection(self) -> None:
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=_reply()
        ):
            prepared = prepare_corr(
                self._frame(), self._context(), "x", "y", CorrOptions(use_llm=True)
            )
        self.assertEqual(prepared.method.source, "agent1")
        self.assertEqual(prepared.method.method, "spearman")

    def test_prepare_falls_back_when_ai_fails(self) -> None:
        from stat_agent import llm_client

        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat",
            side_effect=llm_client.LLMError("boom"),
        ):
            prepared = prepare_corr(
                self._frame(), self._context(), "x", "y", CorrOptions(use_llm=True)
            )
        self.assertEqual(prepared.method.source, "rule")
        self.assertIn("AI 不可用", prepared.method.why)

    def test_user_override_wins_over_agent1(self) -> None:
        with patch(
            "stat_agent.cards.corr_two_vars.ai.llm_client.chat", return_value=_reply()
        ):
            prepared = prepare_corr(
                self._frame(),
                self._context(),
                "x",
                "y",
                CorrOptions(use_llm=True, method="pearson"),
            )
        self.assertEqual(prepared.method.method, "pearson")
        self.assertEqual(prepared.method.source, "user")
        self.assertIn("AI 选的", prepared.method.deviation_reason)


if __name__ == "__main__":
    unittest.main()
