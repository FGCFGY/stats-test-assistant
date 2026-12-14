# -*- coding: utf-8 -*-
"""单组比例卡 prepare 层的契约测试：事实、前提、事件水平与退化场景。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from stat_agent import cards
from stat_agent.cards.prop_one_group import card as prop_card
from stat_agent.cards.prop_one_group.facts import build_levels
from stat_agent.cards.prop_one_group.rules import BOUNDARY_ITEMS


def _context(
    column_type: str = "binary",
    n_total_raw: int = 100,
    excluded_duplicates: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        columns=[SimpleNamespace(name="event", inferred_type=column_type)],
        n_total_raw=n_total_raw,
        n_total=n_total_raw,
        excluded_duplicates=excluded_duplicates,
    )


def _precondition(prepared, precondition_id: str):
    return next(item for item in prepared.preconditions if item.id == precondition_id)


class PropSpecTest(unittest.TestCase):
    def test_spec_metadata(self) -> None:
        spec = cards.get_card("prop_one_group")
        self.assertEqual(spec.intent, "risk")
        self.assertEqual(spec.card_type, "estimate")
        self.assertEqual(spec.version, "v0.3")
        self.assertEqual(prop_card.CARD_VERSION, spec.version)
        self.assertEqual(set(spec.methods), {"wilson", "clopper_pearson"})
        self.assertTrue(spec.supports_panel)
        roles = {role.name: role for role in spec.input_roles}
        self.assertEqual(set(roles), {"column"})
        self.assertIn("binary", roles["column"].types)
        self.assertEqual(
            set(spec.boundary_refs),
            {item_id for item_id, _ in BOUNDARY_ITEMS},
        )


class LevelsTest(unittest.TestCase):
    def test_levels_are_stable_and_indexed(self) -> None:
        levels = build_levels(pd.Series([1, 0, 0, 1, None]))
        self.assertEqual([item["value"] for item in levels], [0, 1])
        self.assertEqual([item["index"] for item in levels], [0, 1])
        self.assertEqual([item["count"] for item in levels], [2, 2])

    def test_binary_domain_adds_unobserved_level(self) -> None:
        levels = build_levels(pd.Series([0, 0, 0]), binary_domain=True)
        self.assertEqual([item["value"] for item in levels], [0, 1])
        self.assertEqual([item["count"] for item in levels], [3, 0])


class PreparePropTest(unittest.TestCase):
    def test_clean_data_prepares_wilson(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = prop_card.prepare_prop(df, _context(), "event", 1)
        self.assertFalse(prepared.blocked)
        self.assertEqual(prepared.method.method, "wilson")
        self.assertEqual(prepared.facts.n_analysis, 100)
        self.assertEqual(prepared.facts.events, 20)
        self.assertEqual(prepared.facts.non_events, 80)
        self.assertAlmostEqual(prepared.facts.p_hat, 0.2)
        self.assertEqual(_precondition(prepared, "pre_sample_n").verdict, "pass")
        self.assertEqual(_precondition(prepared, "pre_extreme").verdict, "pass")
        self.assertEqual(_precondition(prepared, "pre_constant").verdict, "pass")

    def test_event_level_swap_flips_proportion(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = prop_card.prepare_prop(df, _context(), "event", 0)
        self.assertFalse(prepared.blocked)
        self.assertEqual(prepared.facts.events, 80)
        self.assertEqual(prepared.facts.non_events, 20)
        self.assertAlmostEqual(prepared.facts.p_hat, 0.8)

    def test_small_n_boundaries(self) -> None:
        cases = [(9, "warn"), (10, "warn"), (29, "warn"), (30, "pass")]
        for n, expected in cases:
            with self.subTest(n=n):
                df = pd.DataFrame({"event": [1] * (n // 2) + [0] * (n - n // 2)})
                prepared = prop_card.prepare_prop(df, _context(), "event", 1)
                self.assertEqual(
                    _precondition(prepared, "pre_sample_n").verdict, expected
                )

    def test_constant_binary_column_is_not_blocked(self) -> None:
        df = pd.DataFrame({"event": [1] * 100})
        prepared = prop_card.prepare_prop(
            df, _context(column_type="constant"), "event", 1
        )
        self.assertFalse(prepared.blocked)
        self.assertEqual([item["value"] for item in prepared.facts.levels], [0, 1])
        self.assertEqual([item["count"] for item in prepared.facts.levels], [0, 100])
        self.assertEqual(prepared.facts.events, 100)
        self.assertAlmostEqual(prepared.facts.p_hat, 1.0)
        self.assertTrue(prepared.facts.is_constant)
        self.assertEqual(_precondition(prepared, "pre_constant").verdict, "warn")

        zero_event = prop_card.prepare_prop(
            df, _context(column_type="constant"), "event", 0
        )
        self.assertEqual(zero_event.facts.events, 0)
        self.assertAlmostEqual(zero_event.facts.p_hat, 0.0)

    def test_all_missing_blocks(self) -> None:
        df = pd.DataFrame({"event": [None] * 100})
        prepared = prop_card.prepare_prop(df, _context(), "event", 0)
        self.assertTrue(prepared.blocked)
        self.assertIn("全缺失", prepared.block_reason)
        self.assertEqual(prepared.facts.n_analysis, 0)

    def test_high_missing_warns(self) -> None:
        df = pd.DataFrame({"event": [1] * 8 + [0] * 32 + [None] * 60})
        prepared = prop_card.prepare_prop(df, _context(), "event", 1)
        self.assertFalse(prepared.blocked)
        self.assertEqual(prepared.facts.n_analysis, 40)
        self.assertAlmostEqual(prepared.facts.missing_rate, 0.6)
        self.assertEqual(_precondition(prepared, "pre_missing").verdict, "warn")
        self.assertIn("50%", _precondition(prepared, "pre_missing").handling)

    def test_extreme_proportion_warns(self) -> None:
        df = pd.DataFrame({"event": [1] * 3 + [0] * 97})
        prepared = prop_card.prepare_prop(df, _context(), "event", 1)
        self.assertEqual(_precondition(prepared, "pre_extreme").verdict, "warn")

    def test_invalid_type_blocks(self) -> None:
        df = pd.DataFrame({"event": [1, 0, 1, 0]})
        prepared = prop_card.prepare_prop(
            df, _context(column_type="continuous"), "event", 1
        )
        self.assertTrue(prepared.blocked)
        self.assertIn("二分类", prepared.block_reason)

    def test_invalid_event_level_raises(self) -> None:
        df = pd.DataFrame({"event": [0, 1, 0, 1]})
        with self.assertRaises(ValueError):
            prop_card.prepare_prop(df, _context(), "event", 2)

    def test_binary_with_three_levels_blocks(self) -> None:
        df = pd.DataFrame({"event": [0, 1, 2, 0]})
        prepared = prop_card.prepare_prop(df, _context(), "event", 1)
        self.assertTrue(prepared.blocked)
        self.assertIn("超过 2 个水平", prepared.block_reason)

    def test_constant_non_binary_blocks(self) -> None:
        df = pd.DataFrame({"event": ["A"] * 10})
        prepared = prop_card.prepare_prop(
            df, _context(column_type="constant"), "event", 0
        )
        self.assertTrue(prepared.blocked)
        self.assertIn("0/1", prepared.block_reason)

    def test_sentinel_split_is_recorded(self) -> None:
        df = pd.DataFrame({"event": [1] * 17 + [0] * 68 + [None] * 15})
        prepared = prop_card.prepare_prop(
            df,
            _context(),
            "event",
            1,
            sample_extra={
                "missing_native": 10,
                "missing_sentinel": 5,
                "sentinel_converted": {"event": 5},
            },
        )
        self.assertFalse(prepared.blocked)
        self.assertEqual(prepared.facts.missing_native, 10)
        self.assertEqual(prepared.facts.missing_sentinel, 5)
        self.assertEqual(prepared.facts.missing_total, 15)
        self.assertIn("哨兵", _precondition(prepared, "pre_missing").handling)

    def test_independence_warning(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = prop_card.prepare_prop(
            df,
            _context(),
            "event",
            1,
            independence={"id_duplicate_rate": 0.02, "has_datetime": False},
        )
        self.assertEqual(_precondition(prepared, "pre_independence").verdict, "warn")

    def test_dedup_meta_is_kept(self) -> None:
        df = pd.DataFrame({"event": [1] * 20 + [0] * 80})
        prepared = prop_card.prepare_prop(
            df,
            _context(n_total_raw=110, excluded_duplicates=10),
            "event",
            1,
        )
        self.assertEqual(prepared.facts.n_total_raw, 110)
        self.assertEqual(prepared.facts.excluded_duplicates, 10)
        self.assertEqual(prepared.facts.n_after_a, 100)


if __name__ == "__main__":
    unittest.main()
