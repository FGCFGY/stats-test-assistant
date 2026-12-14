# -*- coding: utf-8 -*-
"""任务卡注册表的契约测试：元数据完整、按意图可查、与引擎实现同源。"""

from __future__ import annotations

import unittest

from stat_agent import cards, mean_card


class CardRegistryTest(unittest.TestCase):
    def test_mean_card_is_registered(self) -> None:
        spec = cards.get_card("mean_diff_2group")
        self.assertEqual(spec.intent, "compare")
        self.assertEqual(spec.title, "两组均值差异")
        self.assertTrue(spec.supports_panel)

    def test_card_id_is_single_source(self) -> None:
        self.assertEqual(mean_card.CARD_ID, cards.MEAN_DIFF_SPEC.card_id)
        self.assertEqual(mean_card.CARD_VERSION, cards.MEAN_DIFF_SPEC.version)

    def test_method_whitelist_matches_engine(self) -> None:
        spec = cards.get_card("mean_diff_2group")
        self.assertEqual(
            set(spec.methods), {"welch_t", "student_t", "permutation_mean"}
        )
        for method_id in spec.methods:
            self.assertIn(method_id, mean_card.METHOD_LABELS)

    def test_agent1_whitelist_matches_card(self) -> None:
        from stat_agent import agents

        spec = cards.get_card("mean_diff_2group")
        self.assertEqual(set(agents.ALLOWED_METHODS), set(spec.methods))

    def test_input_roles_cover_expected_types(self) -> None:
        spec = cards.get_card("mean_diff_2group")
        roles = {role.name: role for role in spec.input_roles}
        self.assertEqual(set(roles), {"group", "variable"})
        self.assertEqual(roles["group"].types, ("binary",))
        self.assertEqual(set(roles["variable"].types), {"continuous", "count"})
        self.assertTrue(spec.allows("variable", "count"))
        self.assertFalse(spec.allows("variable", "binary"))
        self.assertFalse(spec.allows("unknown_role", "continuous"))

    def test_h0_and_effect_sizes_present(self) -> None:
        spec = cards.get_card("mean_diff_2group")
        self.assertTrue(spec.h0)
        self.assertIn("hedges_g", spec.effect_sizes)
        self.assertIn("no_causality", spec.boundary_refs)
        self.assertTrue(spec.preconditions)

    def test_list_and_filter_by_intent(self) -> None:
        self.assertEqual(len(cards.list_cards()), 3)
        self.assertEqual(len(cards.list_cards("compare")), 1)
        self.assertEqual(len(cards.list_cards("relation")), 1)
        self.assertEqual(len(cards.list_cards("risk")), 1)
        counts = cards.intents_with_cards()
        self.assertEqual(
            set(counts), {"compare", "relation", "risk", "quality"}
        )
        self.assertEqual(counts["compare"], 1)
        self.assertEqual(counts["relation"], 1)
        self.assertEqual(counts["risk"], 1)

    def test_card_type_defaults_to_test(self) -> None:
        self.assertEqual(cards.get_card("mean_diff_2group").card_type, "test")
        self.assertEqual(cards.get_card("corr_two_vars").card_type, "test")

    def test_prop_card_metadata(self) -> None:
        from stat_agent.cards.prop_one_group import card as prop_card

        spec = cards.get_card("prop_one_group")
        self.assertEqual(spec.intent, "risk")
        self.assertEqual(spec.card_type, "estimate")
        self.assertEqual(spec.version, "v0.3")
        self.assertEqual(prop_card.CARD_VERSION, spec.version)
        self.assertEqual(set(spec.methods), {"wilson", "clopper_pearson"})
        roles = {role.name: role for role in spec.input_roles}
        self.assertEqual(set(roles), {"column"})
        self.assertIn("binary", roles["column"].types)
        self.assertTrue(spec.supports_panel)
        self.assertEqual(spec.h0_for(None), spec.h0)

    def test_corr_card_metadata(self) -> None:
        from stat_agent.cards.corr_two_vars import card as corr_card

        spec = cards.get_card("corr_two_vars")
        self.assertEqual(spec.intent, "relation")
        self.assertEqual(spec.title, "两变量相关")
        self.assertEqual(spec.version, "v0.2")
        self.assertEqual(corr_card.CARD_VERSION, spec.version)
        self.assertEqual(
            set(spec.methods), {"pearson", "spearman", "permutation_corr"}
        )
        roles = {role.name: role for role in spec.input_roles}
        self.assertEqual(set(roles), {"x", "y"})
        self.assertEqual(set(roles["x"].types), {"continuous", "count"})
        self.assertFalse(spec.allows("x", "binary"))
        self.assertTrue(spec.supports_panel)

    def test_h0_by_method(self) -> None:
        corr = cards.get_card("corr_two_vars")
        self.assertIn("ρ = 0", corr.h0_for("pearson"))
        self.assertIn("ρ_s = 0", corr.h0_for("spearman"))
        self.assertIn("独立", corr.h0_for("permutation_corr"))
        self.assertEqual(corr.h0_for(None), corr.h0)

        mean = cards.get_card("mean_diff_2group")
        self.assertEqual(mean.h0_for("welch_t"), mean.h0)

    def test_unknown_card_raises(self) -> None:
        with self.assertRaises(ValueError):
            cards.get_card("not-a-card")

    def test_duplicate_registration_raises(self) -> None:
        with self.assertRaises(ValueError):
            cards.register_card(cards.MEAN_DIFF_SPEC)

    def test_unknown_intent_rejected(self) -> None:
        broken = cards.CardSpec(
            card_id="broken_card",
            version="v0",
            intent="clustering",
            title="坏卡",
            question="—",
            input_roles=(),
            h0="—",
            methods=("welch_t",),
            effect_sizes=(),
            preconditions=(),
            boundary_refs=(),
        )
        with self.assertRaises(ValueError):
            cards.register_card(broken)


if __name__ == "__main__":
    unittest.main()
