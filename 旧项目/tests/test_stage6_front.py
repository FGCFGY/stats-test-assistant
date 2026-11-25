# -*- coding: utf-8 -*-
"""阶段 6 前置修复：字符串目标、合法类别、分类列清洗。"""

from __future__ import annotations

import unittest

import pandas as pd

from eda_agent import loader, mapping, stage_service


class Stage6FrontTests(unittest.TestCase):
    def test_binary_candidates_accept_strings(self):
        df = pd.DataFrame({
            "target": ["Yes", "No", "Yes", "No"],
            "three": ["a", "b", "c", "a"],
            "numeric": [0, 1, 0, 1],
        })
        candidates = loader.find_binary_candidates(df)
        self.assertIn("target", candidates)
        self.assertIn("numeric", candidates)
        self.assertNotIn("three", candidates)

    def test_target_mapping_identity(self):
        df = pd.DataFrame({"target": [0, 1, 1, 0]})
        result = loader.suggest_target_mapping(df, "target", use_llm=False)
        self.assertEqual(result["mapping"], {0: 0, 1: 1})
        self.assertEqual(result["source"], "identity")

    def test_target_mapping_keyword(self):
        df = pd.DataFrame({"target": ["Yes", "No", "Yes", "No"]})
        result = loader.suggest_target_mapping(df, "target", use_llm=False)
        self.assertEqual(result["mapping"]["Yes"], 1)
        self.assertEqual(result["mapping"]["No"], 0)
        self.assertEqual(result["source"], "keyword")

    def test_target_mapping_frequency_fallback(self):
        df = pd.DataFrame({"target": ["A", "A", "A", "B"]})
        result = loader.suggest_target_mapping(df, "target", use_llm=False)
        self.assertEqual(result["mapping"]["A"], 0)
        self.assertEqual(result["mapping"]["B"], 1)
        self.assertEqual(result["source"], "frequency")

    def test_apply_target_mapping(self):
        df = pd.DataFrame({"target": ["Yes", "No", None]})
        converted = loader.apply_target_mapping(df, "target", {"Yes": 1, "No": 0})
        self.assertEqual(converted["target"].tolist()[:2], [1, 0])
        self.assertTrue(pd.isna(converted["target"].iloc[2]))

    def test_blank_template_has_categories(self):
        table = mapping.blank_template(["a", "b"])
        self.assertIn("合法类别", table.columns)

    def test_categorical_mask_unknown(self):
        df = pd.DataFrame({"gender": ["M", "F", "X", " M "]})
        mapping_row = {"列名": "gender", "合法类别": "M,F"}
        mask, notes = stage_service.categorical_violation_mask(df, mapping_row)
        self.assertEqual(int(mask.sum()), 1)
        self.assertIn("未知类别", notes)

    def test_categorical_mask_without_categories(self):
        df = pd.DataFrame({"gender": ["M", "F"]})
        mapping_row = {"列名": "gender", "合法类别": ""}
        mask, notes = stage_service.categorical_violation_mask(df, mapping_row)
        self.assertEqual(int(mask.sum()), 0)
        self.assertIn("未配置", notes)

    def test_find_error_issues_categorical(self):
        df = pd.DataFrame({"gender": ["M"] * 99 + ["X"]})
        rows = [{"列名": "gender", "变量族": "人口属性类", "合法类别": "M,F"}]
        issues = stage_service.find_error_issues(df, rows)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["条数"], 1)
        self.assertTrue(issues[0]["建议处置"])

    def test_find_error_issues_categorical_unconfigured(self):
        df = pd.DataFrame({"gender": ["M", "F"]})
        rows = [{"列名": "gender", "变量族": "人口属性类", "合法类别": ""}]
        issues = stage_service.find_error_issues(df, rows)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["处置方式"], "仅登记")

    def test_apply_actions_categorical_nan(self):
        df = pd.DataFrame({"gender": ["M", "F", "X", "M"]})
        rows = [{"列名": "gender", "变量族": "人口属性类", "合法类别": "M,F"}]
        issues = stage_service.find_error_issues(df, rows)
        issues[0]["处置方式"] = "转 NaN"
        work, summary = stage_service.apply_actions(df, rows, issues, False, [])
        self.assertTrue(pd.isna(work["gender"].iloc[2]))
        self.assertEqual(summary["rows_after"], 4)


if __name__ == "__main__":
    unittest.main()
