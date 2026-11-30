# -*- coding: utf-8 -*-
"""网页入口的冒烟测试：载入示例 → 侧边栏确认目标 → 比较 → 选列 → 出结果。"""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "stat_agent" / "app.py"


class UISmokeTest(unittest.TestCase):
    def test_full_flow(self):
        at = AppTest.from_file(str(APP_PATH), default_timeout=90)
        at.session_state["use_llm"] = False
        at.run()
        self.assertFalse(at.exception)

        at.button(key="load_example").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any(button.key == "suggest_types" for button in at.button))

        at.selectbox(key="settings_target").set_value("RiskStatus").run()
        at.selectbox(key="settings_positive").set_value(1).run()
        at.button(key="apply_data_settings").click().run()
        self.assertFalse(at.exception)

        at.button(key="intent_compare").click().run()
        self.assertFalse(at.exception)

        at.selectbox(key="group_select").set_value("RiskStatus（binary，2 组）")
        at.selectbox(key="variable_select").set_value("Income（continuous，缺失 0.0%）")
        at.run()
        at.button(key="prepare_mean").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("确认检验方案" in item.value for item in at.markdown))

        at.checkbox(key="ack_balance").check().run()
        at.button(key="run_mean").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success)

    def test_target_dialog_when_unconfirmed(self):
        """未在侧边栏确认目标时，进入比较应先弹出目标确认弹窗。"""
        at = AppTest.from_file(str(APP_PATH), default_timeout=90)
        at.session_state["use_llm"] = False
        at.run()
        at.button(key="load_example").click().run()
        self.assertFalse(at.exception)

        at.button(key="intent_compare").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(any(button.key == "prepare_mean" for button in at.button))
        self.assertTrue(any(button.key == "dialog_confirm" for button in at.button))

        at.button(key="dialog_confirm").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any(button.key == "prepare_mean" for button in at.button))


if __name__ == "__main__":
    unittest.main()
