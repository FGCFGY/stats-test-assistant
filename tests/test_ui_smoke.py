# -*- coding: utf-8 -*-
"""网页入口的冒烟测试：载入示例数据 → 确认目标 → 比较 → 选列 → 出结果。"""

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

        at.selectbox(key="target_select").set_value("RiskStatus")
        at.run()
        at.button(key="confirm_target").click().run()
        self.assertFalse(at.exception)

        at.button(key="intent_compare").click().run()
        self.assertFalse(at.exception)

        at.selectbox(key="group_select").set_value("RiskStatus（binary，2 组）")
        at.selectbox(key="variable_select").set_value("Income（continuous，缺失 0.0%）")
        at.run()
        at.button(key="confirm_columns").click().run()
        self.assertFalse(at.exception)

        at.button(key="prepare_mean").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("确认检验方案" in item.value for item in at.markdown))

        at.checkbox(key="ack_balance").check().run()
        at.button(key="run_mean").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success)


if __name__ == "__main__":
    unittest.main()
