# -*- coding: utf-8 -*-
"""阶段 5 H44：单元测试与页面验收。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from eda_agent import (
    stage5_agent2,
    stage5_agents,
    stage5_explain,
    stage5_freeze,
    stage5_report,
    stage5_service,
)

ROOT = Path(__file__).resolve().parent.parent
SESSION = ROOT / "output" / "sessions" / "20261123-100009"


def _load(name: str):
    return json.loads((SESSION / "stage5" / name).read_text(encoding="utf-8"))


class Stage5Tests(unittest.TestCase):
    def test_facts_contract(self):
        facts = _load("facts.json")
        self.assertEqual(facts["dataset"]["n_rows"], 149390)
        self.assertEqual(facts["dataset"]["n_columns"], 10)
        by = {item["column"]: item for item in facts["columns"]}
        self.assertEqual(by["MonthlyIncome"]["m"], 29221)
        self.assertEqual(by["NumberOfDependents"]["m"], 3828)
        self.assertEqual(by["MonthlyIncome"]["k_constraint"]["k_recommended"], 1000)
        self.assertEqual(by["NumberOfDependents"]["k_constraint"]["k_recommended"], 382)

    def test_method_review_catches_p_over_k(self):
        reviews = _load("reviews.ai.json")
        by = {item["column"]: item for item in reviews}
        self.assertFalse(by["NumberOfDependents"]["passed"])
        self.assertTrue(
            any("p=1/K" in str(item) or "F2" in str(item) for item in by["NumberOfDependents"]["blocking_issues"])
        )
        self.assertTrue(by["MonthlyIncome"]["passed"])

    def test_script_static_validation(self):
        cards = {item["column"]: item for item in _load("method_cards.final.json")}
        for item in _load("scripts.ai.json"):
            code = Path(item["script_path"]).read_text(encoding="utf-8")
            problems = stage5_agent2.static_validate_script(code, cards[item["column"]])
            self.assertEqual(problems, [], f"{item['column']}: {problems}")

    def test_invariants_pass(self):
        report = _load("invariants/report.json")
        self.assertEqual(len(report["columns"]), 2)
        for item in report["columns"]:
            self.assertTrue(item["overall_pass"], item["column"])
            self.assertLessEqual(item["uniform_significant_rate"], 0.25)
            self.assertGreaterEqual(item["block_significant_rate"], 0.8)

    def test_number_whitelist(self):
        allowed = {0.049, 29221.0, 1000.0}
        self.assertEqual(stage5_explain._unknown_numbers("p=0.049, m=29221, K=1000", allowed), [])
        self.assertEqual(stage5_explain._unknown_numbers("m=999999", allowed), [999999.0])

    def test_freeze_key_stable(self):
        facts = _load("facts.json")
        card = _load("method_cards.final.json")[0]
        column = next(item for item in facts["columns"] if item["column"] == card["column"])
        key1 = stage5_freeze.freeze_key(card, column, facts)
        key2 = stage5_freeze.freeze_key(card, dict(column), facts)
        self.assertEqual(key1, key2)
        changed = dict(column)
        changed["n"] = column["n"] + 1
        self.assertNotEqual(key1, stage5_freeze.freeze_key(card, changed, facts))

    def test_confirmed_card_effective(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage5 = Path(tmp) / "stage5"
            stage5.mkdir(parents=True)
            card = {"column": "x", "data_fingerprint": "fp", "task_id": "t", "method_family": "dense_four_tests"}
            confirmed = dict(card, method_name="用户确认版")
            (stage5 / "method_cards.final.json").write_text(json.dumps([card]), encoding="utf-8")
            (stage5 / "method_card.confirmed.json").write_text(json.dumps([confirmed]), encoding="utf-8")
            cards, source = stage5_agents.load_effective_cards(Path(tmp))
            self.assertEqual(source, "confirmed")
            self.assertEqual(cards[0]["method_name"], "用户确认版")

            stale = dict(card, data_fingerprint="old", method_name="旧确认版")
            (stage5 / "method_card.confirmed.json").write_text(json.dumps([stale]), encoding="utf-8")
            cards, source = stage5_agents.load_effective_cards(Path(tmp))
            self.assertEqual(source, "final")
            self.assertNotIn("method_name", cards[0])

    def test_empty_cards_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage5 = Path(tmp) / "stage5"
            stage5.mkdir(parents=True)
            facts = _load("facts.json")
            (stage5 / "facts.json").write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
            (stage5 / "method_cards.final.json").write_text("[]", encoding="utf-8")
            result = stage5_report.build_report(Path(tmp))
            text = result["path"].read_text(encoding="utf-8")
            self.assertIn("没有列进入位置检验", text)

    def test_empty_task_cards_review_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage5 = Path(tmp) / "stage5"
            stage5.mkdir(parents=True)
            (stage5 / "facts.json").write_text(json.dumps(_load("facts.json"), ensure_ascii=False), encoding="utf-8")
            (stage5 / "task_cards.json").write_text("[]", encoding="utf-8")
            (stage5 / "facts.prompt.json").write_text("{}", encoding="utf-8")
            result = stage5_service.run_method_review_loop(Path(tmp))
            self.assertEqual(result["cards"], [])
            self.assertEqual(json.loads((stage5 / "method_cards.final.json").read_text(encoding="utf-8")), [])

    def test_agent1_fallback_when_llm_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage5 = Path(tmp) / "stage5"
            stage5.mkdir(parents=True)
            (stage5 / "facts.json").write_text(json.dumps(_load("facts.json"), ensure_ascii=False), encoding="utf-8")
            (stage5 / "task_cards.json").write_text(
                json.dumps(_load("task_cards.json"), ensure_ascii=False), encoding="utf-8"
            )
            (stage5 / "facts.prompt.json").write_text(
                json.dumps(_load("facts.prompt.json"), ensure_ascii=False), encoding="utf-8"
            )
            with patch("eda_agent.stage5_agents.call_agent1", side_effect=RuntimeError("llm down")):
                result = stage5_service.run_method_review_loop(Path(tmp), max_revisions=0)
            self.assertEqual(len(result["cards"]), 2)
            self.assertTrue(all(item.get("created_by") == "program_fallback" for item in result["cards"]))

    def test_auto_fallback_on_agent2_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            stage5 = session / "stage5"
            stage5.mkdir(parents=True)
            (stage5 / "facts.json").write_text(json.dumps(_load("facts.json"), ensure_ascii=False), encoding="utf-8")
            card = dict(_load("method_cards.final.json")[0])
            card["k_choice"] = 20
            card["expected_e"] = 10.0
            (stage5 / "method_cards.final.json").write_text(json.dumps([card], ensure_ascii=False), encoding="utf-8")

            values = np.ones(1000, dtype=float)
            values[:200] = np.nan
            pd.DataFrame({"id": np.arange(1000), card["column"]: values}).to_csv(
                session / "v1.csv", index=False
            )
            with patch("eda_agent.stage5_agent2.call_agent2", side_effect=RuntimeError("agent2 down")):
                result = stage5_service.run_script_chain(session)
            self.assertEqual(result["summaries"][0]["status"], "fallback_executed")
            scripts = json.loads((stage5 / "scripts.ai.json").read_text(encoding="utf-8"))
            self.assertEqual(scripts[0]["method_family"], "chi_square_fallback")
            result_path = stage5 / "results" / f"{scripts[0]['slug']}.json"
            result_json = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result_json["method_family"], "chi_square_fallback")
            self.assertTrue(result_json["ok"])

    def test_app_stage5_page(self):
        at = AppTest.from_file(str(ROOT / "eda_agent" / "app.py"), default_timeout=60)
        at.session_state["phase"] = "stage1_4"
        at.session_state["session_dir"] = SESSION
        at.session_state["file_name"] = "cs-training.csv"
        at.session_state["df"] = None
        at.session_state["stage_nav"] = {"current": "5", "view_mode": "edit", "completed": {}}
        at.session_state["stage_state"] = {
            "completed": True,
            "train": None,
            "cleaned": None,
            "target": "SeriousDlqin2yrs",
            "precision": "严格",
            "index_columns": [],
            "facts": None,
        }
        at.session_state["plan_meta"] = {"stages": [1, 3, 4, 5, 6], "target": "SeriousDlqin2yrs"}
        at.session_state["sidebar_view"] = "workbench"
        at.run()
        self.assertEqual(len(at.exception), 0, [item.value for item in at.exception])
        self.assertEqual(len(at.tabs), 4)


if __name__ == "__main__":
    unittest.main()
