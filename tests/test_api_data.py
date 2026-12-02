# -*- coding: utf-8 -*-
"""API 数据页测试：上传、预览、应用 A（含失效）、AI 类型建议。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.session import clear_sessions, get_session

SAMPLE_CSV = """id,group,score,status
1,A,1.0,0
1,A,1.0,0
2,A,2.0,1
3,A,2.0,1
4,B,3.0,1
5,B,4.0,1
"""


def _payload(**overrides) -> dict:
    base = {
        "dedup_mode": "keep",
        "duplicate_id_column": None,
        "sentinel_enabled": False,
        "sentinel_codes": [],
        "sentinel_overrides": {},
        "type_overrides": {},
        "target": "status",
        "positive": 1,
    }
    base.update(overrides)
    return base


class ApiDataTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)

    def _upload(self, content: str = SAMPLE_CSV, name: str = "sample.csv") -> dict:
        response = self.client.post(
            "/api/sessions/upload",
            files={"file": (name, content.encode("utf-8"), "text/csv")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["ok"])
        return body["data"]

    def _apply(self, session_id: str, **overrides) -> dict:
        response = self.client.put(
            f"/api/sessions/{session_id}/settings", json=_payload(**overrides)
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]

    def _instance_id(self, session_id: str) -> str:
        response = self.client.get(f"/api/sessions/{session_id}/context")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["data"]["context"]["dataset_instance_id"]

    def test_upload_returns_file_contract(self) -> None:
        context = self._upload()["context"]
        self.assertEqual(context["file"]["name"], "sample.csv")
        self.assertEqual(context["file"]["n_total"], 6)
        self.assertEqual(context["file"]["n_columns"], 4)
        self.assertEqual(context["target"]["column"], "status")
        self.assertEqual(context["target"]["n_positive"], 4)
        self.assertEqual(context["target"]["n_negative"], 2)
        self.assertFalse(context["target"]["confirmed"])

    def test_upload_rejects_bad_file(self) -> None:
        response = self.client.post(
            "/api/sessions/upload",
            files={"file": ("sample.txt", b"a,b\n1,2\n", "text/plain")},
        )
        self.assertEqual(response.status_code, 400)
        body = response.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "FILE_TYPE_UNSUPPORTED")

        empty = self.client.post(
            "/api/sessions/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        self.assertEqual(empty.status_code, 400)
        self.assertEqual(empty.json()["error"]["code"], "FILE_EMPTY")

    def test_preview_rows_and_duplicate_counts(self) -> None:
        session_id = self._upload()["session_id"]
        response = self.client.get(
            f"/api/sessions/{session_id}/preview",
            params={"limit": 3, "ignore_column": "id"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()["data"]
        self.assertEqual(len(data["rows"]), 3)
        self.assertEqual(data["n_total_raw"], 6)
        self.assertEqual(data["duplicates"]["full"], 1)
        self.assertEqual(data["duplicates"]["with_ignore"], 2)
        self.assertEqual(data["columns"], ["id", "group", "score", "status"])

    def test_preview_rejects_unknown_ignore_column(self) -> None:
        session_id = self._upload()["session_id"]
        response = self.client.get(
            f"/api/sessions/{session_id}/preview",
            params={"ignore_column": "nope"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_COLUMN")

    def test_targets_returns_binary_candidates(self) -> None:
        data = self._upload()
        session_id = data["session_id"]
        response = self.client.get(f"/api/sessions/{session_id}/targets")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()["data"]

        self.assertEqual(body["current"]["column"], "status")
        names = [item["column"] for item in body["candidates"]]
        self.assertEqual(names[0], "status")
        self.assertIn("group", names)
        self.assertNotIn("score", names)

        status = next(item for item in body["candidates"] if item["column"] == "status")
        self.assertEqual(status["positive"]["value"], 1)
        self.assertEqual(
            status["positive"]["n"] + status["negative"]["n"] + status["n_missing"],
            6,
        )
        group = next(item for item in body["candidates"] if item["column"] == "group")
        self.assertEqual(
            {group["positive"]["label"], group["negative"]["label"]}, {"A", "B"}
        )

    def test_settings_type_override_changes_a_and_clears_downstream(self) -> None:
        data = self._upload()
        session_id = data["session_id"]
        old_instance = data["context"]["dataset_instance_id"]
        get_session(session_id).result = {"stale": True}

        applied = self._apply(session_id, type_overrides={"score": "categorical"})
        self.assertTrue(applied["a_changed"])
        self.assertNotEqual(applied["context"]["dataset_instance_id"], old_instance)

        columns = {item["name"]: item for item in applied["context"]["columns"]}
        self.assertEqual(columns["score"]["type"], "categorical")
        self.assertEqual(columns["score"]["source"], "user")
        self.assertIsNone(get_session(session_id).result)
        self.assertTrue(applied["context"]["target"]["confirmed"])

    def test_settings_rejects_invalid_type(self) -> None:
        session_id = self._upload()["session_id"]
        before = self._instance_id(session_id)
        response = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json=_payload(type_overrides={"score": "numeric"}),
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_TYPE_OVERRIDE")
        self.assertEqual(self._instance_id(session_id), before)

    def test_settings_dedup_drop_reduces_rows(self) -> None:
        session_id = self._upload()["session_id"]
        applied = self._apply(session_id, dedup_mode="drop")
        self.assertEqual(applied["dedup"]["duplicate_count"], 1)
        self.assertEqual(applied["dedup"]["duplicate_removed"], 1)
        self.assertEqual(applied["dedup"]["n_working"], 5)
        self.assertEqual(applied["context"]["file"]["n_total"], 5)
        self.assertEqual(applied["context"]["file"]["n_total_raw"], 6)
        self.assertEqual(applied["context"]["settings"]["dedup_mode"], "drop")

    def test_settings_second_apply_is_not_a_change(self) -> None:
        session_id = self._upload()["session_id"]
        first = self._apply(session_id, dedup_mode="drop")
        self.assertTrue(first["a_changed"])
        second = self._apply(session_id, dedup_mode="drop")
        self.assertFalse(second["a_changed"])

    def test_settings_target_switch(self) -> None:
        session_id = self._upload()["session_id"]
        applied = self._apply(session_id, target="group", positive="A")
        self.assertTrue(applied["a_changed"])
        self.assertEqual(applied["context"]["target"]["column"], "group")
        self.assertEqual(applied["context"]["target"]["n_positive"], 4)
        self.assertEqual(applied["context"]["target"]["n_negative"], 2)

    def test_settings_rejects_bad_target_or_positive(self) -> None:
        session_id = self._upload()["session_id"]
        missing = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json=_payload(target="nope"),
        )
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(missing.json()["error"]["code"], "TARGET_INVALID")

        bad_positive = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json=_payload(target="status", positive=9),
        )
        self.assertEqual(bad_positive.status_code, 400)
        self.assertEqual(bad_positive.json()["error"]["code"], "TARGET_INVALID")

    def test_settings_validation_error_uses_envelope(self) -> None:
        session_id = self._upload()["session_id"]
        response = self.client.put(
            f"/api/sessions/{session_id}/settings",
            json=_payload(dedup_mode="maybe"),
        )
        self.assertEqual(response.status_code, 422)
        body = response.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "REQUEST_INVALID")

    def test_types_suggest_requires_llm(self) -> None:
        session_id = self._upload()["session_id"]
        with patch("api.routes_data.is_configured", return_value=False):
            response = self.client.post(f"/api/sessions/{session_id}/types/suggest")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "LLM_NOT_CONFIGURED")

    def test_types_suggest_does_not_write_a(self) -> None:
        data = self._upload()
        session_id = data["session_id"]
        before = data["context"]["dataset_instance_id"]

        with patch("api.routes_data.is_configured", return_value=True), patch(
            "api.routes_data.agent_type_suggest",
            return_value={"status": "ordinal"},
        ):
            response = self.client.post(f"/api/sessions/{session_id}/types/suggest")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()["data"]
        self.assertEqual(body["suggestions"], {"status": "ordinal"})
        self.assertEqual(self._instance_id(session_id), before)

        applied = self._apply(session_id, type_overrides={"status": "ordinal"})
        columns = {item["name"]: item for item in applied["context"]["columns"]}
        self.assertEqual(columns["status"]["source"], "llm")


if __name__ == "__main__":
    unittest.main()
