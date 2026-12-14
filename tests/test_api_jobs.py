# -*- coding: utf-8 -*-
"""异步计算任务测试：进度换算、任务生命周期与错误透传。"""

from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import jobs, routes_result
from api.envelope import ApiError, ok
from api.main import app


def _wait_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        if response.status_code != 200:
            return {"status_code": response.status_code, "body": response.json()}
        data = response.json()["data"]
        if data["status"] != "running":
            return {"status_code": 200, "body": data}
        time.sleep(0.02)
    raise AssertionError("任务在超时前没有结束")


class JobStoreTest(unittest.TestCase):
    def test_create_starts_at_prepare(self):
        job = jobs.create()
        self.assertEqual(job["status"], "running")
        self.assertEqual(job["stage"], "prepare")
        self.assertEqual(job["percent"], 0.0)

    def test_percent_follows_stage_window(self):
        job = jobs.create()
        jobs.report(job["job_id"], "permutation", 500, 1000)
        self.assertAlmostEqual(jobs.get(job["job_id"])["percent"], 39.0, places=1)
        jobs.report(job["job_id"], "bootstrap", 1000, 1000)
        self.assertAlmostEqual(jobs.get(job["job_id"])["percent"], 96.0, places=1)

    def test_finish_sets_done(self):
        job = jobs.create()
        jobs.finish(job["job_id"], {"answer": 42})
        stored = jobs.get(job["job_id"])
        self.assertEqual(stored["status"], "done")
        self.assertEqual(stored["percent"], 100.0)
        self.assertEqual(stored["result"], {"answer": 42})

    def test_fail_records_error(self):
        job = jobs.create()
        jobs.fail(job["job_id"], "PREPARED_REQUIRED", "请先生成方案再计算。", 400)
        stored = jobs.get(job["job_id"])
        self.assertEqual(stored["status"], "error")
        self.assertEqual(stored["error"]["code"], "PREPARED_REQUIRED")
        self.assertEqual(stored["error"]["status"], 400)

    def test_report_ignored_after_finish(self):
        job = jobs.create()
        jobs.finish(job["job_id"], {})
        jobs.report(job["job_id"], "bootstrap", 10, 100)
        self.assertEqual(jobs.get(job["job_id"])["stage"], "finalize")

    def test_get_unknown_returns_none(self):
        self.assertIsNone(jobs.get("not-a-real-job"))


class JobRouteTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        created = self.client.post("/api/sessions/demo")
        self.assertEqual(created.status_code, 200)
        self.session_id = created.json()["data"]["session_id"]

    def test_unknown_job_returns_404(self):
        response = self.client.get("/api/jobs/unknown-job")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "JOB_NOT_FOUND")

    def test_job_runs_and_reports_progress(self):
        def fake_execute(session_id, payload, progress_callback=None):
            progress_callback("permutation", 500, 1000)
            progress_callback("bootstrap", 1000, 1000)
            return ok({"answer": 42})

        with patch.object(routes_result, "_execute_run", side_effect=fake_execute):
            created = self.client.post(f"/api/sessions/{self.session_id}/run/jobs", json={})
            self.assertEqual(created.status_code, 200)
            job_id = created.json()["data"]["job_id"]
            result = _wait_job(self.client, job_id)

        self.assertEqual(result["status_code"], 200)
        self.assertEqual(result["body"]["status"], "done")
        self.assertEqual(result["body"]["percent"], 100.0)
        self.assertEqual(result["body"]["result"], {"answer": 42})

    def test_job_error_keeps_original_code(self):
        def fake_execute(session_id, payload, progress_callback=None):
            raise ApiError("PREPARED_REQUIRED", "请先生成方案再计算。", 400)

        with patch.object(routes_result, "_execute_run", side_effect=fake_execute):
            created = self.client.post(f"/api/sessions/{self.session_id}/run/jobs", json={})
            job_id = created.json()["data"]["job_id"]
            result = _wait_job(self.client, job_id)

        self.assertEqual(result["status_code"], 400)
        self.assertEqual(result["body"]["error"]["code"], "PREPARED_REQUIRED")


if __name__ == "__main__":
    unittest.main()
