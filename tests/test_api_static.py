# -*- coding: utf-8 -*-
"""P4 静态托管测试：单端口部署、SPA 回退、API 不被前端路由吞掉。"""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.main import WEB_DIST, app
from api.session import clear_sessions


@unittest.skipUnless((WEB_DIST / "index.html").is_file(), "web/dist 尚未构建")
class ApiStaticTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_sessions()
        self.client = TestClient(app)

    def test_root_serves_index(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn('id="root"', response.text)
        self.assertIn('rel="icon"', response.text)
        self.assertIn("no-cache", response.headers.get("cache-control", ""))

    def test_frontend_route_falls_back_to_index(self) -> None:
        response = self.client.get("/result")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])

    def test_api_still_json(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    def test_unknown_api_returns_envelope(self) -> None:
        response = self.client.get("/api/not-a-route")
        self.assertEqual(response.status_code, 404)
        body = response.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error"]["code"], "NOT_FOUND")

    def test_missing_asset_is_404(self) -> None:
        response = self.client.get("/assets/not-exists.js")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
