# -*- coding: utf-8 -*-
"""FastAPI 入口：只做应用装配、CORS 与健康检查，不写统计逻辑。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from stat_agent import llm_client
from stat_agent.data_layer import DATA_RULES_VERSION

from .envelope import (
    ApiError,
    api_error_handler,
    ok,
    validation_error_handler,
)
from .routes_analysis import router as analysis_router
from .routes_data import router as data_router
from .routes_datasets import router as datasets_router
from .routes_history import router as history_router
from .routes_jobs import router as jobs_router
from .routes_result import router as result_router
from .routes_session import router as session_router
from .session import PROJECT_ROOT

APP_VERSION = "0.1.0"

app = FastAPI(title="统计检验助手 API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(ApiError, api_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)
app.include_router(session_router)
app.include_router(datasets_router)
app.include_router(data_router)
app.include_router(analysis_router)
app.include_router(result_router)
app.include_router(jobs_router)
app.include_router(history_router)


@app.get("/api/health")
def health() -> dict:
    """健康检查：只回是否配置模型，绝不回 Key。"""
    return ok({
        "name": "统计检验助手 API",
        "version": APP_VERSION,
        "data_rules_version": DATA_RULES_VERSION,
        "llm_configured": llm_client.is_configured(),
    })


# ---------------------------------------------------------------- 前端静态托管
WEB_DIST = PROJECT_ROOT / "web" / "dist"

if (WEB_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    def _index_response() -> FileResponse:
        """入口 HTML 不缓存，避免浏览器继续使用旧 assets。"""
        return FileResponse(
            WEB_DIST / "index.html",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        """单端口部署：非 API 路径交给前端；未知路径回退 index.html。"""
        if full_path.startswith(("api/", "docs", "openapi.json", "redoc")):
            raise ApiError("NOT_FOUND", "接口不存在。", 404)
        target = WEB_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        if "." in Path(full_path).name:
            raise ApiError("NOT_FOUND", "文件不存在。", 404)
        return _index_response()
