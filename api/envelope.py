# -*- coding: utf-8 -*-
"""统一响应信封：成功 {ok: true, data}，失败 {ok: false, error}。"""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """携带用户可读信息与 HTTP 状态码的 API 错误；message 直接面向用户。"""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def ok(data: Any = None) -> dict:
    return {"ok": True, "data": data}


def error_payload(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=error_payload(exc.code, exc.message),
    )


async def validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """把 FastAPI 的 422 也转成统一信封，message 直接面向用户。"""
    first = (exc.errors() or [{}])[0]
    location = ".".join(
        str(part) for part in first.get("loc", ()) if part not in ("body", "query", "path")
    )
    reason = str(first.get("msg", "请求参数不合法。"))
    detail = f"{location}：{reason}" if location else reason
    return JSONResponse(
        status_code=422,
        content=error_payload("REQUEST_INVALID", f"请求参数不合法（{detail}）"),
    )
