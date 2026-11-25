# -*- coding: utf-8 -*-
"""DeepSeek 调用封装：Key 只从本地配置/环境变量读取，不打印、不入报告。"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.local.json"


class LLMError(Exception):
    """模型不可用或返回异常时抛出，message 面向用户。"""


def load_config() -> dict | None:
    if CONFIG_PATH.exists():
        try:
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"config.local.json 解析失败：{exc}") from exc
        llm = config.get("llm", {})
        api_key = str(llm.get("api_key") or "").strip()
        if api_key and not api_key.startswith("在这里"):
            return {
                "api_key": api_key,
                "base_url": str(llm.get("base_url") or DEFAULT_BASE_URL),
                "model": str(llm.get("model") or DEFAULT_MODEL),
            }
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if api_key:
        return {"api_key": api_key, "base_url": DEFAULT_BASE_URL, "model": DEFAULT_MODEL}
    return None


def is_configured() -> bool:
    try:
        return load_config() is not None
    except LLMError:
        return False


def chat(
    messages: list[dict],
    json_mode: bool = True,
    timeout: int = 60,
    max_tokens: int = 1000,
) -> str:
    config = load_config()
    if config is None:
        raise LLMError("未配置模型 API Key：请填写 config.local.json 或设置 DEEPSEEK_API_KEY。")

    base_url = config["base_url"].rstrip("/")
    payload_dict: dict = {
        "model": config["model"],
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload_dict["response_format"] = {"type": "json_object"}
    payload = json.dumps(payload_dict).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise LLMError(f"模型调用失败（HTTP {exc.code}），请检查 Key 与网络。") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"模型调用失败：网络不可达（{exc.reason}）。") from exc
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"模型调用失败：{exc}") from exc

    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise LLMError("模型返回格式不符合预期。") from exc
