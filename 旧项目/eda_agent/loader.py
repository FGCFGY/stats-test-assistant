# -*- coding: utf-8 -*-
"""CSV 读取与初检：只回答"这个文件能不能进入流程"。"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd

from . import llm_client

ENCODINGS = ("utf-8-sig", "gbk", "utf-8")
SEPARATORS = (",", ";", "\t")

# 索引列的名字特征：只按通用命名模式识别，不针对某一份数据
_INDEX_EXACT = {"id", "index", "row_id", "rowid", "unnamed"}
_INDEX_TOKENS = ("unnamed", "编号", "序号", "流水号", "客户号", "用户号")


class LoadError(Exception):
    """文件无法进入流程时抛出，message 为面向用户的中文说明。"""


@dataclass
class LoadResult:
    df: pd.DataFrame
    encoding: str
    target_candidates: list[str] = field(default_factory=list)
    index_columns: list[str] = field(default_factory=list)


def read_csv_bytes(data: bytes) -> tuple[pd.DataFrame, str]:
    """尝试常见编码与分隔符读取 CSV；失败抛 LoadError。"""
    if not data or not data.strip():
        raise LoadError("文件为空，没有可读内容。")

    for encoding in ENCODINGS:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue

        single_column_fallback: pd.DataFrame | None = None
        for sep in SEPARATORS:
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep)
            except pd.errors.EmptyDataError as exc:
                raise LoadError("文件里没有可解析的表格内容。") from exc
            except Exception:
                continue
            if df.shape[1] >= 2:
                return df, encoding
            if df.shape[1] == 1 and single_column_fallback is None:
                single_column_fallback = df
        if single_column_fallback is not None:
            return single_column_fallback, encoding

    raise LoadError("文件无法解析为 CSV：请确认是逗号 / 分号 / 制表符分隔的文本表格，编码为 UTF-8 或 GBK。")


def find_binary_candidates(df: pd.DataFrame) -> list[str]:
    """找出非空取值恰好两个的列，作为目标列候选（数值 0/1 或字符串二值）。"""
    candidates: list[str] = []
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            continue
        if series.nunique() == 2:
            candidates.append(str(col))
    return candidates


_POSITIVE_WORDS = {
    "1", "yes", "y", "true", "t", "bad", "default", "positive", "event",
    "是", "阳性", "违约", "坏", "坏客户", "发生",
}
_NEGATIVE_WORDS = {
    "0", "no", "n", "false", "f", "good", "normal", "negative", "non-event",
    "否", "阴性", "正常", "好", "好客户", "未发生",
}


def _keyword_mapping(values: list) -> dict | None:
    positives = [value for value in values if str(value).strip().lower() in _POSITIVE_WORDS]
    negatives = [value for value in values if str(value).strip().lower() in _NEGATIVE_WORDS]
    if len(positives) == 1 and len(negatives) == 1:
        return {negatives[0]: 0, positives[0]: 1}
    return None


def _parse_json(content: str) -> dict:
    import json

    text = content.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def suggest_target_mapping(df: pd.DataFrame, target: str, use_llm: bool = True) -> dict:
    """给出目标列的 0/1 映射建议：模型优先，失败回退关键词/频次；结果必须人工确认。"""
    series = df[target].dropna()
    values = series.unique().tolist()
    if len(values) != 2:
        raise ValueError(f"目标列 {target} 不是二值列。")

    if set(values) == {0, 1}:
        return {"mapping": {0: 0, 1: 1}, "positive": 1, "source": "identity"}

    if use_llm and llm_client.is_configured():
        messages = [
            {
                "role": "system",
                "content": (
                    "你在为风控二分类数据确认目标列的 0/1 映射。"
                    "正类通常表示违约、坏客户或事件发生。"
                    '只输出 JSON：{"positive": "正类取值", "mapping": {"取值A": 0, "取值B": 1}}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"目标列「{target}」的取值为："
                    + "、".join(str(value) for value in values)
                    + "。请判断哪一个是正类，并给出 0/1 映射。"
                ),
            },
        ]
        try:
            data = _parse_json(llm_client.chat(messages, json_mode=True))
            mapping = data.get("mapping") or {}
            result = {}
            for value in values:
                key = str(value)
                if key not in mapping:
                    raise ValueError("模型映射缺少取值")
                result[value] = int(mapping[key])
            if sorted(result.values()) == [0, 1]:
                positive = data.get("positive")
                positive_value = next(
                    (value for value in values if str(value) == str(positive)),
                    next(value for value in values if result[value] == 1),
                )
                return {"mapping": result, "positive": positive_value, "source": "llm"}
        except Exception:
            pass

    keyword = _keyword_mapping(values)
    if keyword is not None:
        positive_value = next(value for value, code in keyword.items() if code == 1)
        return {"mapping": keyword, "positive": positive_value, "source": "keyword"}

    counts = series.value_counts()
    majority = counts.index[0]
    minority = counts.index[-1]
    return {
        "mapping": {majority: 0, minority: 1},
        "positive": minority,
        "source": "frequency",
    }


def apply_target_mapping(df: pd.DataFrame, target: str, mapping: dict) -> pd.DataFrame:
    """按确认后的映射把目标列转成 0/1；未覆盖的取值保持原样，交由契约校验拦截。"""
    work = df.copy()
    work[target] = work[target].map(
        lambda value: mapping.get(value, mapping.get(str(value)))
    )
    return work


def detect_index_columns(df: pd.DataFrame, exclude: list[str] | None = None) -> list[str]:
    """按通用命名模式识别索引列（编号 / 序号 / id 等），并要求取值基本唯一。"""
    exclude_set = set(exclude or [])
    result: list[str] = []
    for col in df.columns:
        name = str(col).strip()
        if name in exclude_set:
            continue
        lower = name.lower()
        if not (lower in _INDEX_EXACT or any(token in lower for token in _INDEX_TOKENS)):
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        if series.nunique() / len(series) > 0.95:
            result.append(name)
    return result
