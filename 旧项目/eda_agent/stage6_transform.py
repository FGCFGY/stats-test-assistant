# -*- coding: utf-8 -*-
"""阶段 6 · M6-7 伪值转换、旗帜列与 v2 数据版本。

规则（契约 7）：
- 只有 high 置信度且 allowed_to_transform 的列可转换；
- 先建 g_v_{column} 旗帜列，再把伪值置 NaN；
- 即使一列都不选，也生成 v1 副本作为 v2；
- v1 永远不改，versions.json 追加 v2 记录。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

FLAG_PREFIX = "g_v_"


def flag_name(column: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]+", "_", str(column)).strip("_") or "column"
    return f"{FLAG_PREFIX}{safe}"


def _load_facts(session_dir: Path) -> dict:
    path = session_dir / "stage6" / "facts.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少阶段 6 facts：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _high_values(item: dict) -> list[str]:
    return [
        str(candidate["value"])
        for candidate in (item.get("pseudo_candidates") or [])
        if candidate.get("confidence") == "high" and candidate.get("allowed_to_transform")
    ]


def _value_mask(series: pd.Series, values: list[str]) -> pd.Series:
    """把候选值（字符串）映射回原列：数值列按数值比较，其余按去空格后的字符串比较。"""
    if pd.api.types.is_numeric_dtype(series):
        numbers: list[float] = []
        for value in values:
            try:
                numbers.append(float(value))
            except (TypeError, ValueError):
                continue
        return series.isin(numbers)
    text = series.astype("string")
    targets = {str(value).strip() for value in values}
    return text.isin(targets)


def preview(session_dir: Path, selected_columns: list[str]) -> list[dict]:
    facts = _load_facts(session_dir)
    df = pd.read_csv(session_dir / "v1.csv")
    by = {item["column"]: item for item in facts["columns"]}
    rows: list[dict] = []
    for column in selected_columns:
        item = by.get(column)
        if item is None:
            continue
        values = _high_values(item)
        if not values:
            continue
        mask = _value_mask(df[column], values)
        native = int(df[column].isna().sum())
        total = native + int(mask.sum())
        rows.append({
            "列": column,
            "旗帜列": flag_name(column),
            "候选值": "、".join(values),
            "影响行数": int(mask.sum()),
            "转换前缺失": native,
            "转换后缺失": total,
            "转换后缺失率": f"{total / len(df):.2%}" if len(df) else "0.00%",
        })
    return rows


def generate_v2(session_dir: Path, selected_columns: list[str], overwrite: bool = False) -> dict:
    """生成 v2；没有选中列时也写出 v1 的副本。"""
    v1_path = session_dir / "v1.csv"
    v2_path = session_dir / "v2.csv"
    if not v1_path.exists():
        raise FileNotFoundError(f"缺少 v1：{v1_path}")
    if v2_path.exists() and not overwrite:
        raise FileExistsError(f"v2 已存在：{v2_path}")

    facts = _load_facts(session_dir)
    df = pd.read_csv(v1_path)
    by = {item["column"]: item for item in facts["columns"]}
    work = df.copy()
    native_missing = {column: int(df[column].isna().sum()) for column in df.columns}
    records: list[dict] = []

    for column in selected_columns:
        item = by.get(column)
        if item is None:
            continue
        values = _high_values(item)
        if not values:
            continue
        mask = _value_mask(work[column], values)
        flag = flag_name(column)
        work[flag] = mask.astype(int)
        work.loc[mask, column] = np.nan
        records.append({
            "column": column,
            "flag": flag,
            "values": values,
            "rows": int(mask.sum()),
            "missing_before": native_missing.get(column, 0),
            "missing_after": int(work[column].isna().sum()),
        })

    work.to_csv(v2_path, index=False, encoding="utf-8-sig")
    stage6 = session_dir / "stage6"
    stage6.mkdir(parents=True, exist_ok=True)

    missing_columns = []
    for column in df.columns:
        native = native_missing.get(column, 0)
        total = int(work[column].isna().sum())
        missing_columns.append({
            "column": column,
            "native_missing": native,
            "pseudo_missing": total - native,
            "total_missing": total,
            "missing_rate": round(total / len(work), 6) if len(work) else 0.0,
        })
    missing_list = {
        "schema_version": "stage6.missing_list.v2",
        "data_version": "v2",
        "source_fingerprint": facts.get("data_fingerprint"),
        "rows": int(len(work)),
        "columns": missing_columns,
        "flags": [
            {"column": item["column"], "flag": item["flag"], "rows": item["rows"]}
            for item in records
        ],
    }
    (stage6 / "missing_list_v2.json").write_text(
        json.dumps(missing_list, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    transform = {
        "schema_version": "stage6.transform.v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_fingerprint": facts.get("data_fingerprint"),
        "rows": int(len(work)),
        "columns": records,
        "no_selection": not records,
    }
    (stage6 / "transform.json").write_text(
        json.dumps(transform, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    versions_path = session_dir / "versions.json"
    versions = json.loads(versions_path.read_text(encoding="utf-8")) if versions_path.exists() else []
    versions = [item for item in versions if item.get("version") != "v2"]
    versions.append({
        "version": "v2",
        "note": "阶段 6 伪值转换",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "converted_columns": [item["column"] for item in records],
        "rows": int(len(work)),
    })
    versions_path.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "v2": v2_path,
        "transform": stage6 / "transform.json",
        "missing_list": stage6 / "missing_list_v2.json",
        "records": records,
    }


def rollback_v2(session_dir: Path) -> dict:
    """回退阶段 6：删除 v2 与转换产物，保留 v1 和类型事实。"""
    removed: list[str] = []
    for name in ("v2.csv", "stage6/transform.json", "stage6/missing_list_v2.json"):
        path = session_dir / name
        if path.exists():
            path.unlink()
            removed.append(str(path))
    versions_path = session_dir / "versions.json"
    if versions_path.exists():
        versions = json.loads(versions_path.read_text(encoding="utf-8"))
        versions = [item for item in versions if item.get("version") != "v2"]
        versions_path.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"removed": removed}
