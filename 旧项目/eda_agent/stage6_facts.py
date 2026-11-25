# -*- coding: utf-8 -*-
"""阶段 6 · M6-1 类型标签 + M6-2~M6-5 概括 + M6-6 伪值候选 + M6-8 下限登记。

输入 v1.csv + plan.json 的字段映射 + knowledge/阶段6规则.json。
输出 stage6/facts.json；类型可人工修正后重算。
列名只从映射表与运行时数据读取，代码不写死任何具体列名。
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import loader

RULES_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段6规则.json"


def load_rules() -> dict:
    return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def load_plan(session_dir: Path) -> dict:
    plan_path = session_dir / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}
    return {
        "mapping": {
            str(row.get("列名")): row
            for row in plan.get("mapping", [])
            if isinstance(row, dict) and row.get("列名")
        },
        "target": str(plan.get("target", "")),
        "index_columns": [str(item) for item in plan.get("index_columns", [])],
    }


def _parse_float(value) -> float | None:
    text = str(value).strip() if value is not None else ""
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def detect_type(series: pd.Series, mapping_row: dict, rules: dict) -> tuple[str, str]:
    """按契约 4.1 判定类型；二值先于类别，避免 nunique=2 被类别吞掉。"""
    type_rules = rules["type"]
    n = int(len(series))
    m = int(series.isna().sum())
    if n == 0 or m == n:
        return "all_missing", "全部缺失"
    non_null = series.dropna()
    nunique = int(non_null.nunique())
    if nunique <= 1:
        return "constant", "只有 1 个非空取值"
    unique_ratio = nunique / len(non_null)
    numeric = pd.api.types.is_numeric_dtype(non_null)
    is_float = pd.api.types.is_float_dtype(non_null)
    if (
        unique_ratio > float(type_rules["id_min_unique_ratio"])
        and nunique > int(type_rules["id_min_nunique"])
        and (not numeric or not is_float)
    ):
        return "suspected_id", f"唯一率 {unique_ratio:.2f}、nunique={nunique}，疑似 ID"
    if nunique == 2:
        return "binary", "只有 2 个非空取值"
    if numeric and str(mapping_row.get("值类型", "")).strip() == "计数":
        return "count", "数值型、值类型为计数"
    if not numeric or nunique <= int(type_rules["discrete_max_nunique"]):
        return "categorical", f"dtype={series.dtype}、nunique={nunique}"
    return "continuous", "数值型、nunique 超过离散阈值"


def summarize_continuous(series: pd.Series) -> dict:
    non_null = series.dropna()
    n = int(len(series))
    m = int(series.isna().sum())
    skew = float(non_null.skew()) if len(non_null) >= 3 else 0.0
    if math.isnan(skew):
        skew = 0.0
    if abs(skew) < 0.5:
        skew_level = "无明显偏斜"
    elif abs(skew) <= 1:
        skew_level = "中等偏斜"
    else:
        skew_level = "严重偏斜"

    q1 = float(non_null.quantile(0.25))
    q3 = float(non_null.quantile(0.75))
    iqr = q3 - q1
    std = float(non_null.std(ddof=0))
    if abs(skew) < 0.5 and std > 0:
        method = "Z-score"
        z = (non_null - float(non_null.mean())) / std
        low = int((z < -3).sum())
        high = int((z > 3).sum())
    else:
        method = "IQR"
        low = int((non_null < q1 - 1.5 * iqr).sum())
        high = int((non_null > q3 + 1.5 * iqr).sum())

    return {
        "n": n,
        "m": m,
        "missing_rate": round(m / n, 6) if n else 0.0,
        "mean": float(non_null.mean()),
        "median": float(non_null.median()),
        "std": std,
        "q1": q1,
        "q3": q3,
        "min": float(non_null.min()),
        "max": float(non_null.max()),
        "skew": round(skew, 6),
        "skew_level": skew_level,
        "outlier_method": method,
        "outlier_low": low,
        "outlier_high": high,
        "outlier_ratio": round((low + high) / len(non_null), 6) if len(non_null) else 0.0,
        "log1p_preview": bool(skew > 0),
    }


def summarize_discrete(series: pd.Series, mapping_row: dict, rules: dict) -> dict:
    non_null = series.dropna()
    n = int(len(series))
    m = int(series.isna().sum())
    value_counts = non_null.value_counts()
    numeric = pd.api.types.is_numeric_dtype(non_null)
    top_n = int(rules["type"]["categorical_top_n"])

    top = [
        {"value": str(value), "count": int(count), "share": round(int(count) / len(non_null), 6)}
        for value, count in value_counts.head(top_n).items()
    ]
    low = [
        {"value": str(value), "count": int(count), "share": round(int(count) / len(non_null), 6)}
        for value, count in value_counts.sort_values().head(5).items()
    ]

    gaps: list[dict] = []
    if numeric and len(value_counts) >= 2:
        ordered = value_counts.sort_index()
        values = np.asarray(ordered.index, dtype=float)
        diffs = np.diff(values)
        order = np.argsort(diffs)[::-1][:3]
        for index in order:
            gaps.append({
                "before": float(values[index]),
                "after": float(values[index + 1]),
                "gap": float(diffs[index]),
            })

    ordinal_text = str(mapping_row.get("是否有序", "不确定")).strip() or "不确定"
    ordinal = ordinal_text if ordinal_text in ("是", "否") else "未知"
    mode_value = value_counts.idxmax() if len(value_counts) else None
    summary = {
        "n": n,
        "m": m,
        "missing_rate": round(m / n, 6) if n else 0.0,
        "nunique": int(non_null.nunique()),
        "top_values": top,
        "low_frequency": low,
        "gaps": gaps,
        "mode": str(mode_value) if mode_value is not None else None,
        "mode_share": round(int(value_counts.max()) / len(non_null), 6) if len(value_counts) else 0.0,
        "ordinal": ordinal,
        "zero_share": round(float((non_null == 0).mean()), 6) if numeric else None,
        "tail_value": str(value_counts.sort_index().index[-1]) if numeric and len(value_counts) else None,
        "tail_count": int(value_counts.sort_index().iloc[-1]) if numeric and len(value_counts) else None,
    }
    return summary


def _allowed_categories(mapping_row: dict) -> set[str] | None:
    text = str(mapping_row.get("合法类别", "")).strip()
    if not text:
        return None
    return {
        str(item).strip().lower()
        for item in text.replace("，", ",").replace("；", ",").replace(";", ",").replace("、", ",").split(",")
        if str(item).strip()
    }


def _is_domain_sentinel(value, mapping_row: dict, rules: dict, numeric: bool) -> bool:
    family = str(mapping_row.get("变量族", "")).strip()
    sentinels = rules.get("domain", {}).get("sentinel_codes", {}).get(family, [])
    if not sentinels:
        return False
    if not numeric:
        return str(value).strip() in {str(code) for code in sentinels}
    try:
        return any(float(value) == float(code) for code in sentinels)
    except (TypeError, ValueError):
        return False


def _business_impossible(value, mapping_row: dict, rules: dict, numeric: bool) -> bool:
    family = str(mapping_row.get("变量族", "")).strip()
    sentinels = rules.get("domain", {}).get("sentinel_codes", {}).get(family, [])
    if numeric and any(float(value) == float(code) for code in sentinels):
        return True

    allowed = _allowed_categories(mapping_row)
    if allowed is not None and not numeric:
        return str(value).strip().lower() not in allowed

    if str(mapping_row.get("0 是否合法", "")).strip() == "否" and numeric and float(value) == 0:
        return True

    lower = _parse_float(mapping_row.get("合法下限"))
    if lower is not None and numeric and float(value) < lower:
        return True

    upper = _parse_float(mapping_row.get("合法上限"))
    if upper is None:
        upper = rules.get("domain", {}).get("family_upper", {}).get(family)
    if upper is not None and numeric and float(value) > float(upper):
        return True
    return False


def _distance_witness(value: float, non_null: pd.Series, rules: dict) -> bool:
    q1 = float(non_null.quantile(0.25))
    q3 = float(non_null.quantile(0.75))
    iqr = q3 - q1
    median = float(non_null.median())
    scale = max(abs(float(non_null.max())), abs(float(non_null.min())), 1.0)
    threshold = max(float(rules["pseudo"]["gap_iqr_factor"]) * iqr, float(rules["pseudo"]["gap_scale_ratio"]) * scale)
    return abs(float(value) - median) > threshold


def _cluster_witness(value: float, share: float, non_null: pd.Series, rules: dict) -> bool:
    if share < float(rules["pseudo"]["cluster_share_min"]):
        return False
    q1 = float(non_null.quantile(0.25))
    q3 = float(non_null.quantile(0.75))
    iqr = q3 - q1
    median = float(non_null.median())
    distance = abs(float(value) - median)
    return distance > float(rules["pseudo"]["cluster_distance_iqr"]) * max(iqr, 1.0)


def find_pseudo_candidates(
    series: pd.Series,
    mapping_row: dict,
    column_type: str,
    rules: dict,
) -> list[dict]:
    """M6-6：只登记，不转换；三证全有才是 high。分类列缺断档证据，最高 medium。"""
    value_kind = str(mapping_row.get("值类型", "")).strip()
    if column_type not in ("categorical", "binary", "count") and value_kind not in ("金额", "计数", "比率"):
        return []
    non_null = series.dropna()
    if non_null.empty:
        return []
    value_counts = non_null.value_counts()
    if len(value_counts) > int(rules["pseudo"]["max_nunique"]):
        return []

    numeric = pd.api.types.is_numeric_dtype(non_null)
    candidates: list[dict] = []
    seen: set[str] = set()

    if numeric:
        ordered = value_counts.sort_index()
        values = [ordered.index[0], ordered.index[-1]]
        values.extend(ordered.index[:10].tolist())
        values.extend(ordered.index[-10:].tolist())
    else:
        values = value_counts.head(10).index.tolist() + value_counts.tail(10).index.tolist()

    for value in values:
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        count = int(value_counts.get(value, 0))
        share = count / len(non_null)
        sentinel = _is_domain_sentinel(value, mapping_row, rules, numeric)
        business = _business_impossible(value, mapping_row, rules, numeric)
        gap = bool(numeric and _distance_witness(float(value), non_null, rules))
        cluster = bool(numeric and _cluster_witness(float(value), share, non_null, rules))
        witnesses = {"business_impossible": business, "gap": gap, "cluster": cluster}
        witness_count = sum(1 for item in witnesses.values() if item)
        if witness_count == 0 and not sentinel:
            continue
        if sentinel:
            confidence = "high"
        else:
            confidence = "high" if witness_count >= 3 else ("medium" if witness_count == 2 else "low")
        candidates.append({
            "value": str(value),
            "count": count,
            "share": round(share, 6),
            "witnesses": witnesses,
            "witness_count": witness_count,
            "domain_sentinel": sentinel,
            "confidence": confidence,
            "allowed_to_transform": confidence == "high",
            "kind": "domain_sentinel" if sentinel else "encoded_pseudo",
        })

    order = {"high": 0, "medium": 1, "low": 2}
    candidates.sort(key=lambda item: (order[item["confidence"]], -item["share"]))
    return candidates[:20]


def detect_lower_pile(series: pd.Series, mapping_row: dict, rules: dict) -> dict:
    """M6-8：连续型下限堆积，只登记不转换。"""
    if not pd.api.types.is_numeric_dtype(series):
        return {"hit": False, "reason": "非数值列"}
    non_null = series.dropna()
    if non_null.empty:
        return {"hit": False, "reason": "全缺失"}

    pile_rules = rules["lower_pile"]
    min_value = float(non_null.min())
    count = int((non_null == min_value).sum())
    share = count / len(non_null)
    if share < float(pile_rules["min_share"]) or count < int(pile_rules["min_count"]):
        return {"hit": False, "value": min_value, "count": count, "share": round(share, 6)}

    unique_values = np.sort(non_null.unique())
    if len(unique_values) < 2:
        return {"hit": False, "value": min_value, "count": count, "share": round(share, 6)}

    second = float(unique_values[1])
    second_count = int((non_null == second).sum())
    ratio = count / max(second_count, 1)
    zero_allowed = str(mapping_row.get("0 是否合法", "")).strip()
    hit = second > min_value and ratio >= float(pile_rules["peak_ratio"])
    return {
        "hit": bool(hit),
        "value": min_value,
        "count": count,
        "share": round(share, 6),
        "gap_to_second": round(second - min_value, 6),
        "peak_ratio": round(ratio, 6),
        "witnesses": {
            "direction": "lower",
            "business_allowed": zero_allowed != "否",
            "no_encoding": _allowed_categories(mapping_row) is None,
            "peak_and_gap": bool(hit),
        },
    }


def _column_payload(series: pd.Series, mapping_row: dict, column_type: str, rules: dict) -> dict:
    payload = {"summary": None, "pseudo_candidates": [], "lower_pile": {"hit": False}}
    if column_type in ("constant", "all_missing", "suspected_id", "unknown"):
        return payload
    if column_type == "continuous":
        payload["summary"] = summarize_continuous(series)
    else:
        payload["summary"] = summarize_discrete(series, mapping_row, rules)
    pseudo = find_pseudo_candidates(series, mapping_row, column_type, rules)
    lower = detect_lower_pile(series, mapping_row, rules) if column_type == "continuous" else {"hit": False}
    if lower.get("hit"):
        lower_value = float(lower.get("value"))
        for item in pseudo:
            try:
                is_lower = float(item["value"]) == lower_value
            except (TypeError, ValueError):
                is_lower = False
            if is_lower:
                item["kind"] = "lower_pile"
                item["allowed_to_transform"] = False
    payload["pseudo_candidates"] = pseudo
    payload["lower_pile"] = lower
    return payload


def build_facts(session_dir: Path, rules: dict | None = None) -> dict:
    """生成类型判定与概括事实；已有同指纹 facts 时保留人工确认过的类型。"""
    rules = rules or load_rules()
    v1_path = session_dir / "v1.csv"
    if not v1_path.exists():
        raise FileNotFoundError(f"缺少 v1 数据：{v1_path}")
    df = pd.read_csv(v1_path)
    plan = load_plan(session_dir)
    if not plan["index_columns"]:
        plan["index_columns"] = loader.detect_index_columns(df, exclude=[plan["target"]])
    fingerprint = _fingerprint(v1_path)

    previous: dict[str, dict] = {}
    facts_path = session_dir / "stage6" / "facts.json"
    if facts_path.exists():
        try:
            old = json.loads(facts_path.read_text(encoding="utf-8"))
            if old.get("data_fingerprint") == fingerprint:
                previous = {item["column"]: item for item in old.get("columns", [])}
        except Exception:
            previous = {}

    columns: list[dict] = []
    for col in df.columns:
        name = str(col)
        if name == plan["target"] or name in plan["index_columns"]:
            continue
        mapping_row = plan["mapping"].get(name, {})
        if str(mapping_row.get("变量族", "")).strip() == "忽略":
            continue
        series = df[col]
        column_type, reason = detect_type(series, mapping_row, rules)
        old = previous.get(name)
        decided_by = "program"
        if old and old.get("decided_by") == "user" and old.get("type") in (
            "continuous", "count", "categorical", "binary", "constant", "all_missing", "suspected_id", "unknown"
        ):
            column_type = old["type"]
            reason = old.get("type_reason", "人工确认")
            decided_by = "user"

        item = {
            "column": name,
            "variable_family": str(mapping_row.get("变量族", "")),
            "value_kind": str(mapping_row.get("值类型", "不确定")),
            "dtype": str(series.dtype),
            "n": int(len(series)),
            "m": int(series.isna().sum()),
            "missing_rate": round(float(series.isna().mean()), 6),
            "nunique": int(series.dropna().nunique()),
            "type": column_type,
            "type_reason": reason,
            "decided_by": decided_by,
        }
        item.update(_column_payload(series, mapping_row, column_type, rules))
        columns.append(item)

    facts = {
        "schema_version": "stage6.facts.v1",
        "stage": 6,
        "data_version": "v1",
        "data_fingerprint": fingerprint,
        "rules_version": rules.get("schema_version", "stage6.rules.v1"),
        "dataset": {
            "n_rows": int(len(df)),
            "n_columns": len(columns),
            "target_column": plan["target"],
            "index_columns": plan["index_columns"],
        },
        "type_confirmed": bool(previous and all(item.get("decided_by") == "user" for item in previous.values())),
        "columns": columns,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    facts_path.parent.mkdir(parents=True, exist_ok=True)
    facts_path.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    return facts


def confirm_types(session_dir: Path, overrides: dict[str, str], rules: dict | None = None) -> dict:
    """人工确认类型后重算受影响列的概括与伪值候选，并锁定类型。"""
    rules = rules or load_rules()
    facts = build_facts(session_dir, rules)
    df = pd.read_csv(session_dir / "v1.csv")
    plan = load_plan(session_dir)

    for item in facts["columns"]:
        column = item["column"]
        if column in overrides:
            item["type"] = overrides[column]
            item["type_reason"] = "人工确认"
            item["decided_by"] = "user"
        item.update(_column_payload(df[column], plan["mapping"].get(column, {}), item["type"], rules))

    facts["type_confirmed"] = True
    facts["confirmed_at"] = datetime.now().isoformat(timespec="seconds")
    (session_dir / "stage6" / "facts.json").write_text(
        json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return facts
