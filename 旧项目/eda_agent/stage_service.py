# -*- coding: utf-8 -*-
"""统合阶段（阶段 1–4）：划分、去重、严重错误处置、目标分析、facts 与报告。"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .contract import IGNORE_VALUE

ACTION_NAN = "转 NaN"
ACTION_DROP = "删除行"
ACTION_FLAG = "加 flag"
ACTIONS = (ACTION_NAN, ACTION_DROP, ACTION_FLAG)


def parse_float(value) -> float | None:
    text = str(value).strip() if value is not None else ""
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def drop_missing_target(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, int]:
    """标签缺失的行无法参与划分与分析，直接丢弃并计数。"""
    missing = int(df[target].isna().sum())
    if missing:
        df = df.dropna(subset=[target]).reset_index(drop=True)
    return df, missing


def stratified_split(df: pd.DataFrame, target: str, ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按目标列分层抽样，保证两侧类别比例一致、结果可复现。"""
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, group in df.groupby(target, sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        n_train = int(round(len(indices) * ratio))
        train_parts.append(group.loc[indices[:n_train]])
        test_parts.append(group.loc[indices[n_train:]])
    train = pd.concat(train_parts).sort_index().reset_index(drop=True)
    test = pd.concat(test_parts).sort_index().reset_index(drop=True)
    return train, test


def _dedupe_columns(df: pd.DataFrame, ignore_columns: list[str]) -> list[str]:
    return [c for c in df.columns if str(c) not in set(ignore_columns)]


def dedupe_summary(df: pd.DataFrame, target: str, ignore_columns: list[str]) -> dict:
    """完全重复行统计（排除索引列）；同时给出执行去重前后的行数与正类占比。"""
    subset = _dedupe_columns(df, ignore_columns)
    duplicated = int(df.duplicated(subset=subset).sum())
    rows_before = int(len(df))
    bad_rate_before = float(df[target].mean()) if rows_before else 0.0
    rows_after = rows_before - duplicated
    if duplicated:
        deduped = df.drop_duplicates(subset=subset, ignore_index=True)
        bad_rate_after = float(deduped[target].mean()) if len(deduped) else 0.0
    else:
        bad_rate_after = bad_rate_before
    return {
        "duplicates": duplicated,
        "ratio": round(duplicated / rows_before, 6) if rows_before else 0.0,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "bad_rate_before": round(bad_rate_before, 6),
        "bad_rate_after": round(bad_rate_after, 6),
    }


def violation_mask(df: pd.DataFrame, mapping_row: dict) -> tuple[pd.Series, str]:
    """按字段映射判三类严重错误：非法 0 / 低于下限 / 高于上限。"""
    col = str(mapping_row["列名"])
    series = pd.to_numeric(df[col], errors="coerce")
    mask = pd.Series(False, index=df.index)
    notes: list[str] = []

    if str(mapping_row.get("0 是否合法", "")).strip() == "否":
        part = series == 0
        if part.any():
            mask |= part
            notes.append(f"非法 0：{int(part.sum())} 条")

    lower = parse_float(mapping_row.get("合法下限"))
    if lower is not None:
        part = series < lower
        if part.any():
            mask |= part
            notes.append(f"低于下限 {lower:g}：{int(part.sum())} 条")

    upper = parse_float(mapping_row.get("合法上限"))
    if upper is not None and str(mapping_row.get("上限白名单", "否")).strip() == "是":
        part = series > upper
        if part.any():
            mask |= part
            notes.append(f"高于上限 {upper:g}：{int(part.sum())} 条")

    return mask, "；".join(notes)


def _normalize_category(value) -> str:
    return str(value).strip().lower()


def categorical_violation_mask(df: pd.DataFrame, mapping_row: dict) -> tuple[pd.Series, str]:
    """分类列：未知类别 / 空白 / 前后空格；未配置合法类别时只登记、不处置。"""
    col = str(mapping_row["列名"])
    series = df[col]
    mask = pd.Series(False, index=df.index)

    non_null = series.dropna()
    if non_null.empty:
        return mask, ""

    allowed_text = str(mapping_row.get("合法类别", "")).strip()
    if not allowed_text:
        return mask, "未配置合法类别，无法校验"

    allowed = {
        _normalize_category(item)
        for item in re.split(r"[,，;；、]", allowed_text)
        if str(item).strip()
    }
    unknown = ~non_null.map(_normalize_category).isin(allowed)
    if unknown.any():
        mask.loc[non_null.index[unknown]] = True
        return mask, f"未知类别：{int(unknown.sum())} 条"
    return mask, ""


def suggest_action(ratio: float) -> str:
    if ratio < 0.01:
        return ACTION_DROP
    if ratio <= 0.05:
        return ACTION_NAN
    return ACTION_FLAG


def find_error_issues(df: pd.DataFrame, mapping_rows: list[dict]) -> list[dict]:
    """逐列找出严重错误，按列内占比给出默认处置建议。"""
    issues: list[dict] = []
    total = len(df)
    for row in mapping_rows:
        col = str(row.get("列名", ""))
        if str(row.get("变量族", "")).strip() == IGNORE_VALUE:
            continue
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            mask, notes = violation_mask(df, row)
        else:
            mask, notes = categorical_violation_mask(df, row)
        count = int(mask.sum())
        if count == 0:
            if notes:
                issues.append({
                    "列名": col,
                    "问题": notes,
                    "条数": 0,
                    "占比": 0.0,
                    "建议处置": "仅登记",
                    "处置方式": "仅登记",
                })
            continue
        ratio = count / total if total else 0.0
        action = suggest_action(ratio)
        issues.append({
            "列名": col,
            "问题": notes,
            "条数": count,
            "占比": round(ratio, 6),
            "建议处置": action,
            "处置方式": action,
        })
    return issues


def apply_actions(
    df: pd.DataFrame,
    mapping_rows: list[dict],
    issues: list[dict],
    dedupe: bool,
    ignore_columns: list[str],
) -> tuple[pd.DataFrame, dict]:
    """执行去重与错误处置；返回处置后的数据与留痕摘要。"""
    work = df.copy()

    dedupe_removed = 0
    if dedupe:
        subset = _dedupe_columns(work, ignore_columns)
        before = len(work)
        work = work.drop_duplicates(subset=subset, ignore_index=True)
        dedupe_removed = before - len(work)

    rows_before = int(len(work))
    by_col = {str(r["列名"]): r for r in mapping_rows}
    masks: dict[str, pd.Series] = {}
    drop_mask = pd.Series(False, index=work.index)

    for issue in issues:
        col = str(issue["列名"])
        if col not in work.columns or col not in by_col:
            continue
        if pd.api.types.is_numeric_dtype(work[col]):
            mask, _ = violation_mask(work, by_col[col])
        else:
            mask, _ = categorical_violation_mask(work, by_col[col])
        masks[col] = mask
        if str(issue["处置方式"]) == ACTION_DROP:
            drop_mask |= mask

    actions: list[dict] = []
    for issue in issues:
        col = str(issue["列名"])
        if col not in masks:
            continue
        action = str(issue["处置方式"])
        mask = masks[col]
        if action == ACTION_NAN:
            work.loc[mask, col] = np.nan
        elif action == ACTION_FLAG:
            work[f"flag_{col}"] = mask.astype(int)
        actions.append({**issue, "处置方式": action})

    work = work.loc[~drop_mask].reset_index(drop=True)

    summary = {
        "dedupe_executed": bool(dedupe),
        "dedupe_removed": int(dedupe_removed),
        "rows_before": rows_before,
        "deleted_rows": int(drop_mask.sum()),
        "rows_after": int(len(work)),
        "actions": actions,
    }
    return work, summary


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def normal_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    half = z * math.sqrt(p * (1 - p) / n)
    return max(0.0, p - half), min(1.0, p + half)


def target_summary(df: pd.DataFrame, target: str, precision: str) -> dict:
    """目标比例、置信区间（按精度选方法）与不平衡等级、指标口径。"""
    n = int(len(df))
    positive = int((df[target] == 1).sum())
    ratio = positive / n if n else 0.0

    if precision == "严格":
        method = "Wilson"
        lower, upper = wilson_interval(positive, n)
    else:
        method = "正态近似"
        lower, upper = normal_interval(positive, n)

    if ratio < 0.10:
        level = "严重不平衡（正类 <10%）"
        metrics = {"主指标": "AUC、Recall、F1", "辅助指标": "KS、PR 曲线", "不用": "准确率"}
    elif ratio < 0.30:
        level = "中度不平衡（正类 10%–30%）"
        metrics = {"主指标": "AUC、F1", "辅助指标": "Recall", "不用": "只看准确率"}
    else:
        level = "接近均衡"
        metrics = {"主指标": "准确率、AUC", "辅助指标": "F1", "不用": "—"}

    return {
        "n": n,
        "positive": positive,
        "ratio": round(ratio, 6),
        "interval_method": method,
        "interval": [round(lower, 6), round(upper, 6)],
        "imbalance": level,
        "metrics": metrics,
    }


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def build_facts(
    source: dict,
    split_info: dict,
    target_missing: int,
    dedupe: dict,
    dedupe_executed: bool,
    error_summary: dict,
    target_info: dict,
) -> dict:
    notes: list[str] = []
    if not split_info["done"]:
        notes.append("未划分训练 / 测试集：全量统计，结论仅作特征工程依据，不用于模型评估。")
    else:
        notes.append("测试集未清洗：建模时按训练集规则套用。")
    if dedupe["duplicates"] and not dedupe_executed:
        notes.append("已保留完全重复行：存在信息泄漏与分布失真风险。")

    return {
        "阶段": "统合阶段（阶段 1–4）",
        "数据来源": source,
        "划分": {
            "是否划分": "是" if split_info["done"] else "否",
            "训练集行数": split_info["train_rows"],
            "测试集行数": split_info["test_rows"],
            "训练集正类条数": split_info["train_positive"],
            "测试集正类条数": split_info["test_positive"],
            "训练集占比": f"{round(split_info['ratio'] * 100)}%" if split_info["ratio"] is not None else "—",
            "随机种子": split_info["seed"],
        },
        "目标列缺失删除": {"条数": target_missing},
        "去重": {
            "完全重复行": dedupe["duplicates"],
            "重复占比": _pct(dedupe["ratio"]),
            "是否执行去重": "是" if dedupe_executed else "否",
            "去重前行数": dedupe["rows_before"],
            "去重后行数": dedupe["rows_after"],
            "去重前正类占比": _pct(dedupe["bad_rate_before"]),
            "去重后正类占比": _pct(dedupe["bad_rate_after"]),
        },
        "严重错误处置": {
            "问题列": error_summary["actions"],
            "删除行数": error_summary["deleted_rows"],
            "处置后行数": error_summary["rows_after"],
        },
        "目标变量": {
            "样本量": target_info["n"],
            "正类条数": target_info["positive"],
            "正类占比": _pct(target_info["ratio"]),
            "置信区间": f"[{_pct(target_info['interval'][0])}, {_pct(target_info['interval'][1])}]",
            "区间方法": target_info["interval_method"],
            "不平衡等级": target_info["imbalance"],
            "指标口径": target_info["metrics"],
        },
        "说明": notes,
    }


def render_stage_report(facts: dict) -> str:
    """统合阶段报告（确定性模板，数字全部来自 facts）。"""
    source = facts["数据来源"]
    split = facts["划分"]
    dedupe = facts["去重"]
    errors = facts["严重错误处置"]
    target = facts["目标变量"]

    lines = [
        "# 统合阶段报告（阶段 1–4）",
        "",
        "## 一、数据与划分",
        "",
        f"- 数据文件：{source['文件名']}（{source['行数']:,} 行 × {source['列数']} 列）",
        f"- 划分训练 / 测试集：{split['是否划分']}"
        + (
            f"（训练集 {split['训练集行数']:,} 行，测试集 {split['测试集行数']:,} 行；训练集正类 {split['训练集正类条数']:,} 条，测试集正类 {split['测试集正类条数']:,} 条；训练集占比 {split['训练集占比']}，随机种子 {split['随机种子']}）"
            if split["是否划分"] == "是"
            else "（全量统计）"
        ),
        f"- 目标列缺失丢弃：{facts['目标列缺失删除']['条数']:,} 行",
        "",
        "## 二、去重",
        "",
        f"- 完全重复行：{dedupe['完全重复行']:,} 行（{dedupe['重复占比']}）",
        f"- 是否执行去重：{dedupe['是否执行去重']}（去重前 {dedupe['去重前行数']:,} 行 → 去重后 {dedupe['去重后行数']:,} 行）",
        f"- 正类占比：去重前 {dedupe['去重前正类占比']} → 去重后 {dedupe['去重后正类占比']}",
        "",
        "## 三、严重错误处置",
        "",
    ]
    if errors["问题列"]:
        lines.extend(["| 列名 | 问题 | 条数 | 处置方式 |", "| --- | --- | ---: | --- |"])
        for item in errors["问题列"]:
            lines.append(f"| {item['列名']} | {item['问题']} | {item['条数']:,} | {item['处置方式']} |")
        lines.append("")
        lines.append(f"- 因删除行处置共减少：{errors['删除行数']:,} 行")
    else:
        lines.append("- 未发现非法 0 / 低于下限 / 高于上限的严重错误。")
    lines.extend([
        "",
        "## 四、目标变量分析",
        "",
        f"- 样本量：{target['样本量']:,}；正类：{target['正类条数']:,} 条（{target['正类占比']}）",
        f"- 95% 置信区间：{target['置信区间']}（{target['区间方法']}）",
        f"- 不平衡等级：{target['不平衡等级']}",
        f"- 指标口径：主指标 {target['指标口径']['主指标']}；辅助 {target['指标口径']['辅助指标']}；不用 {target['指标口径']['不用']}",
        "",
        "<!--TARGET_CHART-->",
        "",
        "## 五、说明",
        "",
    ])
    lines.extend(f"- {note}" for note in facts["说明"])
    lines.append("")
    lines.append("> 数字均来自本阶段程序计算；测试集仅划分、未清洗。")
    return "\n".join(lines)


def save_artifacts(session_dir: Path, train: pd.DataFrame, test: pd.DataFrame | None, cleaned: pd.DataFrame, facts: dict) -> None:
    """落盘：train / test / v1 与 facts，并登记版本。"""
    train.to_csv(Path(session_dir) / "train.csv", index=False, encoding="utf-8-sig")
    if test is not None:
        test.to_csv(Path(session_dir) / "test.csv", index=False, encoding="utf-8-sig")
    cleaned.to_csv(Path(session_dir) / "v1.csv", index=False, encoding="utf-8-sig")
    (Path(session_dir) / "facts_stage1_4.json").write_text(
        json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    versions_path = Path(session_dir) / "versions.json"
    versions = json.loads(versions_path.read_text(encoding="utf-8")) if versions_path.exists() else []
    versions.append({
        "version": "v1",
        "note": "统合阶段：清洗后训练集",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    versions_path.write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding="utf-8")
