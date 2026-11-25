# -*- coding: utf-8 -*-
"""契约终检：目标列与字段映射完整性。"""

from __future__ import annotations

import pandas as pd

VALID_FAMILIES = ("逾期类", "额度使用类", "负债收入类", "人口属性类", "账户数量类", "其他")
VALUE_KINDS = ("金额", "计数", "比率", "年龄", "类别", "不确定")
ORDINAL_OPTIONS = ("是", "否", "不确定")
IGNORE_VALUE = "忽略"


def validate_target(df: pd.DataFrame, target: str) -> list[str]:
    problems: list[str] = []
    if target not in df.columns:
        return [f"目标列 {target} 不在数据里。"]

    series = df[target].dropna()
    if series.empty:
        return ["目标列全部为空，无法作为 0/1 标签使用。"]

    values = set(series.unique().tolist())
    if not values <= {0, 1}:
        problems.append("目标列存在 0 / 1 以外的取值，不满足二分类目标契约。")
    elif values != {0, 1}:
        problems.append("目标列只有一个类别，无法做二分类分析。")
    return problems


def validate_mapping(columns: list[str], mapping: pd.DataFrame) -> list[str]:
    """每一列必须指定变量族或标记忽略，不允许跳过。"""
    if mapping.empty:
        return ["字段映射表为空。"]

    missing: list[str] = []
    for col in columns:
        row = mapping[mapping["列名"] == col]
        if row.empty:
            missing.append(f"{col}（未出现在映射表）")
            continue
        family = str(row.iloc[0]["变量族"]).strip()
        if family not in (*VALID_FAMILIES, IGNORE_VALUE):
            missing.append(f"{col}（未指定变量族或标记忽略）")
            continue

        value_kind = str(row.iloc[0].get("值类型", "不确定")).strip() or "不确定"
        if value_kind not in VALUE_KINDS:
            missing.append(f"{col}（值类型不合法：{value_kind}）")

        ordinal = str(row.iloc[0].get("是否有序", "不确定")).strip() or "不确定"
        if ordinal not in ORDINAL_OPTIONS:
            missing.append(f"{col}（是否有序不合法：{ordinal}）")

    if missing:
        return ["以下列还没有完成映射：" + "、".join(missing)]
    return []
