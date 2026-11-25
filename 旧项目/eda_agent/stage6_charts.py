# -*- coding: utf-8 -*-
"""阶段 6 · 图表渲染：连续型直方图、离散型频数条形图。

图表形式与 Credits_EDA1-6.ipynb 的第 6 章对齐：
- 连续型：bins='auto' 直方图；右偏且非负时画 log1p 预览；
- 离散型：频数条形图，柱顶标频数；nunique 大于 10 时标签旋转。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False


def _slug(column: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(column)).strip("._") or "column"
    return f"{safe[:30]}_{hashlib.sha1(str(column).encode('utf-8')).hexdigest()[:6]}"


def _grid(count: int, columns: int) -> tuple:
    columns = max(1, int(columns))
    rows = max(1, int(np.ceil(count / columns)))
    return plt.subplots(nrows=rows, ncols=columns, figsize=(7 * columns, 3.2 * rows))


def render_continuous(df: pd.DataFrame, columns: list[str], out_dir: Path, rules: dict) -> dict | None:
    if not columns:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = _grid(len(columns), int(rules["limits"]["chart_columns"]))
    axes = np.atleast_1d(axes).flatten()
    for index, column in enumerate(columns):
        ax = axes[index]
        series = df[column].dropna()
        if series.empty:
            ax.axis("off")
            continue
        skew = float(series.skew()) if len(series) >= 3 else 0.0
        if np.isnan(skew):
            skew = 0.0
        if skew > 0 and float(series.min()) >= 0:
            values = np.log1p(series)
            title = f"{column}（log1p，偏度 {skew:.2f}）"
        else:
            values = series
            title = f"{column}（偏度 {skew:.2f}）"
        ax.hist(values, bins="auto", color="#4C78A8", edgecolor="white")
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("频数")
    for ax in axes[len(columns):]:
        ax.axis("off")
    plt.tight_layout()
    path = out_dir / "continuous_grid.png"
    fig.savefig(path, dpi=int(rules["limits"].get("chart_dpi", 120)))
    plt.close(fig)
    return {"path": str(path), "columns": columns}


def render_discrete(df: pd.DataFrame, columns: list[str], out_dir: Path, rules: dict) -> dict | None:
    if not columns:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = _grid(len(columns), int(rules["limits"]["chart_columns"]))
    axes = np.atleast_1d(axes).flatten()
    for index, column in enumerate(columns):
        ax = axes[index]
        series = df[column].dropna()
        if series.empty:
            ax.axis("off")
            continue
        counts = series.value_counts()
        if len(counts) > 20:
            counts = counts.head(20)
            suffix = "，显示前 20 个取值"
        else:
            counts = counts.sort_index()
            suffix = ""
        positions = np.arange(len(counts))
        ax.bar(positions, counts.values, color="#4C78A8")
        ax.set_xticks(positions)
        ax.set_xticklabels(
            [str(value) for value in counts.index],
            rotation=90 if len(counts) > 10 else 0,
            fontsize=7,
        )
        for position, value in zip(positions, counts.values):
            ax.text(position, value, f"{int(value):,}", ha="center", va="bottom", fontsize=6, rotation=90 if len(counts) > 10 else 0)
        ax.set_title(f"{column}（n={len(series):,}，nunique={series.nunique()}{suffix}）", fontsize=9)
        ax.set_ylabel("频数")
        ax.margins(y=0.15)
    for ax in axes[len(columns):]:
        ax.axis("off")
    plt.tight_layout()
    path = out_dir / "discrete_grid.png"
    fig.savefig(path, dpi=int(rules["limits"].get("chart_dpi", 120)))
    plt.close(fig)
    return {"path": str(path), "columns": columns}


def render_all(session_dir: Path, facts: dict, rules: dict) -> dict:
    """按 facts 中的类型分组渲染图表，返回 {continuous, discrete}。"""
    v1_path = session_dir / "v1.csv"
    df = pd.read_csv(v1_path)
    out_dir = session_dir / "stage6" / "charts"
    continuous = [item["column"] for item in facts["columns"] if item["type"] == "continuous"]
    discrete = [
        item["column"]
        for item in facts["columns"]
        if item["type"] in ("categorical", "binary", "count")
    ]
    return {
        "continuous": render_continuous(df, continuous, out_dir, rules),
        "discrete": render_discrete(df, discrete, out_dir, rules),
    }
