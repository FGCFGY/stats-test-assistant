# -*- coding: utf-8 -*-
"""示例数据集清单：落地页「载入示例数据」下拉的内容来源。

清单只描述“哪份文件、叫什么、是什么性质”，不参与 A 的任何判定。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stat_agent.data_layer import DataLayerError, load_csv

from .session import PROJECT_ROOT


@dataclass(frozen=True)
class DemoDataset:
    """一份可直接载入的示例数据。"""

    id: str
    label: str
    path: Path
    kind: str          # synthetic = 自建模拟；legacy = 历史实测样例
    note: str


DEMO_DATASETS: tuple[DemoDataset, ...] = (
    DemoDataset(
        id="renewal_demo",
        label="在线职业教育 · 课程续报（模拟）",
        path=PROJECT_ROOT / "人工测试数据" / "renewal_demo_6000.csv",
        kind="synthetic",
        note="自建模拟数据：含缺失、离群与拒答码，用来演示口径敏感性。",
    ),
    DemoDataset(
        id="corr_demo",
        label="相关三方法演示（模拟）",
        path=PROJECT_ROOT / "人工测试数据" / "corr_demo_3000.csv",
        kind="synthetic",
        note="自建模拟：pearson_linear / spearman_monotonic / permutation_dependence 三对变量，变量名直接对应方法。",
    ),
    DemoDataset(
        id="credit_sample",
        label="信用评分样例（历史实测）",
        path=PROJECT_ROOT / "examples" / "credit_risk_numeric.csv",
        kind="legacy",
        note="早期测试用的公开样例数据，只作对照。",
    ),
)

DEFAULT_DATASET_ID = DEMO_DATASETS[0].id


def get_dataset(dataset_id: str | None) -> DemoDataset | None:
    """按 id 取数据集；不传则返回默认项；未知 id 返回 None。"""
    if not dataset_id:
        return DEMO_DATASETS[0]
    for item in DEMO_DATASETS:
        if item.id == dataset_id:
            return item
    return None


def dataset_summary(item: DemoDataset) -> dict:
    """给前端用的摘要：文件名、行列数、是否可用。读不到就标不可用，不抛错。"""
    summary = {
        "id": item.id,
        "label": item.label,
        "kind": item.kind,
        "note": item.note,
        "file": item.path.name,
        "available": item.path.exists(),
        "n_total": None,
        "n_columns": None,
    }
    if not summary["available"]:
        return summary
    try:
        frame, _ = load_csv(item.path)
    except DataLayerError:
        summary["available"] = False
        return summary
    summary["n_total"] = int(len(frame))
    summary["n_columns"] = int(frame.shape[1])
    return summary
