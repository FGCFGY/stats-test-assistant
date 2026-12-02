# -*- coding: utf-8 -*-
"""示例数据集清单接口：只读，供落地页下拉使用。"""

from __future__ import annotations

from fastapi import APIRouter

from .datasets import DEFAULT_DATASET_ID, DEMO_DATASETS, dataset_summary
from .envelope import ok

router = APIRouter(prefix="/api", tags=["datasets"])


@router.get("/datasets")
def list_datasets() -> dict:
    """返回可选示例数据集；默认项排第一。"""
    return ok({
        "default": DEFAULT_DATASET_ID,
        "items": [dataset_summary(item) for item in DEMO_DATASETS],
    })
