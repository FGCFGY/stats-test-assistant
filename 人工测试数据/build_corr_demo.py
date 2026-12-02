# -*- coding: utf-8 -*-
"""生成关系卡三方法演示数据（corr_demo_3000.csv）。

三对变量直接按方法命名，方便在变量下拉里直接选：
- pearson_linear_x / pearson_linear_y：线性关系，规则应推荐 Pearson；
- spearman_monotonic_x / spearman_monotonic_y：单调非线性、右偏，规则应推荐 Spearman；
- permutation_dependence_x / permutation_dependence_y：三次型依赖，用于手动选置换检验。

数据为模拟数据，只用于演示方法差异，结论没有业务含义。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS = 3000
SEED = 20261203
OUTPUT = Path(__file__).with_name("corr_demo_3000.csv")


def build_frame() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)

    learner_id = [f"L{index:06d}" for index in range(1, N_ROWS + 1)]
    renewed = rng.binomial(1, 0.2, N_ROWS)

    # 1) Pearson：线性关系，偏度和离群都在阈值内。
    pearson_x = rng.normal(size=N_ROWS)
    pearson_y = 0.75 * pearson_x + rng.normal(0, 0.55, N_ROWS)

    # 2) Spearman：单调非线性 + 右偏，规则会推荐 Spearman。
    spearman_x = rng.uniform(-2, 2, N_ROWS)
    spearman_y = np.exp(1.2 * spearman_x) + rng.normal(0, 0.2, N_ROWS)

    # 3) 置换：三次型依赖，用于手动选择置换检验；Pearson 与 Spearman 差距明显。
    permutation_x = rng.normal(size=N_ROWS)
    permutation_y = 0.8 * permutation_x ** 3 + rng.normal(0, 0.8, N_ROWS)

    return pd.DataFrame({
        "learner_id": learner_id,
        "renewed": renewed,
        "pearson_linear_x": pearson_x,
        "pearson_linear_y": pearson_y,
        "spearman_monotonic_x": spearman_x,
        "spearman_monotonic_y": spearman_y,
        "permutation_dependence_x": permutation_x,
        "permutation_dependence_y": permutation_y,
    })


if __name__ == "__main__":
    frame = build_frame()
    frame.to_csv(OUTPUT, index=False, encoding="utf-8")
    print(f"写出 {OUTPUT}：{frame.shape[0]} 行 × {frame.shape[1]} 列")
    print("列名：", list(frame.columns))
