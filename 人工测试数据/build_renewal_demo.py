# -*- coding: utf-8 -*-
"""生成「在线职业教育 · 课程续报」模拟演示数据。

固定种子、可重复生成；校准只调整生成参数，不干预引擎计算。
统计口径直接复用 stat_agent 的实现，保证与产品里看到的 p 值一致。

用法：
    python 人工测试数据/build_renewal_demo.py
产物：
    人工测试数据/renewal_demo_6000.csv
    人工测试数据/calibration_report.md
"""

from __future__ import annotations

import hashlib
import itertools
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stat_agent import stats as engine_stats  # noqa: E402
from stat_agent.data_layer import infer_type  # noqa: E402
from stat_agent.panel import PanelCaliber, _apply_caliber  # noqa: E402

SEED = 20261201
N_TOTAL = 6000          # 含重复行的最终行数
DUPLICATE_ROWS = 40     # 完全重复行数
N_BASE = N_TOTAL - DUPLICATE_ROWS
N_POS = 1200
TARGET = "renewed"
GROUP_POS, GROUP_NEG = 1, 0

# 固定位置：重复行来源与极端值，与任何校准参数无关，保证每次生成一致
DUP_IDX = np.linspace(10, N_POS - 20, DUPLICATE_ROWS).astype(int)
EXT_IDX = np.array([5, 137, 289, 455, 701, 967])

OUT_CSV = Path(__file__).resolve().parent / "renewal_demo_6000.csv"
OUT_REPORT = Path(__file__).resolve().parent / "calibration_report.md"


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def _rng(tag: int) -> np.random.Generator:
    """每列一个独立种子，改一列不会打乱其他列的抽样。"""
    return np.random.default_rng(SEED + tag)


def _groups() -> np.ndarray:
    rng = _rng(1)
    labels = np.zeros(N_BASE, dtype=int)
    labels[rng.choice(N_BASE, N_POS, replace=False)] = 1
    return labels


def _beta_ppf(uniform: np.ndarray, mean: float, shape_sum: float, low: float, span: float) -> np.ndarray:
    """用 Beta 分布构造有界连续变量：固定均值，shape_sum 越小越偏、越散。"""
    p = (mean - low) / span
    a = p * shape_sum
    b = (1 - p) * shape_sum
    return low + span * np.clip(sps.beta.ppf(uniform, a, b), 0.0, 1.0)


def _caliber_p(df: pd.DataFrame, variable: str, missing: str, outlier: str) -> float:
    """按面板口径取样本后算 Welch p；与 stat_agent.panel 完全同一套代码。"""
    a, b, _ = _apply_caliber(
        df, TARGET, variable, GROUP_POS, GROUP_NEG, PanelCaliber(missing=missing, outlier=outlier)
    )
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    return float(engine_stats.welch_t(a, b)["p_value"])


def _methods_p(df: pd.DataFrame, variable: str) -> dict[str, float]:
    a, b, _ = _apply_caliber(
        df, TARGET, variable, GROUP_POS, GROUP_NEG, PanelCaliber(missing="remove", outlier="keep")
    )
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    return {
        "welch": float(engine_stats.welch_t(a, b)["p_value"]),
        "student": float(engine_stats.student_t(a, b)["p_value"]),
        "permutation": float(engine_stats.permutation_mean_test(a, b, B=1000, seed=42)["p_value"]),
    }


def _in_band(value: float, band: tuple[float, float]) -> bool:
    return band[0] <= value <= band[1]


def _band_gap(value: float, band: tuple[float, float]) -> float:
    if value < band[0]:
        return band[0] - value
    if value > band[1]:
        return value - band[1]
    return abs(value - (band[0] + band[1]) / 2) * 0.1


# --------------------------------------------------------------------------
# 各列生成
# --------------------------------------------------------------------------
def build_lesson(labels: np.ndarray, delta: float) -> np.ndarray:
    rng = _rng(2)
    g1 = np.clip(np.round(rng.normal(18.0 + delta, 4.5, N_POS)), 0, 30)
    g0 = np.clip(np.round(rng.normal(18.0, 4.6, N_BASE - N_POS)), 0, 30)
    out = np.empty(N_BASE)
    out[labels == 1] = g1
    out[labels == 0] = g0
    return out.astype(int)


def build_tickets(labels: np.ndarray) -> np.ndarray:
    """负二项（方差约为均值的 2.5 倍）；工单多的学员更不愿填满意度。"""
    rng = _rng(3)
    g1 = np.clip(rng.negative_binomial(0.87, 0.87 / (0.87 + 1.35), N_POS), 0, 12)
    g0 = np.clip(rng.negative_binomial(0.90, 0.90 / (0.90 + 1.30), N_BASE - N_POS), 0, 12)
    out = np.empty(N_BASE)
    out[labels == 1] = g1
    out[labels == 0] = g0
    return out.astype(int)


def build_satisfaction(labels: np.ndarray, tickets: np.ndarray, mean1: float, gap: float, shape0: float):
    """满意度 1–10；未续报组左偏、缺失多，中位数高于均值。"""
    rng = _rng(4)
    u1 = rng.random(N_POS)
    u0 = rng.random(N_BASE - N_POS)
    g1 = np.round(_beta_ppf(u1, mean1, 12.0, 1.0, 9.0), 1)
    g0 = np.round(_beta_ppf(u0, mean1 - gap, shape0, 1.0, 9.0), 1)

    m_rng = _rng(5)
    p0 = np.clip(0.26 + 0.06 * tickets[labels == 0], 0.0, 0.75)
    p1 = np.full(N_POS, 0.06)
    miss0 = m_rng.random(N_BASE - N_POS) < p0
    miss1 = m_rng.random(N_POS) < p1
    g0 = np.where(miss0, np.nan, g0)
    g1 = np.where(miss1, np.nan, g1)

    out = np.empty(N_BASE)
    out[labels == 1] = g1
    out[labels == 0] = g0
    return out


def build_spend(
    labels: np.ndarray, base_gap: float, ext_multiple: float, dup_scale: float, ext_count: int
) -> np.ndarray:
    """月均消费；极端值与企业客户重复行都落在固定位置，保证可复现。

    两组用同一个对数正态形状，只让中位数差 base_gap 控制基线效应，
    否则两组 sigma 不同会在中位数相同时凭空产生均值差。
    """
    rng = _rng(6)
    g1 = rng.lognormal(np.log(600), 0.30, N_POS)
    g0 = rng.lognormal(np.log(600 - base_gap), 0.30, N_BASE - N_POS)
    picked = EXT_IDX[:ext_count]
    g1[picked] = g1[picked] * ext_multiple
    g1[DUP_IDX] = g1[DUP_IDX] * dup_scale
    out = np.empty(N_BASE)
    out[labels == 1] = g1
    out[labels == 0] = g0
    return np.round(out).astype(int)


def build_tenure(labels: np.ndarray) -> np.ndarray:
    rng = _rng(7)
    g1 = np.clip(np.round(rng.normal(20.0, 9.0, N_POS)), 1, 48)
    g0 = np.clip(np.round(rng.normal(17.7, 8.5, N_BASE - N_POS)), 1, 48)
    out = np.empty(N_BASE)
    out[labels == 1] = g1
    out[labels == 0] = g0
    return out.astype(int)


def build_income(labels: np.ndarray, gap: float, rate0: float) -> np.ndarray:
    """申报月收入：拒答码只出现在未续报组（流失学员更常敷衍问卷）。"""
    rng = _rng(8)
    g1 = np.round(rng.normal(9500 + gap, 3200, N_POS))
    g0 = np.round(rng.normal(9500, 3200, N_BASE - N_POS))
    count = int(round(len(g0) * rate0))
    if count:
        pick = rng.choice(len(g0), count, replace=False)
        g0[pick[: count // 2]] = 98
        g0[pick[count // 2 :]] = 99
    out = np.empty(N_BASE)
    out[labels == 1] = g1
    out[labels == 0] = g0
    return out.astype(int)


CHANNELS = ["官网", "代理", "转介绍", "广告"]
EDU_LEVELS = [1, 2, 3, 4]


def build_meta(labels: np.ndarray) -> dict[str, np.ndarray]:
    rng = _rng(9)
    channel = rng.choice(CHANNELS, N_BASE, p=[0.40, 0.25, 0.20, 0.15])
    education = rng.choice(EDU_LEVELS, N_BASE, p=[0.15, 0.45, 0.30, 0.10])
    auto = (rng.random(N_BASE) < np.where(labels == 1, 0.55, 0.30)).astype(int)
    start = date(2023, 1, 1)
    days = rng.integers(0, 910, N_BASE)
    signup = [(start + timedelta(days=int(item))).isoformat() for item in days]
    topics = ["课程节奏", "答疑响应", "作业批改", "直播画质", "资料更新"]
    states = ["反馈已记录", "等待回访", "已电话沟通", "转教研处理", "学员暂无异议"]
    remarks = [
        f"客服备注：{topics[rng.integers(0, 5)]}{states[rng.integers(0, 5)]}-{rng.integers(1, 500):03d}"
        for _ in range(N_BASE)
    ]
    return {
        "learner_id": np.array([f"L{index:06d}" for index in range(1, N_BASE + 1)]),
        "channel": channel,
        "edu_level": education,
        "auto_renew": auto,
        "signup_date": np.array(signup),
        "record_source": np.full(N_BASE, "CRM"),
        "remark": np.array(remarks),
    }


# --------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------
def build_frame(params: dict) -> pd.DataFrame:
    labels = _groups()
    tickets = build_tickets(labels)
    meta = build_meta(labels)
    frame = pd.DataFrame(
        {
            "learner_id": meta["learner_id"],
            TARGET: labels,
            "lesson_count_30d": build_lesson(labels, params["lesson_delta"]),
            "satisfaction_score": build_satisfaction(
                labels, tickets, params["sat_mean1"], params["sat_gap"], params["sat_shape0"]
            ),
            "monthly_spend": build_spend(
                labels,
                params["spend_base_gap"],
                params["spend_ext_multiple"],
                params["spend_dup_scale"],
                params["spend_ext_count"],
            ),
            "tenure_months": build_tenure(labels),
            "ticket_count_90d": tickets,
            "declared_income": build_income(labels, params["income_gap"], params["income_rate0"]),
            "channel": meta["channel"],
            "edu_level": meta["edu_level"],
            "auto_renew": meta["auto_renew"],
            "signup_date": meta["signup_date"],
            "record_source": meta["record_source"],
            "remark": meta["remark"],
        }
    )

    # 完全重复行：固定取自续报组，位置与数值都不随校准变化
    duplicates = frame[frame[TARGET] == GROUP_POS].iloc[DUP_IDX]
    frame = pd.concat([frame, duplicates], ignore_index=True)

    order = _rng(11).permutation(len(frame))
    return frame.iloc[order].reset_index(drop=True)


# --------------------------------------------------------------------------
# 校准
# --------------------------------------------------------------------------
BANDS = {
    "lesson": (0.06, 0.09),
    "sat_remove": (0.02, 0.045),
    "sat_median": (0.15, 0.35),
    "spend_keep": (0.02, 0.045),
    "spend_winsor": (0.20, 1.0),
    "spend_iqr": (0.10, 1.0),
    "spend_dedup": (0.05, 0.20),
    "income_off": (0.001, 0.02),
    "income_on": (0.30, 1.0),
    "tenure_max": (0.0, 0.001),
    "ticket_min": (0.30, 1.0),
}


def calibrate() -> tuple[dict, pd.DataFrame, list[str]]:
    """在候选参数里挑一组让所有目标带同时成立的组合；不满足时报告最接近的一组。"""
    params = {
        "lesson_delta": 0.20,
        "sat_mean1": 7.60,
        "sat_gap": 0.08,
        "sat_shape0": 10.0,
        "spend_base_gap": 0.0,
        "spend_ext_count": 2,
        "spend_ext_multiple": 9.0,
        "spend_dup_scale": 1.10,
        "income_gap": 70.0,
        "income_rate0": 0.02,
    }
    notes: list[str] = []

    # 1) α 轴：三种方法的 p 都落在 0.06–0.09
    best = None
    for delta in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24):
        params["lesson_delta"] = delta
        ps = _methods_p(build_frame(params), "lesson_count_30d")
        gap = max(_band_gap(value, BANDS["lesson"]) for value in ps.values())
        if best is None or gap < best[0]:
            best = (gap, delta, ps)
    params["lesson_delta"] = best[1]
    notes.append(f"lesson 轴：delta={best[1]}，p={ {k: round(v, 4) for k, v in best[2].items()} }")

    # 2) 缺失轴：remove 显著、median 不显著、mean 的 p 更小
    best = None
    for gap_mean, shape0 in itertools.product(
        (0.06, 0.07, 0.08, 0.085, 0.09), (8.0, 10.0, 12.0, 14.0, 16.0, 18.0)
    ):
        params["sat_gap"] = gap_mean
        params["sat_shape0"] = shape0
        frame = build_frame(params)
        p_remove = _caliber_p(frame, "satisfaction_score", "remove", "keep")
        p_median = _caliber_p(frame, "satisfaction_score", "median", "keep")
        p_mean = _caliber_p(frame, "satisfaction_score", "mean", "keep")
        ok = (
            _in_band(p_remove, BANDS["sat_remove"])
            and _in_band(p_median, BANDS["sat_median"])
            and p_mean < p_remove
        )
        gap = _band_gap(p_remove, BANDS["sat_remove"]) + _band_gap(p_median, BANDS["sat_median"])
        if best is None or (ok, -gap) > (best[0], -best[1]):
            best = (ok, gap, gap_mean, shape0, (p_remove, p_median, p_mean))
    params["sat_gap"], params["sat_shape0"] = best[2], best[3]
    notes.append(
        f"satisfaction 轴：gap={best[2]} shape0={best[3]}，"
        f"p_remove={best[4][0]:.4f} p_median={best[4][1]:.4f} p_mean={best[4][2]:.4f}"
    )

    # 3) 离群 + 去重轴：keep 显著、缩尾不显著、去重后跨线
    best = None
    for base_gap, ext_count, multiple, dup_scale in itertools.product(
        (-2.0, 0.0, 2.0), (3, 4, 5, 6), (10.0, 20.0, 30.0), (1.10, 1.14, 1.18, 1.22)
    ):
        params.update(
            spend_base_gap=base_gap,
            spend_ext_count=ext_count,
            spend_ext_multiple=multiple,
            spend_dup_scale=dup_scale,
        )
        frame = build_frame(params)
        p_keep = _caliber_p(frame, "monthly_spend", "remove", "keep")
        p_winsor = _caliber_p(frame, "monthly_spend", "remove", "winsorize")
        p_iqr = _caliber_p(frame, "monthly_spend", "remove", "iqr")
        p_dedup = _caliber_p(frame.drop_duplicates(), "monthly_spend", "remove", "keep")
        ok = (
            _in_band(p_keep, BANDS["spend_keep"])
            and _in_band(p_winsor, BANDS["spend_winsor"])
            and _in_band(p_iqr, BANDS["spend_iqr"])
            and _in_band(p_dedup, BANDS["spend_dedup"])
        )
        gap = (
            _band_gap(p_keep, BANDS["spend_keep"])
            + _band_gap(p_winsor, BANDS["spend_winsor"])
            + _band_gap(p_dedup, BANDS["spend_dedup"])
        )
        # 同样在带内时，优先选离边界更远的一组，避免“刚好达标”
        center = abs(p_keep - 0.030) + abs(p_dedup - 0.090)
        if best is None or (ok, -gap - 0.05 * center) > (best[0], -best[1] - 0.05 * best[7]):
            best = (
                ok,
                gap,
                base_gap,
                ext_count,
                multiple,
                dup_scale,
                (p_keep, p_winsor, p_iqr, p_dedup),
                center,
            )
    params.update(
        spend_base_gap=best[2],
        spend_ext_count=best[3],
        spend_ext_multiple=best[4],
        spend_dup_scale=best[5],
    )
    notes.append(
        f"spend 轴：base_gap={best[2]} ext={best[3]}×{best[4]} dup_scale={best[5]}，"
        f"p_keep={best[6][0]:.4f} p_winsor={best[6][1]:.4f} p_iqr={best[6][2]:.4f} p_dedup={best[6][3]:.4f}"
    )

    # 4) 哨兵轴：不开哨兵“假显著”，开启后不显著
    best = None
    for gap_true, rate0 in itertools.product((50.0, 60.0, 70.0, 80.0), (0.015, 0.02, 0.025, 0.03)):
        params["income_gap"] = gap_true
        params["income_rate0"] = rate0
        frame = build_frame(params)
        p_off = _caliber_p(frame, "declared_income", "remove", "keep")
        masked = frame.copy()
        masked["declared_income"] = masked["declared_income"].where(
            ~masked["declared_income"].isin([98, 99])
        )
        p_on = _caliber_p(masked, "declared_income", "remove", "keep")
        ok = _in_band(p_off, BANDS["income_off"]) and _in_band(p_on, BANDS["income_on"])
        gap = _band_gap(p_off, BANDS["income_off"]) + _band_gap(p_on, BANDS["income_on"])
        if best is None or (ok, -gap) > (best[0], -best[1]):
            best = (ok, gap, gap_true, rate0, (p_off, p_on))
    params["income_gap"], params["income_rate0"] = best[2], best[3]
    notes.append(f"income 轴：gap={best[2]} rate0={best[3]}，p_off={best[4][0]:.4f} p_on={best[4][1]:.4f}")

    return params, build_frame(params), notes


# --------------------------------------------------------------------------
# 校验与报告
# --------------------------------------------------------------------------
EXPECTED_TYPES = {
    "learner_id": "id",
    TARGET: "binary",
    "lesson_count_30d": "count",
    "satisfaction_score": "continuous",
    "monthly_spend": "continuous",
    "tenure_months": "continuous",
    "ticket_count_90d": "count",
    "declared_income": "continuous",
    "channel": "categorical",
    "edu_level": "categorical",
    "auto_renew": "binary",
    "signup_date": "datetime",
    "record_source": "constant",
    "remark": "text",
}


def verify(frame: pd.DataFrame) -> tuple[dict, list[str]]:
    rows: dict[str, float] = {}
    issues: list[str] = []

    for column, expected in EXPECTED_TYPES.items():
        actual = infer_type(frame[column], column)
        if actual != expected:
            issues.append(f"类型不符：{column} 期望 {expected}，实际 {actual}")

    ps = _methods_p(frame, "lesson_count_30d")
    rows.update({f"lesson_{key}": value for key, value in ps.items()})

    for caliber in ("remove", "mean", "median", "empirical"):
        rows[f"sat_{caliber}"] = _caliber_p(frame, "satisfaction_score", caliber, "keep")

    rows["spend_keep"] = _caliber_p(frame, "monthly_spend", "remove", "keep")
    rows["spend_winsor"] = _caliber_p(frame, "monthly_spend", "remove", "winsorize")
    rows["spend_iqr"] = _caliber_p(frame, "monthly_spend", "remove", "iqr")

    rows["tenure_max"] = max(
        _caliber_p(frame, "tenure_months", missing, outlier)
        for missing in ("remove", "mean", "median", "empirical")
        for outlier in ("keep", "iqr", "winsorize")
    )
    rows["ticket_min"] = min(
        _caliber_p(frame, "ticket_count_90d", missing, outlier)
        for missing in ("remove", "mean", "median", "empirical")
        for outlier in ("keep", "iqr", "winsorize")
    )

    rows["income_off"] = _caliber_p(frame, "declared_income", "remove", "keep")
    masked = frame.copy()
    masked["declared_income"] = masked["declared_income"].where(
        ~masked["declared_income"].isin([98, 99])
    )
    rows["income_on"] = _caliber_p(masked, "declared_income", "remove", "keep")

    deduped = frame.drop_duplicates()
    rows["spend_dedup"] = _caliber_p(deduped, "monthly_spend", "remove", "keep")
    rows["dedup_n"] = float(len(deduped))

    checks = [
        ("lesson_welch", BANDS["lesson"]),
        ("lesson_student", BANDS["lesson"]),
        ("lesson_permutation", BANDS["lesson"]),
        ("sat_remove", BANDS["sat_remove"]),
        ("sat_median", BANDS["sat_median"]),
        ("spend_keep", BANDS["spend_keep"]),
        ("spend_winsor", BANDS["spend_winsor"]),
        ("spend_iqr", BANDS["spend_iqr"]),
        ("spend_dedup", BANDS["spend_dedup"]),
        ("tenure_max", BANDS["tenure_max"]),
        ("ticket_min", BANDS["ticket_min"]),
        ("income_off", BANDS["income_off"]),
        ("income_on", BANDS["income_on"]),
    ]
    for key, band in checks:
        if not _in_band(rows[key], band):
            issues.append(f"p 不在目标带：{key}={rows[key]:.4f}，期望 {band}")

    if not rows["sat_mean"] < rows["sat_remove"]:
        issues.append("组内均值填充的 p 没有小于移除缺失的 p")
    if rows["dedup_n"] != N_BASE:
        issues.append(f"去重后行数异常：{rows['dedup_n']}，期望 {N_BASE}")

    return rows, issues


def write_report(frame: pd.DataFrame, params: dict, p_values: dict, issues: list[str], notes: list[str]) -> None:
    labels = frame[TARGET]
    sat = frame["satisfaction_score"]
    sat0 = sat[labels == 0]
    sat1 = sat[labels == 1]
    lines = [
        "# 校准报告 · 模拟演示数据",
        "",
        "> 由 `build_renewal_demo.py` 自动生成；p 值全部由 `stat_agent` 计算，未做任何硬编码。",
        "",
        "## 1. 选定参数",
        "",
        "| 参数 | 值 |",
        "| --- | --- |",
    ]
    for key, value in params.items():
        lines.append(f"| `{key}` | {value} |")
    lines += [
        "",
        "## 2. 数据概况",
        "",
        f"- 行数：{len(frame)}（含 {DUPLICATE_ROWS} 行完全重复），列数：{frame.shape[1]}",
        f"- 目标 `{TARGET}`：1 有 {int((labels == 1).sum())} 行，0 有 {int((labels == 0).sum())} 行",
        f"- `satisfaction_score` 缺失 {int(sat.isna().sum())} 行："
        f"续报组 {int(sat1.isna().sum())}/{len(sat1)}，未续报组 {int(sat0.isna().sum())}/{len(sat0)}",
        f"- 满意度：续报组均值 {sat1.mean():.3f}，未续报组均值 {sat0.mean():.3f}；"
        f"未续报组中位数比均值高 {sat0.median() - sat0.mean():.3f}",
        "",
        "## 3. 实测 p 值",
        "",
        "| 变量 | 口径 | p 值 | 目标带 |",
        "| --- | --- | --- | --- |",
    ]
    rows = [
        ("lesson_count_30d", "Welch t", "lesson_welch", "(0.06, 0.09)"),
        ("lesson_count_30d", "Student t", "lesson_student", "(0.06, 0.09)"),
        ("lesson_count_30d", "置换检验", "lesson_permutation", "(0.06, 0.09)"),
        ("satisfaction_score", "移除缺失", "sat_remove", "(0.02, 0.045)"),
        ("satisfaction_score", "组内均值填充", "sat_mean", "< 移除缺失"),
        ("satisfaction_score", "组内中位数填充", "sat_median", "(0.15, 0.35)"),
        ("satisfaction_score", "组内经验分布填充", "sat_empirical", "≈ 移除缺失"),
        ("monthly_spend", "保留离群", "spend_keep", "(0.02, 0.045)"),
        ("monthly_spend", "1%–99% 缩尾", "spend_winsor", "> 0.20"),
        ("monthly_spend", "IQR 剔除", "spend_iqr", "> 0.10"),
        ("monthly_spend", "去重后", "spend_dedup", "(0.05, 0.15)"),
        ("tenure_months", "12 种组合最大值", "tenure_max", "< 0.001"),
        ("ticket_count_90d", "12 种组合最小值", "ticket_min", "> 0.30"),
        ("declared_income", "哨兵关闭", "income_off", "(0.001, 0.02)"),
        ("declared_income", "哨兵开启", "income_on", "> 0.30"),
    ]
    for variable, caliber, key, band in rows:
        lines.append(f"| `{variable}` | {caliber} | {p_values[key]:.4f} | {band} |")

    lines += ["", "## 4. 校准过程记录", ""]
    lines += [f"- {item}" for item in notes]
    lines += ["", "## 5. 校验结果", ""]
    if issues:
        lines += [f"- 未通过：{item}" for item in issues]
    else:
        lines.append("- 全部目标带通过。")
    lines += [
        "",
        "## 6. 使用提醒",
        "",
        "- 这是为演示口径敏感性而构造的模拟数据，不代表任何真实总体。",
        "- 演示顺序建议：`lesson_count_30d` 拖 α → `satisfaction_score` 换缺失口径 → "
        "`monthly_spend` 换离群口径 → `declared_income` 开关哨兵 → 切去重看 A_i。",
        "",
    ]
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    params, frame, notes = calibrate()
    p_values, issues = verify(frame)
    frame.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_report(frame, params, p_values, issues, notes)

    print(f"已生成 {OUT_CSV.name}：{frame.shape[0]} 行 × {frame.shape[1]} 列")
    print(f"SHA-256: {hashlib.sha256(OUT_CSV.read_bytes()).hexdigest()}")
    for key in (
        "lesson_welch",
        "lesson_student",
        "lesson_permutation",
        "sat_remove",
        "sat_median",
        "spend_keep",
        "spend_winsor",
        "spend_dedup",
        "income_off",
        "income_on",
        "tenure_max",
        "ticket_min",
    ):
        print(f"  {key:18s} {p_values[key]:.4f}")
    if issues:
        print("校验未通过：")
        for item in issues:
            print(f"  - {item}")
        return 1
    print("全部目标带通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
