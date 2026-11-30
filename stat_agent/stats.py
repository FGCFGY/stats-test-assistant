# -*- coding: utf-8 -*-
"""均值卡的方法适配器：Welch / Student / 置换 / Hedges' g / AUC。"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np
from scipy import stats as sps

from .models import EffectSize


def _array(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    return arr


def _safe_var(values: np.ndarray) -> float:
    return float(np.var(values, ddof=1)) if len(values) > 1 else 0.0


def _empty_result(method: str, message: str) -> dict:
    return {
        "method": method,
        "estimate": None,
        "ci_low": None,
        "ci_high": None,
        "statistic": None,
        "df": None,
        "standard_error": None,
        "p_value": None,
        "warnings": [message],
    }


def welch_t(a: Iterable[float], b: Iterable[float], alpha: float = 0.05) -> dict:
    a, b = _array(a), _array(b)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return _empty_result("welch_t", "每组至少 2 行才能计算方差")
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = _safe_var(a), _safe_var(b)
    diff = m1 - m2
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0:
        p = 1.0 if diff == 0 else 0.0
        return {
            "method": "welch_t",
            "estimate": diff,
            "ci_low": diff,
            "ci_high": diff,
            "statistic": 0.0 if diff == 0 else math.copysign(math.inf, diff),
            "df": float(n1 + n2 - 2),
            "standard_error": 0.0,
            "p_value": p,
            "warnings": ["两组方差均为 0，t 统计量退化"],
        }
    df_den = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    df = (v1 / n1 + v2 / n2) ** 2 / df_den if df_den > 0 else float(n1 + n2 - 2)
    t_value = diff / se
    p_value = float(2 * sps.t.sf(abs(t_value), df))
    t_crit = float(sps.t.ppf(1 - alpha / 2, df))
    return {
        "method": "welch_t",
        "estimate": diff,
        "ci_low": diff - t_crit * se,
        "ci_high": diff + t_crit * se,
        "statistic": t_value,
        "df": df,
        "standard_error": se,
        "p_value": p_value,
        "warnings": [],
    }


def student_t(a: Iterable[float], b: Iterable[float], alpha: float = 0.05) -> dict:
    a, b = _array(a), _array(b)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return _empty_result("student_t", "每组至少 2 行才能计算方差")
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = _safe_var(a), _safe_var(b)
    diff = m1 - m2
    pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    se = math.sqrt(pooled * (1 / n1 + 1 / n2))
    df = float(n1 + n2 - 2)
    if se == 0:
        p = 1.0 if diff == 0 else 0.0
        return {
            "method": "student_t",
            "estimate": diff,
            "ci_low": diff,
            "ci_high": diff,
            "statistic": 0.0 if diff == 0 else math.copysign(math.inf, diff),
            "df": df,
            "standard_error": 0.0,
            "p_value": p,
            "warnings": ["合并方差为 0，t 统计量退化"],
        }
    t_value = diff / se
    p_value = float(2 * sps.t.sf(abs(t_value), df))
    t_crit = float(sps.t.ppf(1 - alpha / 2, df))
    return {
        "method": "student_t",
        "estimate": diff,
        "ci_low": diff - t_crit * se,
        "ci_high": diff + t_crit * se,
        "statistic": t_value,
        "df": df,
        "standard_error": se,
        "p_value": p_value,
        "warnings": [],
    }


def t_critical_values(
    df: float | None, alpha: float, standard_error: float | None
) -> tuple[float | None, float | None]:
    """双侧 t 检验在均值差尺度上的拒绝域边界。"""
    if df is None or standard_error is None or df <= 0 or standard_error <= 0:
        return None, None
    low = float(sps.t.ppf(alpha / 2, df) * standard_error)
    high = float(sps.t.ppf(1 - alpha / 2, df) * standard_error)
    return low, high


def percentile_interval(
    values: Iterable[float], alpha: float
) -> tuple[float | None, float | None]:
    """双侧经验分布的拒绝域边界。"""
    arr = _array(values)
    if len(arr) < 2:
        return None, None
    low, high = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def bootstrap_mean_diff_ci(
    a: np.ndarray, b: np.ndarray, B: int = 2000, seed: int = 42, alpha: float = 0.05
) -> tuple[float | None, float | None]:
    if len(a) < 2 or len(b) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    for index in range(B):
        sample_a = a[rng.integers(0, len(a), len(a))]
        sample_b = b[rng.integers(0, len(b), len(b))]
        diffs[index] = sample_a.mean() - sample_b.mean()
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def permutation_mean_test(
    a: Iterable[float], b: Iterable[float], B: int = 2000, seed: int = 42, alpha: float = 0.05,
    progress_callback: Callable[[str, int, int], None] | None = None,
    return_null: bool = False,
) -> dict:
    a, b = _array(a), _array(b)
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return _empty_result("permutation_mean", "每组至少 2 行才能做置换")
    observed = float(np.mean(a) - np.mean(b))
    combined = np.concatenate([a, b])
    rng = np.random.default_rng(seed)
    null_diffs = np.empty(B) if return_null else None
    count = 0
    for index in range(B):
        permuted = rng.permutation(combined)
        diff = float(permuted[:n1].mean() - permuted[n1:].mean())
        if null_diffs is not None:
            null_diffs[index] = diff
        if abs(diff) >= abs(observed) - 1e-12:
            count += 1
        if progress_callback is not None and ((index + 1) % 50 == 0 or index + 1 == B):
            progress_callback("permutation", index + 1, B)
    p_value = (count + 1) / (B + 1)
    result = {
        "method": "permutation_mean",
        "estimate": observed,
        "ci_low": None,
        "ci_high": None,
        "statistic": observed,
        "df": None,
        "standard_error": None,
        "p_value": float(p_value),
        "warnings": [f"置换次数 B={B}；CI 由共享 bootstrap 计算"],
    }
    if null_diffs is not None:
        result["null_distribution"] = null_diffs
    return result


def _hedges_g_value(a: np.ndarray, b: np.ndarray) -> float | None:
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return None
    v1, v2 = _safe_var(a), _safe_var(b)
    pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    if pooled <= 0:
        return None
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled) * correction)


def hedges_g(a: Iterable[float], b: Iterable[float], B: int = 2000, seed: int = 42) -> EffectSize:
    a, b = _array(a), _array(b)
    value = _hedges_g_value(a, b)
    if value is None:
        return EffectSize("hedges_g", None, None, None, "方差为 0 或样本不足")
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(B):
        sample_a = a[rng.integers(0, len(a), len(a))]
        sample_b = b[rng.integers(0, len(b), len(b))]
        item = _hedges_g_value(sample_a, sample_b)
        if item is not None and math.isfinite(item):
            samples.append(item)
    if len(samples) < max(20, B // 10):
        return EffectSize("hedges_g", value, None, None, "bootstrap 有效样本不足")
    low, high = np.percentile(samples, [2.5, 97.5])
    return EffectSize("hedges_g", value, float(low), float(high))


def _auc_value(a: np.ndarray, b: np.ndarray) -> float | None:
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return None
    combined = np.concatenate([a, b])
    ranks = sps.rankdata(combined)
    rank_sum_a = float(ranks[:n1].sum())
    u_value = rank_sum_a - n1 * (n1 + 1) / 2
    return float(u_value / (n1 * n2))


def auc(a: Iterable[float], b: Iterable[float], B: int = 2000, seed: int = 42) -> EffectSize:
    a, b = _array(a), _array(b)
    value = _auc_value(a, b)
    if value is None:
        return EffectSize("auc", None, None, None, "样本不足")
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(B):
        sample_a = a[rng.integers(0, len(a), len(a))]
        sample_b = b[rng.integers(0, len(b), len(b))]
        item = _auc_value(sample_a, sample_b)
        if item is not None and math.isfinite(item):
            samples.append(item)
    if len(samples) < max(20, B // 10):
        return EffectSize("auc", value, None, None, "bootstrap 有效样本不足")
    low, high = np.percentile(samples, [2.5, 97.5])
    return EffectSize("auc", value, float(low), float(high), "P(group1 > group2) + 0.5 ties")


def bootstrap_effect_cis(
    a: Iterable[float], b: Iterable[float], B: int = 2000, seed: int = 42, alpha: float = 0.05,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict:
    """一次 bootstrap 循环同时算均值差、Hedges' g、AUC 的 CI。

    置换检验仍独立：它打乱标签造零分布，和这里“组内有放回抽样”不是同一件事。
    """
    a, b = _array(a), _array(b)
    empty = {
        "mean_diff": (None, None),
        "hedges_g": (None, None),
        "auc": (None, None),
        "mean_diff_value": None,
        "hedges_g_value": None,
        "auc_value": None,
        "valid_counts": {"mean_diff": 0, "hedges_g": 0, "auc": 0},
        "warnings": ["每组至少 2 行才能做 bootstrap"],
    }
    if len(a) < 2 or len(b) < 2:
        return empty

    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    gs: list[float] = []
    aucs: list[float] = []
    for index in range(B):
        sample_a = a[rng.integers(0, len(a), len(a))]
        sample_b = b[rng.integers(0, len(b), len(b))]
        diffs[index] = sample_a.mean() - sample_b.mean()
        g_value = _hedges_g_value(sample_a, sample_b)
        if g_value is not None and math.isfinite(g_value):
            gs.append(g_value)
        auc_value = _auc_value(sample_a, sample_b)
        if auc_value is not None and math.isfinite(auc_value):
            aucs.append(auc_value)
        if progress_callback is not None and ((index + 1) % 50 == 0 or index + 1 == B):
            progress_callback("bootstrap", index + 1, B)

    low_q = 100 * alpha / 2
    high_q = 100 * (1 - alpha / 2)
    diff_low, diff_high = np.percentile(diffs, [low_q, high_q])
    result = {
        "mean_diff": (float(diff_low), float(diff_high)),
        "hedges_g": (None, None),
        "auc": (None, None),
        "mean_diff_value": float(np.mean(a) - np.mean(b)),
        "hedges_g_value": _hedges_g_value(a, b),
        "auc_value": _auc_value(a, b),
        "valid_counts": {"mean_diff": int(B), "hedges_g": len(gs), "auc": len(aucs)},
        "warnings": [],
    }
    if len(gs) >= max(20, B // 10):
        low, high = np.percentile(gs, [low_q, high_q])
        result["hedges_g"] = (float(low), float(high))
    else:
        result["warnings"].append("Hedges' g bootstrap 有效样本不足")
    if len(aucs) >= max(20, B // 10):
        low, high = np.percentile(aucs, [low_q, high_q])
        result["auc"] = (float(low), float(high))
    else:
        result["warnings"].append("AUC bootstrap 有效样本不足")
    return result


def descriptive(values: Iterable[float]) -> dict:
    arr = _array(values)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "median": None, "sd": None,
                "q1": None, "q3": None, "min": None, "max": None, "skewness": None}
    q1, q3 = np.percentile(arr, [25, 75])
    skew = float(sps.skew(arr, bias=False)) if len(arr) >= 3 else 0.0
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
        "q1": float(q1),
        "q3": float(q3),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "skewness": skew,
    }


def outlier_rate(values: Iterable[float]) -> tuple[float, str, int]:
    arr = _array(values)
    if len(arr) < 4:
        return 0.0, "样本不足", 0
    skew = float(sps.skew(arr, bias=False))
    if abs(skew) > 0.75:
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        mask = (arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr)
        method = "IQR"
    else:
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1))
        mask = np.abs(arr - mean) > 3 * sd if sd > 0 else np.zeros(len(arr), dtype=bool)
        method = "3SD"
    count = int(mask.sum())
    return count / len(arr), method, count


def normality_p(values: Iterable[float]) -> tuple[float | None, str]:
    arr = _array(values)
    if len(arr) < 3:
        return None, "样本不足"
    try:
        if len(arr) <= 5000:
            return float(sps.shapiro(arr).pvalue), "Shapiro-Wilk"
        return float(sps.normaltest(arr).pvalue), "D'Agostino"
    except Exception:  # noqa: BLE001
        return None, "检验失败"
