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


def t_null_curve(
    df: float | None,
    standard_error: float | None,
    estimate: float | None = None,
    points: int = 161,
    span: float = 4.0,
) -> dict | None:
    """H0 下 t 分布在均值差尺度上的理论曲线；只供展示，不参与判定。

    曲线范围默认覆盖 ±4 个标准误；如果观测估计在范围外，扩展到包含它，
    避免图上的观测线落在画布之外。
    """
    if df is None or standard_error is None or df <= 0 or standard_error <= 0:
        return None
    low = -span * standard_error
    high = span * standard_error
    if estimate is not None and math.isfinite(float(estimate)):
        low = min(low, float(estimate))
        high = max(high, float(estimate))
    padding = (high - low) * 0.05
    low -= padding
    high += padding
    xs = np.linspace(low, high, int(points))
    ys = sps.t.pdf(xs / standard_error, df) / standard_error
    return {"x": xs.tolist(), "y": ys.tolist()}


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
        if len(arr) < 5000:
            return float(sps.shapiro(arr).pvalue), "Shapiro-Wilk"
        return float(sps.normaltest(arr).pvalue), "D'Agostino"
    except Exception:  # noqa: BLE001
        return None, "检验失败"


# ---------------------------------------------------------------- 相关卡方法
# 两张卡的样本筛选口径不同：均值卡按变量剔除，相关卡必须成对完整。


def pair_arrays(x: Iterable[float], y: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """成对完整：任一列缺失就整对剔除；长度不一致直接报错。"""
    left = np.asarray(list(x), dtype=float)
    right = np.asarray(list(y), dtype=float)
    if len(left) != len(right):
        raise ValueError("两列长度不一致，无法成对")
    mask = np.isfinite(left) & np.isfinite(right)
    return left[mask], right[mask]


def fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float | None, float | None, list[str]]:
    """Fisher z 变换的相关系数置信区间；n<4 或 |r|=1 时退化并给出说明。"""
    if n < 4:
        return None, None, ["样本少于 4 对，无法给出置信区间"]
    if abs(r) >= 1:
        return float(r), float(r), ["相关系数为 ±1，置信区间退化"]
    z_value = math.atanh(r)
    se = 1 / math.sqrt(n - 3)
    z_crit = float(sps.norm.ppf(1 - alpha / 2))
    low = math.tanh(z_value - z_crit * se)
    high = math.tanh(z_value + z_crit * se)
    return float(low), float(high), []


def _corr_guard(x: np.ndarray, y: np.ndarray, method: str) -> dict | None:
    """相关计算的共同前置检查；返回 None 表示可以继续。"""
    if len(x) < 3:
        return _empty_result(method, "成对样本少于 3 对，无法计算相关")
    if _safe_var(x) == 0 or _safe_var(y) == 0:
        return _empty_result(method, "某一列方差为 0，无法计算相关")
    return None


def pearson_corr(x: Iterable[float], y: Iterable[float], alpha: float = 0.05) -> dict:
    """Pearson 线性相关：H0 为总体线性相关系数 ρ = 0。"""
    a, b = pair_arrays(x, y)
    blocked = _corr_guard(a, b, "pearson")
    if blocked is not None:
        return blocked
    r_value, p_value = sps.pearsonr(a, b)
    ci_low, ci_high, warnings = fisher_ci(float(r_value), len(a), alpha)
    return {
        "method": "pearson",
        "estimate": float(r_value),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "statistic": float(r_value),
        "df": float(len(a) - 2),
        "standard_error": None,
        "p_value": float(p_value),
        "warnings": warnings,
    }


def spearman_corr(x: Iterable[float], y: Iterable[float], alpha: float = 0.05) -> dict:
    """Spearman 秩相关：H0 为总体秩相关系数 ρ_s = 0；并列值按平均秩处理。"""
    a, b = pair_arrays(x, y)
    blocked = _corr_guard(a, b, "spearman")
    if blocked is not None:
        return blocked
    rho, p_value = sps.spearmanr(a, b)
    ci_low, ci_high, warnings = fisher_ci(float(rho), len(a), alpha)
    warnings = list(warnings)
    if len(np.unique(a)) < len(a) or len(np.unique(b)) < len(b):
        warnings.append("存在并列值，秩相关按平均秩处理")
    if ci_low is not None:
        warnings.append("秩相关的置信区间为 Fisher z 近似值")
    return {
        "method": "spearman",
        "estimate": float(rho),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "statistic": float(rho),
        "df": float(len(a) - 2),
        "standard_error": None,
        "p_value": float(p_value),
        "warnings": warnings,
    }


def permutation_corr(
    x: Iterable[float],
    y: Iterable[float],
    B: int = 1000,
    seed: int = 42,
    return_null: bool = False,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict:
    """置换相关：H0 为两变量相互独立；统计量沿用 Pearson r，只给 p 不给 CI。"""
    a, b = pair_arrays(x, y)
    blocked = _corr_guard(a, b, "permutation_corr")
    if blocked is not None:
        return blocked
    observed = float(sps.pearsonr(a, b).statistic)
    rng = np.random.default_rng(seed)
    null = np.empty(B) if return_null else None
    count = 0
    for index in range(B):
        shuffled = rng.permutation(b)
        value = float(sps.pearsonr(a, shuffled).statistic)
        if null is not None:
            null[index] = value
        if abs(value) >= abs(observed) - 1e-12:
            count += 1
        if progress_callback is not None and ((index + 1) % 50 == 0 or index + 1 == B):
            progress_callback("permutation", index + 1, B)
    result = {
        "method": "permutation_corr",
        "estimate": observed,
        "ci_low": None,
        "ci_high": None,
        "statistic": observed,
        "df": None,
        "standard_error": None,
        "p_value": float((count + 1) / (B + 1)),
        "warnings": [f"置换次数 B={B}；统计量为 Pearson r；置换无置信区间"],
    }
    if null is not None:
        result["null_distribution"] = null
    return result


# ---------------------------------------------------------------- 比例卡方法
# 单组比例：Wilson 为正式区间，Clopper-Pearson 为精确对照区间。


def _validate_proportion(x: int, n: int, alpha: float) -> tuple[int, int, float]:
    """比例区间的共同前置检查；不合法时直接报错，由卡片层决定阻断/提示。"""
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须在 0 与 1 之间")
    if n <= 0:
        raise ValueError("n 必须大于 0")
    if x < 0 or x > n:
        raise ValueError("x 必须在 0 与 n 之间")
    if int(x) != x or int(n) != n:
        raise ValueError("x 与 n 必须是整数")
    return int(x), int(n), float(alpha)


def wilson_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score 置信区间；比例卡正式方法。"""
    x, n, alpha = _validate_proportion(x, n, alpha)
    z = float(sps.norm.ppf(1 - alpha / 2))
    p_hat = x / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    low, high = center - half, center + half
    # 消除浮点误差：x=0 时下界应精确为 0，x=n 时上界应精确为 1
    if abs(low) < 1e-12:
        low = 0.0
    if abs(high - 1.0) < 1e-12:
        high = 1.0
    return max(0.0, low), min(1.0, high)


def wilson_half_width(p_hat: float, n: int, alpha: float = 0.05) -> float:
    """固定 p̂ 时 Wilson 区间的半宽；用于精度曲线，不做整数事件数近似。"""
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须在 0 与 1 之间")
    if n <= 0:
        raise ValueError("n 必须大于 0")
    if not 0.0 <= float(p_hat) <= 1.0:
        raise ValueError("p_hat 必须在 0 与 1 之间")
    z = float(sps.norm.ppf(1 - alpha / 2))
    p = float(p_hat)
    denom = 1 + z * z / n
    return z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))


def clopper_pearson_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson 精确置信区间；比例卡对照方法。"""
    x, n, alpha = _validate_proportion(x, n, alpha)
    low = 0.0 if x == 0 else float(sps.beta.ppf(alpha / 2, x, n - x + 1))
    high = 1.0 if x == n else float(sps.beta.ppf(1 - alpha / 2, x + 1, n - x))
    return max(0.0, low), min(1.0, high)
