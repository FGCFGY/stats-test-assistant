# -*- coding: utf-8 -*-
"""共享数据层：文件契约、目标、类型、哨兵码、样本流、独立性信号。"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .models import (
    AnalysisContext,
    ColumnProfile,
    IndependenceSignals,
    PreprocessConfig,
    SampleFlow,
    SentinelConfig,
    TargetInfo,
)

ENCODINGS = ("utf-8-sig", "gbk", "utf-8")
# TODO: v0.2 迁移全部完成后改为 "v0.2"
DATA_RULES_VERSION = "v0.2-draft"
_POSITIVE_WORDS = {
    "1", "yes", "y", "true", "t", "bad", "default", "positive", "event",
    "是", "阳性", "违约", "坏", "坏客户", "发生",
}
_NEGATIVE_WORDS = {
    "0", "no", "n", "false", "f", "good", "normal", "negative", "non-event",
    "否", "阴性", "正常", "好", "好客户", "未发生",
}
_COUNT_HINTS = ("次数", "数量", "个数", "人数", "笔数", "期数", "count", "num", "n_")
_CONTINUOUS_HINTS = ("age", "年龄", "income", "收入", "金额", "amount", "score",
                     "分数", "rate", "比率", "price", "价格")
_CATEGORICAL_HINTS = ("group", "segment", "code", "type", "level", "class",
                      "等级", "分组", "类别", "编号")
_ID_NAME_HINTS = ("客户号", "用户号", "账号", "流水号")
_SEQ_NAME_HINTS = ("编号", "序号")
_TIME_HINTS = ("date", "time", "日期", "时间", "月份")


class DataLayerError(Exception):
    """数据层无法继续时抛出，message 面向用户。"""


def load_csv(path: str | Path) -> tuple[pd.DataFrame, str]:
    path = Path(path)
    if not path.exists():
        raise DataLayerError(f"文件不存在：{path}")

    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                header = next(csv.reader(handle))
            if len(header) != len(set(header)):
                raise DataLayerError("CSV 存在重复列名，请先去重。")
            df = pd.read_csv(path, encoding=encoding)
            if df.empty:
                raise DataLayerError("文件没有数据行。")
            if df.shape[1] < 2:
                raise DataLayerError("文件至少需要两列。")
            return df, encoding
        except DataLayerError:
            raise
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue
    raise DataLayerError(f"CSV 无法解析：{last_error}")


def fingerprint_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def compute_dataset_instance_id(
    raw_fingerprint: str,
    preprocess_config: PreprocessConfig,
    data_rules_version: str = DATA_RULES_VERSION,
) -> str:
    """A 的数据实例 ID：原始数据 + 规范化 A 配置 + 数据规则版本。"""
    payload = json.dumps(
        {
            "raw_fingerprint": raw_fingerprint,
            "preprocess_config": preprocess_config.normalized(),
            "data_rules_version": data_rules_version,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _numeric_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    text = text.str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    text = text.mask(text.isin(["", "nan", "NaN", "None", "NULL", "null", "<NA>"]))
    return pd.to_numeric(text, errors="coerce")


def _is_datetime_candidate(series: pd.Series, name: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    # 数值列不可能是日期：pd.to_datetime 会把整数当成 epoch 纳秒，
    # 导致 NumberOfTime30-59DaysPastDueNotWorse 这类计数列被误判为日期。
    if pd.api.types.is_numeric_dtype(series):
        return False
    lower = name.lower()
    if not any(h in lower for h in _TIME_HINTS):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    parsed = pd.to_datetime(non_null, errors="coerce")
    if parsed.notna().sum() / len(non_null) < 0.9:
        return False
    years = parsed.dt.year
    plausible = (years >= 1900) & (years <= 2100)
    return bool(plausible.mean() >= 0.9)


def _is_id_name(lower: str) -> bool:
    if lower in {"id", "index", "row_id", "rowid"} or lower.startswith("unnamed"):
        return True
    if lower.endswith("_id") or lower.endswith("id"):
        return True
    return any(token in lower for token in _ID_NAME_HINTS)


def infer_type(series: pd.Series, name: str) -> str:
    non_null = series.dropna()
    if non_null.empty:
        return "all_missing"
    nunique = int(non_null.nunique())
    if nunique <= 1:
        return "constant"
    if _is_datetime_candidate(series, name):
        return "datetime"

    lower = str(name).lower()
    unique_ratio = nunique / len(non_null)
    if _is_id_name(lower):
        return "id"

    numeric = _numeric_series(non_null)
    numeric_ratio = float(numeric.notna().sum()) / len(non_null)
    values = numeric.dropna()
    integer_valued = bool(np.allclose(values, np.round(values))) if len(values) else False
    # 只对非数值列使用“高唯一率”兜底，避免把 CreditScore / LoanAmount
    # 这类高基数数值特征误判成 ID。
    if not pd.api.types.is_numeric_dtype(non_null) and unique_ratio > 0.9 and nunique > 50:
        return "id"
    if any(token in lower for token in _SEQ_NAME_HINTS) and nunique > 50:
        return "id"

    if numeric_ratio >= 0.95:
        if values.nunique() == 2:
            return "binary"
        if integer_valued and bool((values >= 0).all()) and any(h in lower for h in _COUNT_HINTS):
            return "count"
        if integer_valued and values.nunique() <= 20:
            if any(h in lower for h in _CATEGORICAL_HINTS):
                return "categorical"
            if any(h in lower for h in _CONTINUOUS_HINTS):
                return "continuous"
            return "categorical"
        if any(h in lower for h in _CONTINUOUS_HINTS):
            return "continuous"
        return "continuous"

    if nunique == 2:
        return "binary"
    if nunique <= 20:
        return "categorical"
    return "text"


def _sentinel_hits(series: pd.Series, codes: tuple) -> dict[str, int]:
    hits: dict[str, int] = {}
    if not codes:
        return hits
    text = series.astype(str).str.strip()
    for code in codes:
        count = int((series == code).sum())
        if count == 0:
            count = int((text == str(code)).sum())
        if count:
            hits[str(code)] = count
    return hits


def profile_column(
    series: pd.Series,
    name: str,
    sentinel_config: SentinelConfig,
    type_override: str | None = None,
    type_source: str = "rule",
) -> ColumnProfile:
    n_total = len(series)
    non_null = series.dropna()
    n_missing = int(series.isna().sum())
    n_unique = int(non_null.nunique())
    numeric = _numeric_series(non_null)
    numeric_ratio = float(numeric.notna().sum()) / len(non_null) if len(non_null) else 0.0
    values = numeric.dropna()
    integer_valued = bool(np.allclose(values, np.round(values))) if len(values) else False

    auto_type = infer_type(series, name)
    inferred = type_override or auto_type
    top_values: list[dict] = []
    if inferred in {"categorical", "binary", "count", "ordinal"}:
        counts = non_null.astype(str).value_counts().head(5)
        top_values = [{"value": str(key), "count": int(value)} for key, value in counts.items()]

    warnings: list[str] = []
    if n_missing:
        warnings.append(f"缺失 {n_missing} 行（{n_missing / n_total:.1%}）")
    if inferred == "constant":
        warnings.append("常量列，不能参与检验")
    if inferred == "all_missing":
        warnings.append("全空列，不能参与检验")
    if inferred == "id":
        warnings.append("疑似 ID 列，不能作为分组或被检验变量")

    return ColumnProfile(
        name=str(name),
        dtype_raw=str(series.dtype),
        inferred_type=inferred,
        auto_type=auto_type,
        user_override_type=type_override,
        n_non_null=int(len(non_null)),
        n_missing=n_missing,
        missing_rate=round(n_missing / n_total, 6) if n_total else 0.0,
        n_unique=n_unique,
        numeric_ratio=round(numeric_ratio, 6),
        integer_valued=integer_valued,
        is_id_candidate=inferred == "id",
        is_high_cardinality=n_unique > 20,
        is_constant=inferred == "constant",
        min=float(values.min()) if len(values) else None,
        max=float(values.max()) if len(values) else None,
        mean=float(values.mean()) if len(values) else None,
        median=float(values.median()) if len(values) else None,
        sd=float(values.std(ddof=1)) if len(values) > 1 else None,
        top_values=top_values,
        sentinel_hits=_sentinel_hits(series, sentinel_config.codes_for(str(name))),
        type_source=type_source if type_override else "rule",
        warnings=warnings,
    )


def _match_value(values: list, wanted: Any) -> Any:
    for value in values:
        if value == wanted:
            return value
    try:
        wanted_number = float(wanted)
    except (TypeError, ValueError):
        wanted_number = None
    if wanted_number is not None:
        for value in values:
            try:
                if float(value) == wanted_number:
                    return value
            except (TypeError, ValueError):
                continue
    for value in values:
        if str(value).strip() == str(wanted).strip():
            return value
    raise DataLayerError(f"取值 {wanted} 不在目标列里：{values}")


def build_target(df: pd.DataFrame, target: str, positive: Any | None = None) -> TargetInfo:
    if target not in df.columns:
        raise DataLayerError(f"目标列 {target} 不在数据里。")
    series = df[target]
    non_null = series.dropna()
    values = non_null.unique().tolist()
    if len(values) != 2:
        raise DataLayerError(
            f"目标列 {target} 有 {len(values)} 个非空取值，本期只支持二分类目标。"
        )

    if positive is not None:
        positive_value = _match_value(values, positive)
    elif set(values) == {0, 1}:
        positive_value = 1
    else:
        positives = [v for v in values if str(v).strip().lower() in _POSITIVE_WORDS]
        negatives = [v for v in values if str(v).strip().lower() in _NEGATIVE_WORDS]
        if len(positives) == 1 and len(negatives) == 1:
            positive_value = positives[0]
        else:
            counts = non_null.value_counts()
            positive_value = counts.index[-1]
    negative_value = next(v for v in values if v is not positive_value and v != positive_value)

    n_positive = int((series == positive_value).sum())
    n_negative = int((series == negative_value).sum())
    return TargetInfo(
        column=target,
        positive_value=positive_value,
        negative_value=negative_value,
        positive_label=str(positive_value),
        negative_label=str(negative_value),
        mapping={str(positive_value): 1, str(negative_value): 0},
        n_missing=int(series.isna().sum()),
        n_positive=n_positive,
        n_negative=n_negative,
    )


def group_candidates(columns: list[ColumnProfile]) -> list[dict]:
    result: list[dict] = []
    for profile in columns:
        if profile.inferred_type not in {"binary", "categorical"}:
            continue
        if not (2 <= profile.n_unique <= 20):
            continue
        result.append({
            "column": profile.name,
            "type": profile.inferred_type,
            "n_levels": profile.n_unique,
            "allowed_for_mean": profile.inferred_type == "binary",
        })
    return result


_TARGET_NAME_HINTS = ("target", "label", "status", "default", "risk", "churn", "outcome")


def default_target_column(df: pd.DataFrame) -> str:
    """选一个默认目标：优先列名提示，其次第一个二分类列。"""
    candidates = [
        str(col) for col in df.columns
        if df[col].dropna().nunique() == 2
    ]
    if not candidates:
        raise DataLayerError("没有找到二分类目标列。本期只支持二分类目标。")
    for col in candidates:
        lowered = col.lower()
        if any(hint in lowered for hint in _TARGET_NAME_HINTS):
            return col
    return candidates[0]


def build_context(
    df: pd.DataFrame,
    path: str | Path,
    target: str | None = None,
    positive: Any | None = None,
    sentinel_config: SentinelConfig | None = None,
    target_confirmed: bool | None = None,
    type_overrides: dict[str, str] | None = None,
    type_override_sources: dict[str, str] | None = None,
    dedup_mode: str = "keep",
    duplicate_id_column: str | None = None,
    excluded_duplicates: int = 0,
    n_total_raw: int | None = None,
) -> AnalysisContext:
    config = sentinel_config or SentinelConfig()
    if target is None:
        target = default_target_column(df)
        if target_confirmed is None:
            target_confirmed = False
    elif target_confirmed is None:
        target_confirmed = True

    target_info = build_target(df, target, positive)
    overrides = type_overrides or {}
    sources = type_override_sources or {}
    columns = [
        profile_column(
            df[col], str(col), config,
            overrides.get(str(col)),
            sources.get(str(col), "user"),
        )
        for col in df.columns
    ]
    fingerprint = fingerprint_file(path)
    normalized_mode = "drop" if str(dedup_mode) in ("drop", "剔除重复行") else "keep"
    normalized_id = (
        None
        if duplicate_id_column is None or str(duplicate_id_column).startswith("无 ID 列")
        else str(duplicate_id_column)
    )
    normalized_overrides = {
        str(key): (
            []
            if value in (None, "none", "None", [], ())
            else ([value] if isinstance(value, (str, int, float)) else list(value))
        )
        for key, value in config.overrides.items()
    }
    preprocess_config = PreprocessConfig(
        target=target_info.column,
        positive=target_info.positive_value,
        type_overrides={
            str(key): str(value) for key, value in overrides.items() if value
        },
        dedup_mode=normalized_mode,
        duplicate_id_column=normalized_id,
        sentinel_enabled=bool(config.enabled),
        sentinel_codes=tuple(config.global_codes),
        sentinel_overrides=normalized_overrides,
    )
    return AnalysisContext(
        data_fingerprint=fingerprint,
        file_name=Path(path).name,
        n_total=int(len(df)),
        n_columns=int(df.shape[1]),
        target=target_info,
        columns=columns,
        group_candidates=group_candidates(columns),
        sentinel_config=config,
        target_confirmed=bool(target_confirmed),
        type_override_sources={
            name: sources.get(name, "user") for name in overrides
        },
        data_rules_version=DATA_RULES_VERSION,
        preprocess_config=preprocess_config,
        dataset_instance_id=compute_dataset_instance_id(fingerprint, preprocess_config),
        n_total_raw=int(n_total_raw if n_total_raw is not None else len(df)),
        n_after_a=int(len(df)),
        excluded_duplicates=int(excluded_duplicates),
    )


def _sentinel_mask(series: pd.Series, codes: tuple) -> pd.Series:
    if not codes:
        return pd.Series(False, index=series.index)
    text = series.astype(str).str.strip()
    mask = series.isin(list(codes)) | text.isin([str(code) for code in codes])
    return mask.fillna(False)


def apply_sentinel_to_missing(
    df: pd.DataFrame,
    sentinel_config: SentinelConfig,
    columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """A 阶段：把指定列的哨兵码转成 NaN，返回副本和每列转换数。

    不修改原始 DataFrame；目标列 / 分组列默认由调用方排除。
    """
    result = df.copy()
    counts: dict[str, int] = {}
    selected = columns if columns is not None else list(df.columns)
    for column in selected:
        if column not in result.columns:
            continue
        codes = sentinel_config.codes_for(column)
        if not codes:
            counts[column] = 0
            continue
        mask = _sentinel_mask(result[column], codes)
        count = int(mask.sum())
        counts[column] = count
        if count:
            result.loc[mask, column] = np.nan
    return result, counts


def resolve_group_pair(
    df: pd.DataFrame,
    target: str,
    group: str,
    context: AnalysisContext,
) -> tuple[Any, Any, str, str]:
    """解析两组的实际值和标签；目标列作分组时用正类/负类。"""
    if group == target:
        return (
            context.target.positive_value,
            context.target.negative_value,
            context.target.positive_label,
            context.target.negative_label,
        )
    values = sorted(df[group].dropna().unique().tolist(), key=lambda value: str(value))
    if len(values) != 2:
        raise ValueError(f"分组列 {group} 需要恰好 2 个水平，当前 {len(values)} 个。")
    return values[0], values[1], str(values[0]), str(values[1])


def analysis_mask(
    df: pd.DataFrame,
    target: str,
    group: str,
    variable: str,
    sentinel_config: SentinelConfig,
) -> pd.Series:
    """统一的 complete-case 掩码；任务卡和面板不得各自重算。"""
    mask = df[target].notna() & df[variable].notna()
    if group != target:
        mask &= df[group].notna()
    mask &= ~_sentinel_mask(df[variable], sentinel_config.codes_for(variable))
    return mask.fillna(False)


def build_sample_flow(
    df: pd.DataFrame,
    target: str,
    group: str,
    variable: str,
    sentinel_config: SentinelConfig,
    n_total_raw: int | None = None,
    dedup_mode: str = "keep",
    duplicate_id_column: str | None = None,
    excluded_duplicates: int = 0,
) -> SampleFlow:
    n_total = int(len(df))
    a_df, sentinel_converted = apply_sentinel_to_missing(
        df, sentinel_config, [variable]
    )
    target_missing = a_df[target].isna()
    if group == target:
        group_missing = pd.Series(False, index=a_df.index)
        group_labels = a_df[target]
    else:
        group_missing = a_df[group].isna() & ~target_missing
        group_labels = a_df[group]
    native_missing_mask = df[variable].isna() & ~target_missing & ~group_missing
    variable_sentinel = (
        _sentinel_mask(df[variable], sentinel_config.codes_for(variable))
        & ~target_missing & ~group_missing & ~native_missing_mask
    )
    analysis_keep = analysis_mask(a_df, target, group, variable, sentinel_config)

    group_n_series = group_labels[analysis_keep].astype(str).value_counts()
    group_n = {str(key): int(value) for key, value in group_n_series.items()}

    native_missing = int(native_missing_mask.sum())
    sentinel_missing = int(variable_sentinel.sum())
    normalized_mode = "drop" if str(dedup_mode) in ("drop", "剔除重复行") else "keep"
    normalized_id = (
        None
        if duplicate_id_column is None or str(duplicate_id_column).startswith("无 ID 列")
        else str(duplicate_id_column)
    )

    return SampleFlow(
        n_total=n_total,
        excluded_target_missing=int(target_missing.sum()),
        excluded_group_missing=int(group_missing.sum()),
        excluded_variable_missing=native_missing,
        excluded_sentinel=sentinel_missing,
        n_analysis=int(analysis_keep.sum()),
        group_n=group_n,
        missing_rates={
            "group": round(float(group_missing.sum()) / n_total, 6) if n_total else 0.0,
            "variable": round(float(native_missing_mask.sum()) / n_total, 6) if n_total else 0.0,
        },
        sentinel_rates={
            "variable": round(float(variable_sentinel.sum()) / n_total, 6) if n_total else 0.0,
        },
        n_total_raw=int(n_total_raw if n_total_raw is not None else n_total),
        duplicate_mode=normalized_mode,
        sentinel_converted=sentinel_converted,
        duplicate_id_column=normalized_id,
        excluded_duplicates=int(excluded_duplicates),
        excluded_variable_missing_native=native_missing,
        excluded_variable_missing_sentinel=sentinel_missing,
        excluded_variable_missing_total=native_missing + sentinel_missing,
    )


def _detect_paired_columns(columns: list[ColumnProfile]) -> list[str]:
    names = [profile.name for profile in columns]
    pairs = [
        ("pre", "post"),
        ("before", "after"),
        ("前", "后"),
        ("t0", "t1"),
        ("base", "followup"),
    ]
    result: list[str] = []
    for left_token, right_token in pairs:
        left = [name for name in names if left_token in name.lower()]
        right = [name for name in names if right_token in name.lower()]
        if left and right:
            result.append(f"{left[0]} / {right[0]}")
    return result


def detect_independence(
    df: pd.DataFrame,
    context: AnalysisContext,
    confirmation: str = "assumed",
) -> IndependenceSignals:
    id_candidates = [profile.name for profile in context.columns if profile.is_id_candidate]
    id_duplicate_rate = 0.0
    if id_candidates and len(df):
        id_column = id_candidates[0]
        id_duplicate_rate = 1.0 - float(df[id_column].nunique()) / float(len(df))

    time_candidates = [
        profile.name for profile in context.columns if profile.inferred_type == "datetime"
    ]
    paired = _detect_paired_columns(context.columns)
    warnings: list[str] = []
    if id_duplicate_rate > 0:
        warnings.append(f"ID 重复率 {id_duplicate_rate:.1%}，行与行可能不独立")
    if time_candidates:
        warnings.append(f"存在时间列候选：{'、'.join(time_candidates)}")
    if paired:
        warnings.append(f"存在成对列候选：{'、'.join(paired)}")

    return IndependenceSignals(
        id_column_candidates=id_candidates,
        id_duplicate_rate=round(id_duplicate_rate, 6),
        time_column_candidates=time_candidates,
        paired_column_candidates=paired,
        user_confirmation=confirmation,
        warnings=warnings,
    )


def _duplicate_subset(
    df: pd.DataFrame, ignore_columns: list[str] | None
) -> list[str] | None:
    if not ignore_columns:
        return None
    ignored = set(ignore_columns)
    return [column for column in df.columns if column not in ignored]


def count_duplicate_rows(
    df: pd.DataFrame, ignore_columns: list[str] | None = None
) -> int:
    """按指定列判断重复；ignore_columns 中的列不参与判断。"""
    subset = _duplicate_subset(df, ignore_columns)
    if subset is not None and not subset:
        return max(len(df) - 1, 0)
    return int(df.duplicated(subset=subset).sum())


def drop_duplicate_rows(
    df: pd.DataFrame, ignore_columns: list[str] | None = None
) -> tuple[pd.DataFrame, int]:
    """按指定列删除重复行；返回清理后的数据和删除行数。"""
    subset = _duplicate_subset(df, ignore_columns)
    if subset is not None and not subset:
        cleaned = df.iloc[[0]].copy() if len(df) else df.copy()
        return cleaned, int(len(df) - len(cleaned))
    cleaned = df.drop_duplicates(subset=subset).reset_index(drop=True)
    return cleaned, int(len(df) - len(cleaned))


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """删除所有列完全一致的行；返回清理后的数据和删除行数。"""
    return drop_duplicate_rows(df, None)
