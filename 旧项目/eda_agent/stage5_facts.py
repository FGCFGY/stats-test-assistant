# -*- coding: utf-8 -*-
"""阶段 5 · A1/A2/A3：任务卡、数据事实、缺失列筛选（不调用模型）。

输入：会话目录下的 v1.csv 与 plan.json。
输出：stage5/facts.json、missing_positions.json、facts.prompt.json、task_cards.json。

本模块只读数据，不修改 v1，不产生新版本。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import loader

RULES_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json"

VALUE_KIND_MAP = {
    "金额": "amount",
    "计数": "count",
    "比率": "rate",
    "年龄": "age",
    "类别": "category",
    "不确定": None,
}
ORDINAL_MAP = {"是": True, "否": False, "不确定": None}
ROW_ORDER_VALUES = ("unknown", "time", "variable_order", "random")


def load_rules(path: Path = RULES_PATH) -> dict[str, Any]:
    """读取阶段 5 的知识阈值；文件缺失或格式错误时直接报错，不静默用默认值。"""
    if not path.exists():
        raise FileNotFoundError(f"缺少知识文件：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("missing", "position", "shape_hint", "nesting"):
        if key not in data:
            raise ValueError(f"知识文件缺少字段：{key}")
    return data


def sha256_short(path: Path, length: int = 12) -> str:
    """文件指纹，用于冻结复用与审计。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def _mapping_meta(plan_meta: dict, df: pd.DataFrame, index_columns: list[str], target: str) -> list[dict]:
    """把 plan.json 的映射行整理成阶段 5 需要的列元数据；不静默跳过未映射列。"""
    rows = list(plan_meta.get("mapping") or [])
    if not rows:
        raise ValueError("plan.json 里没有字段映射（mapping），无法构造阶段 5 事实。")

    metas: list[dict] = []
    unmapped: list[str] = []
    for row in rows:
        column = str(row.get("列名", "")).strip()
        if not column or column not in df.columns:
            continue
        family = str(row.get("变量族", "")).strip()
        if column == target or column in index_columns:
            continue
        if not family:
            unmapped.append(column)
            continue
        if family == "忽略":
            continue
        metas.append({
            "column": column,
            "variable_family": family,
            "value_kind": VALUE_KIND_MAP.get(str(row.get("值类型", "不确定")).strip() or "不确定"),
            "is_ordinal": ORDINAL_MAP.get(str(row.get("是否有序", "不确定")).strip() or "不确定"),
            "meaning": str(row.get("业务含义", "")).strip(),
        })

    if unmapped:
        raise ValueError("以下列没有指定变量族，不能静默跳过：" + "、".join(unmapped))
    return metas


def _position_summary(pos: np.ndarray, n: int, rules: dict) -> dict:
    """缺失位置摘要：位置图需要的几个数，全部由位置序列直接算。"""
    m = int(len(pos))
    if m == 0:
        return {}
    first = int(pos[0])
    last = int(pos[-1])
    coverage = (last - first + 1) / n
    if m == 1:
        n_blocks = 1
        longest_block = 1
        max_gap = n
    else:
        breaks = np.where(np.diff(pos) != 1)[0] + 1
        runs = np.split(pos, breaks)
        n_blocks = int(len(runs))
        longest_block = int(max(len(run) for run in runs))
        max_gap = int(np.max(np.diff(pos)))
    histogram = np.histogram(pos, bins=np.linspace(0, n, 21))[0].astype(int)
    return {
        "first": first,
        "last": last,
        "coverage": _round(coverage),
        "n_blocks": n_blocks,
        "longest_block": longest_block,
        "max_gap": max_gap,
        "histogram_20": [int(value) for value in histogram],
    }


def _shape_hint(summary: dict, m: int, rules: dict) -> dict:
    """位置形状提示：只用于帮 agent1 选方法，不是统计结论。"""
    shape_rules = rules["shape_hint"]
    longest = int(summary["longest_block"])
    n_blocks = int(summary["n_blocks"])
    coverage = float(summary["coverage"])

    clustered = (
        longest >= int(shape_rules["cluster_min_block"])
        or longest >= float(shape_rules["cluster_block_ratio"]) * m
    )
    concentrated = (
        n_blocks <= int(shape_rules["concentrated_max_blocks"])
        and coverage <= float(shape_rules["concentrated_max_coverage"])
    )
    if clustered:
        label = "clustered"
    elif concentrated:
        label = "concentrated"
    else:
        label = "uniform"
    return {
        "label": label,
        "evidence": {
            "longest_block": longest,
            "n_blocks": n_blocks,
            "coverage": coverage,
        },
        "is_hint_only": True,
    }


def _missing_band(rate: float, rules: dict) -> str:
    if rate > float(rules["missing"]["heavy_rate"]):
        return "gt30"
    if rate < float(rules["missing"]["light_rate"]):
        return "lt1"
    return "1to30"


def _k_constraint(m: int, n: int, rules: dict) -> dict:
    min_expected = int(rules["position"]["min_expected"])
    k_cap = int(rules["position"]["k_cap"])
    k_max_by_e = m // min_expected if min_expected else 0
    if m < int(rules["missing"]["skip_below"]) or m >= n:
        k_recommended = None
    else:
        k_recommended = min(k_cap, k_max_by_e)
    return {
        "m": m,
        "min_expected": min_expected,
        "k_max_by_E": k_max_by_e,
        "k_cap": k_cap,
        "k_recommended": k_recommended,
        "e_at_recommended": _round(m / k_recommended) if k_recommended else None,
    }


def _sparsity(m: int, n: int, rules: dict) -> tuple[str | None, bool, str | None]:
    if m >= n:
        return None, True, "all_missing"
    if m < int(rules["missing"]["skip_below"]):
        return None, True, "m_lt_10"
    if m < int(rules["missing"]["sparse_below"]):
        return "sparse", False, None
    return "dense", False, None


def _nesting_pairs(df: pd.DataFrame, columns: list[str], rules: dict) -> list[dict]:
    """缺失列两两 2×2：只描述列间结构，不做机制判断。"""
    n = len(df)
    pairs: list[dict] = []
    threshold = float(rules["nesting"]["cooccur_ratio"])
    for i, col_a in enumerate(columns):
        a = df[col_a].isna().to_numpy()
        m_a = int(a.sum())
        for col_b in columns[i + 1:]:
            b = df[col_b].isna().to_numpy()
            m_b = int(b.sum())
            n_both = int(np.sum(a & b))
            n_only_a = int(np.sum(a & ~b))
            n_only_b = int(np.sum(~a & b))
            n_neither = int(np.sum(~a & ~b))
            expected = (m_a * m_b / n) if n else 0.0
            ratio = (n_both / expected) if expected > 0 else 0.0

            if n_only_b == 0 and n_only_a > 0:
                shape, direction = "complete_nested", "b_subset_a"
            elif n_only_a == 0 and n_only_b > 0:
                shape, direction = "complete_nested", "a_subset_b"
            elif n_only_a == 0 and n_only_b == 0:
                shape, direction = "complete_nested", "identical"
            elif ratio >= threshold:
                shape, direction = "cooccur", "none"
            else:
                shape, direction = "independent", "none"

            pairs.append({
                "a": col_a,
                "b": col_b,
                "shape": shape,
                "direction": direction,
                "p_b_given_a": _round(n_both / m_a) if m_a else None,
                "p_a_given_b": _round(n_both / m_b) if m_b else None,
                "n_both_missing": n_both,
                "n_only_a": n_only_a,
                "n_only_b": n_only_b,
                "n_neither": n_neither,
                "expected_both": _round(expected),
                "ratio_to_expected": _round(ratio, 2),
            })
    return pairs


def collect_facts(
    v1_path: Path,
    plan_meta: dict,
    index_columns: list[str] | None = None,
    row_order_semantics: str = "unknown",
    row_order_source: str = "default_assumption",
    rules: dict | None = None,
) -> tuple[dict, dict]:
    """构造 A2 数据事实；返回 (facts, positions)。只读 v1。"""
    if row_order_semantics not in ROW_ORDER_VALUES:
        raise ValueError(f"行序语义不合法：{row_order_semantics}")
    rules = rules or load_rules()
    df = pd.read_csv(v1_path)
    target = str(plan_meta.get("target") or plan_meta.get("目标列") or "").strip()
    if not target:
        raise ValueError("plan.json 里没有目标列（target）。")
    if target not in df.columns:
        raise ValueError(f"目标列不在 v1 里：{target}")

    index_columns = list(index_columns or loader.detect_index_columns(df, exclude=[target]))
    metas = _mapping_meta(plan_meta, df, index_columns, target)
    feature_columns = [meta["column"] for meta in metas]
    n = int(len(df))

    columns: list[dict] = []
    positions_map: dict[str, list[int]] = {}
    for meta in metas:
        column = meta["column"]
        series = df[column]
        m = int(series.isna().sum())
        if m == 0:
            continue
        pos = np.where(series.isna().to_numpy())[0]
        positions_map[column] = [int(value) for value in pos]
        summary = _position_summary(pos, n, rules)
        sparsity_hint, hard_exclusion, exclusion_reason = _sparsity(m, n, rules)
        shape = _shape_hint(summary, m, rules) if not hard_exclusion else {
            "label": "unknown",
            "evidence": {},
            "is_hint_only": True,
        }
        columns.append({
            "column": column,
            "variable_family": meta["variable_family"],
            "dtype": str(series.dtype),
            "value_kind": meta["value_kind"],
            "is_ordinal": meta["is_ordinal"],
            "n": n,
            "m": m,
            "missing_rate": _round(m / n),
            "missing_band": _missing_band(m / n, rules),
            "positions_full_ref": "missing_positions.json",
            "positions_summary": summary,
            "position_shape": shape,
            "ties": {
                "n_unique_positions": m,
                "tie_count": 0,
                "is_discrete_grid": True,
            },
            "k_constraint": _k_constraint(m, n, rules),
            "sparsity_hint": sparsity_hint,
            "hard_exclusion": hard_exclusion,
            "m_lt_10": m < int(rules["missing"]["skip_below"]),
            "exclusion_reason": exclusion_reason,
        })

    missing_columns = [item["column"] for item in columns]
    excluded = [
        {"column": item["column"], "m": item["m"], "reason": item["exclusion_reason"]}
        for item in columns if item["hard_exclusion"]
    ]
    for column in index_columns:
        if int(df[column].isna().sum()) > 0:
            excluded.append({"column": column, "m": int(df[column].isna().sum()), "reason": "index_column"})
    if int(df[target].isna().sum()) > 0:
        excluded.append({"column": target, "m": int(df[target].isna().sum()), "reason": "target_column"})

    rows_with_any_missing = (
        int(df[feature_columns].isna().any(axis=1).sum()) if feature_columns else 0
    )

    facts = {
        "schema_version": "stage5.facts.v1",
        "stage": 5,
        "data_version": "v1",
        "data_fingerprint": sha256_short(v1_path),
        "dataset": {
            "n_rows": n,
            "n_columns": len(feature_columns),
            "target_column": target,
            "index_columns": index_columns,
            "row_order_semantics": {
                "value": row_order_semantics,
                "source": row_order_source,
                "note": "按文件原始顺序，不假设时间/批次含义" if row_order_semantics == "unknown" else "用户指定",
            },
            "columns_with_missing": len(columns),
            "rows_with_any_missing": rows_with_any_missing,
            "rows_with_any_missing_rate": _round(rows_with_any_missing / n) if n else 0.0,
            "excluded_columns": excluded,
            "nesting_pairs": _nesting_pairs(df, missing_columns, rules),
        },
        "columns": columns,
    }

    _self_check(facts, positions_map, n, rules)
    return facts, positions_map


def _self_check(facts: dict, positions_map: dict, n: int, rules: dict) -> None:
    """A2 自检不变量：任何一条不过，就不允许进入 agent1。"""
    problems: list[str] = []
    dataset = facts["dataset"]
    skip_below = int(rules["missing"]["skip_below"])
    sparse_below = int(rules["missing"]["sparse_below"])
    if dataset["n_rows"] != n:
        problems.append("n_rows 与 v1 行数不一致")
    if dataset["columns_with_missing"] != len(facts["columns"]):
        problems.append("columns_with_missing 与 columns 数量不一致")
    if dataset["rows_with_any_missing"] > n:
        problems.append("rows_with_any_missing 超过 n_rows")

    for item in facts["columns"]:
        column = item["column"]
        positions = positions_map.get(column, [])
        m = int(item["m"])
        if m != len(positions):
            problems.append(f"{column}: m 与缺失位置数量不一致")
        if sum(item["positions_summary"]["histogram_20"]) != m:
            problems.append(f"{column}: histogram_20 求和不等于 m")
        if not 0 <= float(item["missing_rate"]) <= 1:
            problems.append(f"{column}: missing_rate 越界")
        if bool(item["m_lt_10"]) != (m < skip_below):
            problems.append(f"{column}: m_lt_10 标记错误")
        if item["hard_exclusion"] and not item["exclusion_reason"]:
            problems.append(f"{column}: 硬排除但缺少原因")
        if item["hard_exclusion"] and item["sparsity_hint"] is not None:
            problems.append(f"{column}: 硬排除但仍有分档提示")
        if item["sparsity_hint"] == "dense" and m < sparse_below:
            problems.append(f"{column}: dense 提示但 m 小于稀疏下限")
        if item["sparsity_hint"] == "sparse" and not (skip_below <= m < sparse_below):
            problems.append(f"{column}: sparse 提示但 m 不在稀疏区间")
        k = item["k_constraint"]
        if k["k_recommended"] is not None:
            if k["k_recommended"] > k["k_cap"] or k["k_recommended"] > k["k_max_by_E"]:
                problems.append(f"{column}: k_recommended 超过约束")
            if k["k_recommended"] > 0 and abs(k["e_at_recommended"] - m / k["k_recommended"]) > 1e-3:
                problems.append(f"{column}: e_at_recommended 与 m/K 不一致")

    if problems:
        raise ValueError("A2 自检未通过：" + "；".join(problems))


def build_task_cards(facts: dict) -> list[dict]:
    """A1：为每个可检验列生成一张任务卡（P2 每列一张）。"""
    cards: list[dict] = []
    for item in facts["columns"]:
        if item["hard_exclusion"]:
            continue
        payload = {
            "stage": 5,
            "task_type": "position_uniformity",
            "scope": "single_column",
            "data_version": facts["data_version"],
            "data_fingerprint": facts["data_fingerprint"],
            "columns": [item["column"]],
            "n": item["n"],
            "m": item["m"],
            "missing_rate": item["missing_rate"],
            "row_order_semantics": facts["dataset"]["row_order_semantics"],
            "seed": 42,
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        task_id = "S5-POS-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        card = {
            "task_id": task_id,
            **payload,
            "h0": "该列的 m 个缺失位置是从 n 个行位置中均匀抽出的（任意等大小位置子集概率相同）。",
            "output_purpose": [
                "阶段 5 报告：给出位置层是否可疑的结论句与检验表。",
                "阶段 9：作为缺失机制判断的前置证据；位置层只能排除行序/批次效应，不能定性 MCAR/MAR/MNAR。",
                "数据回查：若显著，给出可疑行号区间，供人工回查原始记录或录入批次。",
                "冻结复用：同数据集后续阶段复用同一方法卡与脚本。",
            ],
            "out_of_scope": [
                "不判断 MCAR / MAR / MNAR。",
                "不判断缺失与其他特征、目标变量的关系（列间层/目标层）。",
                "不决定删除、填充、插补方案。",
                "不修改任何数据，不产生新版本。",
            ],
            "conclusion_templates": [
                "显著：可排除行序 / 批次效应，也就排除了逐格随机丢失。",
                "不显著：未发现行序效应；但 MCAR 仍可能被别的变量推翻。",
            ],
            "success_criteria": [
                "每个执行的检验都给出：统计量、p 值、效应量、样本口径（n/m/K/E）。",
                "结论同时报 p 值与效应量；小样本只写未检出，不写随机。",
                "通过任务级不变量测试。",
                "脚本、审查记录、执行结果全部落盘，可追溯。",
            ],
            "preconditions": [
                "只统计原生缺失：0、-1、96/98 不算缺失。",
                "m ≥ 10；m < 10 的列不进入本任务。",
                f"行序语义：{facts['dataset']['row_order_semantics']['value']}；若为 random / unknown，游程检验不得用于结论。",
            ],
        }
        card["task_text"] = _task_text(card)
        cards.append(card)
    return cards


def _task_text(card: dict) -> str:
    column = card["columns"][0]
    return "\n".join([
        f"任务编号：{card['task_id']}",
        "阶段：5 · 缺失值探查（只读）",
        "任务类型：position_uniformity（位置层：缺失是否与行序独立）",
        "分析单位：single_column（一列一张卡）",
        f"数据版本：{card['data_version']}",
        f"数据指纹：{card['data_fingerprint']}",
        f"样本口径：n={card['n']}，m={card['m']}，缺失率={card['missing_rate']}",
        "",
        "【要回答的问题】",
        f"在训练集 v1 中，列「{column}」的 {card['m']} 个原生缺失位置，是否在 {card['n']} 个行位置上均匀分布？",
        "换句话说：缺失位置是否与行序独立，还是存在局部热点、整体漂移、块状成串或过度交替？",
        "",
        "【H0】",
        card["h0"],
        "",
        "【输出用途】",
        *[f"{index}. {text}" for index, text in enumerate(card["output_purpose"], 1)],
        "",
        "【明确不回答】",
        *[f"{index}. {text}" for index, text in enumerate(card["out_of_scope"], 1)],
        "",
        "【结论措辞】",
        *card["conclusion_templates"],
        "禁止写「证明是 MCAR」「确认是 MNAR」。",
        "",
        "【成功标准】",
        *[f"{index}. {text}" for index, text in enumerate(card["success_criteria"], 1)],
        "",
        "【前置条件】",
        *[f"{index}. {text}" for index, text in enumerate(card["preconditions"], 1)],
    ])


def to_prompt_projection(facts: dict, max_chars: int | None = None) -> dict:
    """提示词投影：去掉完整缺失位置，只保留 agent1 需要的事实。"""
    dataset = dict(facts["dataset"])
    dataset["nesting_pairs"] = [
        {
            key: pair[key]
            for key in ("a", "b", "shape", "direction", "p_b_given_a", "p_a_given_b", "n_both_missing")
        }
        for pair in dataset.get("nesting_pairs", [])
    ]
    columns = []
    for item in facts["columns"]:
        projected = {key: value for key, value in item.items() if key != "positions_full_ref"}
        columns.append(projected)
    projection = {
        "schema_version": facts["schema_version"],
        "stage": facts["stage"],
        "data_version": facts["data_version"],
        "data_fingerprint": facts["data_fingerprint"],
        "dataset": dataset,
        "columns": columns,
    }
    if max_chars:
        text = json.dumps(projection, ensure_ascii=False)
        if len(text) > max_chars:
            for item in projection["columns"]:
                item["positions_summary"].pop("histogram_20", None)
            text = json.dumps(projection, ensure_ascii=False)
        if len(text) > max_chars:
            for item in projection["columns"]:
                item["positions_summary"].pop("max_gap", None)
            text = json.dumps(projection, ensure_ascii=False)
    return projection


def write_artifacts(
    session_dir: Path,
    facts: dict,
    positions: dict,
    task_cards: list[dict],
    prompt_facts: dict,
) -> dict[str, Path]:
    """把 A1/A2/A3 的产物落到会话目录的 stage5/ 下。"""
    stage5_dir = session_dir / "stage5"
    stage5_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "facts": stage5_dir / "facts.json",
        "positions": stage5_dir / "missing_positions.json",
        "prompt": stage5_dir / "facts.prompt.json",
        "task_cards": stage5_dir / "task_cards.json",
    }
    paths["facts"].write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["positions"].write_text(json.dumps(positions, ensure_ascii=False), encoding="utf-8")
    paths["prompt"].write_text(json.dumps(prompt_facts, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["task_cards"].write_text(json.dumps(task_cards, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths


def run_session(
    session_dir: Path,
    row_order_semantics: str = "unknown",
    row_order_source: str = "default_assumption",
) -> dict:
    """对单个会话跑完 A1/A2/A3，返回产物路径与摘要。"""
    v1_path = session_dir / "v1.csv"
    plan_path = session_dir / "plan.json"
    if not v1_path.exists():
        raise FileNotFoundError(f"缺少 v1.csv：{v1_path}")
    if not plan_path.exists():
        raise FileNotFoundError(f"缺少 plan.json：{plan_path}")
    plan_meta = json.loads(plan_path.read_text(encoding="utf-8"))
    rules = load_rules()
    facts, positions = collect_facts(
        v1_path,
        plan_meta,
        row_order_semantics=row_order_semantics,
        row_order_source=row_order_source,
        rules=rules,
    )
    task_cards = build_task_cards(facts)
    prompt_facts = to_prompt_projection(facts, max_chars=int(rules["limits"]["prompt_max_chars"]))
    paths = write_artifacts(session_dir, facts, positions, task_cards, prompt_facts)
    return {
        "facts": facts,
        "task_cards": task_cards,
        "prompt_chars": len(json.dumps(prompt_facts, ensure_ascii=False)),
        "paths": paths,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def _print_summary(result: dict) -> None:
    facts = result["facts"]
    dataset = facts["dataset"]
    print("阶段 5 事实构造完成（只读，不调模型）")
    print(f"会话产物：{result['paths']['facts'].parent}")
    print(f"n={dataset['n_rows']}，参与分析列={dataset['n_columns']}，有缺失列={dataset['columns_with_missing']}")
    print(f"至少一列缺失的行={dataset['rows_with_any_missing']}（{dataset['rows_with_any_missing_rate']:.2%}）")
    print(f"行序语义：{dataset['row_order_semantics']['value']}（{dataset['row_order_semantics']['source']}）")
    print("")
    for item in facts["columns"]:
        k = item["k_constraint"]
        print(
            f"{item['column']}: m={item['m']}，缺失率={item['missing_rate']:.2%}，"
            f"档={item['missing_band']}，稀疏={item['sparsity_hint']}，"
            f"硬排除={item['hard_exclusion']}，K={k['k_recommended']}，E={k['e_at_recommended']}，"
            f"形状提示={item['position_shape']['label']}"
        )
    for pair in dataset["nesting_pairs"]:
        print(
            f"嵌套：{pair['a']} / {pair['b']} → {pair['shape']}（{pair['direction']}），"
            f"P(B|A)={pair['p_b_given_a']}，P(A|B)={pair['p_a_given_b']}"
        )
    print(f"任务卡：{len(result['task_cards'])} 张；提示词投影 {result['prompt_chars']} 字符")


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 5 A1/A2/A3 事实构造（只读，不调模型）")
    parser.add_argument("session_dir", help="会话目录，需包含 v1.csv 与 plan.json")
    parser.add_argument("--row-order", default="unknown", choices=ROW_ORDER_VALUES, help="行序语义，默认 unknown")
    parser.add_argument("--row-order-source", default="default_assumption", help="行序语义来源")
    args = parser.parse_args()

    result = run_session(
        Path(args.session_dir),
        row_order_semantics=args.row_order,
        row_order_source=args.row_order_source,
    )
    _print_summary(result)


if __name__ == "__main__":
    main()
