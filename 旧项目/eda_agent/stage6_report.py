# -*- coding: utf-8 -*-
"""阶段 6 · 阶段报告：概览 + 两个分区 + 伪值转换 + 可复现信息。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from . import stage6_facts

TYPE_LABELS = {
    "continuous": "连续型",
    "count": "计数型",
    "categorical": "类别型",
    "binary": "二值型",
    "constant": "单值列",
    "all_missing": "全缺失",
    "suspected_id": "疑似 ID",
    "unknown": "待确认",
}


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return lines


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        text = f"{value:.{digits}g}"
        return text
    return str(value)


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{float(value):.2%}"


def build_report(session_dir: Path) -> dict:
    stage6 = session_dir / "stage6"
    facts = _load_json(stage6 / "facts.json")
    if facts is None:
        raise FileNotFoundError("还没有阶段 6 facts，请先完成类型判定。")
    transform = _load_json(stage6 / "transform.json") or {}
    missing = _load_json(stage6 / "missing_list_v2.json") or {}
    v2_path = session_dir / "v2.csv"
    v2_fingerprint = stage6_facts._fingerprint(v2_path) if v2_path.exists() else None

    columns = facts["columns"]
    type_counts: dict[str, int] = {}
    for item in columns:
        type_counts[item["type"]] = type_counts.get(item["type"], 0) + 1

    lines = [
        "# 阶段 6 · 单变量分析报告",
        "",
        f"- 数据版本：v1 → v2",
        f"- 数据指纹：`{facts['data_fingerprint']}`",
        f"- 规模：{facts['dataset']['n_rows']:,} 行 × {len(columns)} 个特征列",
        f"- 目标列：{facts['dataset']['target_column']}",
        f"- 规则版本：{facts['rules_version']}",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        "",
        "## 一、概览",
        "",
        "### 类型分布",
        "",
    ]
    lines += _table(
        ["类型", "列数"],
        [[TYPE_LABELS.get(key, key), value] for key, value in type_counts.items()],
    )
    lines += ["", "### 缺失总览", ""]
    missing_by = {item["column"]: item for item in missing.get("columns", [])}
    if missing_by:
        lines += _table(
            ["列", "原生缺失", "伪值缺失", "总缺失", "缺失率"],
            [
                [
                    item["column"],
                    item["native_missing"],
                    item["pseudo_missing"],
                    item["total_missing"],
                    _pct(item["missing_rate"]),
                ]
                for item in missing.get("columns", [])
                if item["total_missing"] > 0
            ],
        )
    else:
        lines.append("尚未生成 v2，缺失总览不可用。")

    records = transform.get("columns") or []
    lines += ["", "### 伪值转换摘要", ""]
    if records:
        lines += _table(
            ["列", "旗帜列", "候选值", "转换行数", "转换前缺失", "转换后缺失"],
            [
                [item["column"], item["flag"], "、".join(item["values"]), item["rows"],
                 item["missing_before"], item["missing_after"]]
                for item in records
            ],
        )
    else:
        lines.append("v2 为 v1 副本，未转换任何列。")

    continuous = [item for item in columns if item["type"] == "continuous"]
    discrete = [item for item in columns if item["type"] in ("categorical", "binary", "count")]

    lines += ["", "## 二、连续变量", ""]
    if continuous:
        rows = []
        for item in continuous:
            summary = item.get("summary") or {}
            rows.append([
                item["column"], item["n"], _pct(item["missing_rate"]),
                _fmt(summary.get("skew")), summary.get("skew_level"),
                _fmt(summary.get("mean")), _fmt(summary.get("median")),
                _fmt(summary.get("min")), _fmt(summary.get("max")),
                summary.get("outlier_method"),
                int(summary.get("outlier_low", 0)) + int(summary.get("outlier_high", 0)),
            ])
        lines += _table(
            ["列", "n", "缺失率", "偏度", "偏斜档位", "均值", "中位数", "最小值", "最大值", "极端值方法", "极端值个数"],
            rows,
        )
        chart = stage6 / "charts" / "continuous_grid.png"
        if chart.exists():
            lines += ["", "![连续变量图表](charts/continuous_grid.png)"]
    else:
        lines.append("没有连续变量。")

    lines += ["", "## 三、非连续变量", ""]
    if discrete:
        rows = []
        for item in discrete:
            summary = item.get("summary") or {}
            rows.append([
                item["column"], TYPE_LABELS.get(item["type"], item["type"]),
                summary.get("nunique"), item["n"], _pct(item["missing_rate"]),
                summary.get("mode"), _pct(summary.get("mode_share")),
                summary.get("ordinal"),
                _pct(summary.get("zero_share")) if summary.get("zero_share") is not None else "—",
            ])
        lines += _table(
            ["列", "类型", "nunique", "n", "缺失率", "众数", "众数占比", "有序性", "零值占比"],
            rows,
        )
        chart = stage6 / "charts" / "discrete_grid.png"
        if chart.exists():
            lines += ["", "![非连续变量图表](charts/discrete_grid.png)"]
    else:
        lines.append("没有非连续变量。")

    special = [item for item in columns if item["type"] in ("constant", "all_missing", "suspected_id", "unknown")]
    lines += ["", "## 四、单值 / 全缺失 / 疑似 ID / 待确认", ""]
    if special:
        lines += _table(
            ["列", "类型", "依据"],
            [[item["column"], TYPE_LABELS.get(item["type"], item["type"]), item["type_reason"]] for item in special],
        )
    else:
        lines.append("没有特殊列。")

    lines += ["", "## 五、伪值候选", ""]
    candidate_rows = []
    for item in columns:
        for candidate in item.get("pseudo_candidates") or []:
            if candidate.get("confidence") == "low":
                continue
            candidate_rows.append([
                item["column"], candidate["value"], candidate["count"], _pct(candidate["share"]),
                "是" if candidate["witnesses"]["business_impossible"] else "否",
                "是" if candidate["witnesses"]["gap"] else "否",
                "是" if candidate["witnesses"]["cluster"] else "否",
                candidate["confidence"],
                "是" if candidate.get("domain_sentinel") else "否",
            ])
    if candidate_rows:
        lines += _table(
            ["列", "候选值", "频数", "占比", "业务不可能", "断档", "聚集", "置信度", "领域哨兵"],
            candidate_rows,
        )
    else:
        lines.append("没有中高置信度伪值候选。")

    lines += ["", "## 六、agent4 解读", ""]
    explanation_path = stage6 / "explanation.md"
    if explanation_path.exists():
        lines.append(explanation_path.read_text(encoding="utf-8").replace("# 阶段 6 · ", "### "))
    else:
        lines.append("尚未生成 agent4 解读。")

    lines += ["", "## 七、未做项", ""]
    lines.append(
        "本期未做异常值判定（M6-9~M6-16：L0-0 / L0-A / L0-C / L1 / L2 / L3 / 离散分支 / 身份判定），"
        "报告中的极端值计数只作描述，不判身份、不处置。"
    )

    lines += ["", "## 八、可复现信息", ""]
    lines += [
        f"- v1 数据指纹：`{facts['data_fingerprint']}`",
        f"- v2 数据指纹：`{v2_fingerprint}`" if v2_fingerprint else "- v2 数据指纹：尚未生成",
        f"- 规则版本：{facts['rules_version']}",
        f"- 类型确认时间：{facts.get('confirmed_at', '未记录')}",
        f"- 转换列：{('、'.join(item['column'] for item in records)) if records else '无'}",
    ]

    report_path = stage6 / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"path": report_path, "v2_fingerprint": v2_fingerprint}
