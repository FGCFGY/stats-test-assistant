# -*- coding: utf-8 -*-
"""阶段 5 · G38：阶段报告（前置分析 + 检验结果 + agent4 解读 + 可复现信息）。"""

from __future__ import annotations

import json
from pathlib import Path

from .stage5_agent2 import script_slug
from . import stage5_agents as agents


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return lines


def build_report(session_dir: Path) -> dict:
    stage5 = session_dir / "stage5"
    facts = _load_json(stage5 / "facts.json")
    if facts is None:
        raise FileNotFoundError("还没有 facts.json，请先生成数据事实。")
    cards, _ = agents.load_effective_cards(session_dir)
    scripts = _load_json(stage5 / "scripts.ai.json") or []
    explanations = _load_json(stage5 / "explanation.json") or []
    invariants = _load_json(stage5 / "invariants" / "report.json") or {}
    frozen = _load_json(stage5 / "frozen_index.json") or []

    script_by = {item["column"]: item for item in scripts}
    explanation_by = {item["column"]: item for item in explanations}
    invariant_by = {item["column"]: item for item in invariants.get("columns", [])}

    dataset = facts["dataset"]
    lines = [
        "# 阶段 5 · 缺失值探查报告",
        "",
        f"- 数据版本：{facts['data_version']}",
        f"- 数据指纹：`{facts['data_fingerprint']}`",
        f"- 规模：{dataset['n_rows']} 行 × {dataset['n_columns']} 个特征列",
        f"- 行序语义：{dataset['row_order_semantics']['value']}"
        f"（{dataset['row_order_semantics']['source']}）",
        "",
        "## 一、前置分析",
        "",
        "### 缺失清点",
        "",
    ]
    lines += _table(
        ["列名", "变量族", "m", "缺失率", "分档", "稀疏档", "K建议", "E", "形状提示"],
        [
            [
                item["column"], item["variable_family"], item["m"],
                f"{item['missing_rate']:.2%}", item["missing_band"],
                item["sparsity_hint"], item["k_constraint"]["k_recommended"],
                item["k_constraint"]["e_at_recommended"], item["position_shape"]["label"],
            ]
            for item in facts["columns"]
        ],
    )
    lines += [
        "",
        f"其余 {dataset['n_columns'] - dataset['columns_with_missing']} 个特征列无原生缺失，未进入位置检验。",
    ]
    lines += ["", "### 缺失列嵌套", ""]
    nesting = dataset.get("nesting_pairs", [])
    if nesting:
        lines += _table(
            ["列 A", "列 B", "形状", "方向", "P(B\\|A)", "P(A\\|B)", "双方都缺行数"],
            [
                [
                    pair["a"], pair["b"], pair["shape"], pair["direction"],
                    pair["p_b_given_a"], pair["p_a_given_b"], pair["n_both_missing"],
                ]
                for pair in nesting
            ],
        )
    else:
        lines.append("没有两列同时有缺失，无需嵌套检查。")
    lines += ["", "### 未检验列", ""]
    excluded = dataset.get("excluded_columns", [])
    if excluded:
        lines += _table(["列名", "m", "原因"], [[x["column"], x["m"], x["reason"]] for x in excluded])
    else:
        lines.append("没有列因 m<10 或全缺失被排除。")

    lines += ["", "## 二、检验结果", ""]
    if not cards:
        lines.append("没有列进入位置检验（m<10 或全缺失）。")
    for card in cards:
        column = card["column"]
        script_item = script_by.get(column)
        if script_item is None:
            continue
        result = _load_json(stage5 / "results" / f"{script_item.get('slug') or script_slug(column)}.json")
        explanation = explanation_by.get(column, {})
        invariant = invariant_by.get(column, {})
        lines += [
            f"### {column}",
            "",
            f"- 方法：{card['method_name']}（{card['method_family']}）",
            f"- K / E：{card['k_choice']} / {card['expected_e']}",
            "",
        ]
        if result and result.get("tests"):
            if result.get("method_family") == "chi_square_fallback":
                lines.append("- 说明：本次检验使用卡方回退，仅含卡方一致性检查。")
            rows = [
                [
                    test.get("name"), test.get("statistic"), test.get("p_value"),
                    json.dumps(test.get("extra", {}), ensure_ascii=False)[:160],
                ]
                for test in result["tests"]
            ]
            lines += _table(["检验", "统计量", "p 值", "附加"], rows)
        else:
            lines.append("本次检验未产生可用结果。")
        if explanation:
            lines += ["", f"**结论**：{explanation.get('conclusion', '')}"]
            if explanation.get("caveat"):
                lines += ["", f"**补充说明**：{explanation['caveat']}"]
        if invariant:
            lines += [
                "",
                f"**任务级不变量**：{'通过' if invariant.get('overall_pass') else '未通过'}；"
                f"均匀显著率={invariant.get('uniform_significant_rate')}，"
                f"成段显著率={invariant.get('block_significant_rate')}。",
            ]
        lines.append("")

    lines += ["", "## 三、agent4 解读", ""]
    explanation_path = stage5 / "explanation.md"
    if explanation_path.exists():
        lines.append(explanation_path.read_text(encoding="utf-8").replace("# 阶段 5 · ", "### "))
    else:
        lines.append("尚未生成 agent4 解读。")

    lines += ["", "## 四、可复现信息", ""]
    lines += [
        f"- 数据指纹：`{facts['data_fingerprint']}`",
        f"- 随机种子：42",
        f"- 不变量测试：repeats={invariants.get('repeats')}，alpha={invariants.get('alpha')}，"
        f"n_perm={invariants.get('n_perm')}",
    ]
    if frozen:
        lines += ["- 冻结版本："]
        for item in frozen:
            lines.append(
                f"  - {item['column']}：`{item['key']}/{item['version']}`"
                f"（{'复用' if item.get('reused') else '新建'}）"
            )
    else:
        lines.append("- 冻结版本：尚未冻结")

    path = stage5 / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"path": path, "text": "\n".join(lines)}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 G38：生成阶段报告")
    parser.add_argument("session_dir")
    args = parser.parse_args()
    result = build_report(Path(args.session_dir))
    print(f"报告：{result['path']}")


if __name__ == "__main__":
    main()
