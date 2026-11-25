# -*- coding: utf-8 -*-
"""阶段 5 · G34b：辅助决策信息。

只解读前置分析事实（缺失清点、位置形状、嵌套、未检验列），
不推荐方法、不决定处置、不判断 MCAR/MAR/MNAR；数字必须来自 facts。
"""

from __future__ import annotations

import json
from pathlib import Path

from . import llm_client
from .stage5_explain import _flatten_numbers, _unknown_numbers


def _program_summary(facts: dict) -> str:
    dataset = facts["dataset"]
    lines = [
        "### 前置分析事实",
        "",
        f"- 训练集 v1：{dataset['n_rows']} 行，{dataset['n_columns']} 个特征列，"
        f"{dataset['columns_with_missing']} 列有原生缺失。",
        f"- 至少一列缺失的行：{dataset['rows_with_any_missing']}"
        f"（{dataset['rows_with_any_missing_rate']:.2%}）。",
        f"- 其余 {dataset['n_columns'] - dataset['columns_with_missing']} 个特征列无原生缺失，未进入位置检验。",
    ]
    for item in facts["columns"]:
        k = item["k_constraint"]
        lines.append(
            f"- `{item['column']}`：m={item['m']}，缺失率={item['missing_rate']:.2%}，"
            f"分档={item['missing_band']}，稀疏档={item['sparsity_hint']}，"
            f"K建议={k['k_recommended']}，E={k['e_at_recommended']}，"
            f"形状提示={item['position_shape']['label']}。"
        )
    for pair in dataset.get("nesting_pairs", []):
        lines.append(
            f"- 嵌套：`{pair['a']}` / `{pair['b']}` → {pair['shape']}（{pair['direction']}），"
            f"P(B|A)={pair['p_b_given_a']}，P(A|B)={pair['p_a_given_b']}。"
        )
    if dataset.get("excluded_columns"):
        lines.append(
            "- 未检验列："
            + "、".join(f"`{item['column']}`（{item['reason']}）" for item in dataset["excluded_columns"])
        )
    return "\n".join(lines)


def _allowed(facts: dict) -> set[float]:
    allowed = _flatten_numbers(facts)
    allowed |= {value * 100 for value in list(allowed)}
    allowed |= {0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 100.0}
    return allowed


def generate_assist(session_dir: Path) -> dict:
    facts_path = session_dir / "stage5" / "facts.json"
    if not facts_path.exists():
        raise FileNotFoundError("还没有数据事实，请先点击「① 生成数据事实」。")
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    program = _program_summary(facts)
    text = program
    source = "program"

    if llm_client.is_configured():
        system = """你是风控 EDA 的阶段 5 前置分析解读助手。
只解读给定事实：哪些列缺失、缺失多少、位置形状提示、列间嵌套、哪些列未检验。
不要推荐检验方法、不要决定删除/填充/插补、不要判断 MCAR/MAR/MNAR。
只使用给定数字，不得编造；中文，300 字以内；不要输出代码块。"""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": program},
        ]
        allowed = _allowed(facts)
        for _ in range(2):
            try:
                content = llm_client.chat(messages, json_mode=False).strip()
            except llm_client.LLMError:
                break
            unknown = _unknown_numbers(content, allowed)
            if not unknown:
                text = content
                source = "agent"
                break
            messages.append({
                "role": "user",
                "content": "数字不在白名单：" + "、".join(f"{value:g}" for value in unknown[:10])
                + "。请只用给定事实里的数字重写。",
            })

    out_dir = session_dir / "stage5"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "assist.md"
    path.write_text(f"### 辅助决策信息（{source}）\n\n{text}\n", encoding="utf-8")
    return {"text": text, "source": source, "path": path}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 G34b：辅助决策信息")
    parser.add_argument("session_dir")
    args = parser.parse_args()
    result = generate_assist(Path(args.session_dir))
    print(f"来源：{result['source']}；文件：{result['path']}")
    print(result["text"])


if __name__ == "__main__":
    main()
