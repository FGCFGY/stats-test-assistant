# -*- coding: utf-8 -*-
"""把 ResultView 渲染成 Markdown 报告。"""

from __future__ import annotations

import json

from .models import ResultView


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value != value:
            return "—"
        return f"{value:.{digits}g}"
    return str(value)


def _fact_text(fact: dict) -> str:
    try:
        return json.dumps(fact, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        return str(fact)


def _sample_flow_lines(result: ResultView) -> list[str]:
    flow = result.sample_flow
    lines = [
        f"- 原始行数：{flow.n_total_raw if flow.n_total_raw is not None else flow.n_total}",
        f"- 去重模式：{flow.duplicate_mode}；去重排除：{flow.excluded_duplicates}",
        f"- A 后行数：{flow.n_total}",
        f"- 目标缺失排除：{flow.excluded_target_missing}",
        f"- 分组缺失排除：{flow.excluded_group_missing}",
        f"- 被检验变量缺失排除（原生）：{flow.excluded_variable_missing_native}",
        f"- 哨兵转缺失排除：{flow.excluded_variable_missing_sentinel}",
        f"- 分析样本：{flow.n_analysis}",
        f"- 两组样本量：{json.dumps(flow.group_n, ensure_ascii=False)}",
    ]
    return lines


def render_report(result: ResultView) -> str:
    context = result.context
    target = context.target
    facts = result.facts
    lines: list[str] = [
        "# 两组均值差异 · 检验报告",
        "",
        f"> 卡片：`{result.card_id}` {result.card_version}",
        f"> 状态：**{result.status}**",
        f"> 生成时间：{result.timestamp}",
        f"> 数据指纹：`{context.data_fingerprint}`",
        f"> 代码版本：{result.code_version}",
        "",
        "## 1. 分析口径",
        "",
        f"- 目标列：{target.column}",
        f"- 正类：{target.positive_label}（正类 {target.n_positive}，负类 {target.n_negative}）",
        f"- 分组：{facts.get('group', '—')}",
        f"- 被检验变量：{facts.get('variable', '—')}",
        * _sample_flow_lines(result),
        "",
        "## 2. 描述统计",
        "",
        "| 组 | n | 均值 | 中位数 | SD | Q1 | Q3 | 偏度 | 离群率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group in (facts.get("group1"), facts.get("group2")):
        if not group:
            continue
        lines.append(
            f"| {group.get('label')} | {group.get('n')} | {_fmt(group.get('mean'))} | "
            f"{_fmt(group.get('median'))} | {_fmt(group.get('sd'))} | "
            f"{_fmt(group.get('q1'))} | {_fmt(group.get('q3'))} | "
            f"{_fmt(group.get('skewness'))} | {_fmt(group.get('outlier_rate'))} |"
        )

    test = result.blocks.get("test")
    lines += ["", "## 3. 检验结果", ""]
    if test:
        lines += [
            "| 方法 | 统计量 | 自由度 | p 值 | 判定 | 方法来源 |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| {test.get('method')} | {_fmt(test.get('statistic'))} | "
            f"{_fmt(test.get('df'))} | {_fmt(test.get('p_value'))} | "
            f"{test.get('decision')} | {test.get('method_source')} |",
        ]
    else:
        lines.append("当前未做统计推断（检验被阻断或样本量不足）。")

    estimate = result.blocks.get("estimate")
    lines += ["", "## 4. 效应量", ""]
    if estimate:
        lines += [
            f"- 均值差：{_fmt(estimate.get('estimate'))}",
            f"- 95% CI：{_fmt((estimate.get('ci') or [None, None])[0])} ~ "
            f"{_fmt((estimate.get('ci') or [None, None])[1])}",
            f"- 方向：{estimate.get('direction')}",
            f"- CI 是否跨 0：{'是' if estimate.get('ci_crosses_zero') else '否'}",
            "",
            "| 效应量 | 值 | 95% CI | 说明 |",
            "| --- | --- | --- | --- |",
        ]
        for item in estimate.get("effect_sizes", []):
            lines.append(
                f"| {item.get('name')} | {_fmt(item.get('value'))} | "
                f"{_fmt(item.get('ci_low'))} ~ {_fmt(item.get('ci_high'))} | "
                f"{item.get('note') or ''} |"
            )
    else:
        lines.append("当前没有可用的效应量。")

    lines += ["", "## 5. 前提检查", ""]
    lines += [
        "| 前提 | 事实 | 判定 | 处理 |",
        "| --- | --- | --- | --- |",
    ]
    for item in result.preconditions:
        lines.append(
            f"| {item.name} | {_fact_text(item.fact)} | {item.verdict} | {item.handling} |"
        )

    lines += ["", "## 6. 不变量自检", ""]
    if result.invariants:
        lines += ["| 场景 | 结果 | 详情 |", "| --- | --- | --- |"]
        for item in result.invariants:
            lines.append(
                f"| {item.id} | {'通过' if item.passed else '失败'} | {item.detail} |"
            )
    else:
        lines.append("当前未运行不变量（检验被阻断或样本量不足）。")

    lines += ["", "## 7. 结论与边界", ""]
    explanation = result.explanation.get("text")
    if explanation:
        lines.append(explanation)
    lines.append(f"\n> 解释来源：{result.explanation.get('source', 'template')}")
    for item in result.blocks.get("boundary", []):
        lines.append(f"- {item}")

    lines += ["", "## 8. 方法与参数", ""]
    if result.method:
        lines += [
            f"- 方法：`{result.method.method}`",
            f"- 来源：{result.method.source}",
            f"- 参数：{json.dumps(result.method.params, ensure_ascii=False)}",
            f"- 选择理由：{result.method.why}",
        ]
        if result.method.deviation_reason:
            lines.append(f"- 偏离说明：{result.method.deviation_reason}")
    else:
        lines.append("当前没有方法选择。")
    if result.result and result.result.bootstrap_B is not None:
        lines.append(
            f"- Bootstrap：B={result.result.bootstrap_B}"
            f"（{result.result.bootstrap_source}）"
        )
        if result.result.p_resolution:
            lines.append(f"- 置换 p 值分辨率约 {result.result.p_resolution:.4f}")
    lines += [
        f"- 随机种子：{result.seed}",
        "",
        "> 本报告由确定性适配器 + 结果块组装生成；AI 只负责解释，不参与计算。",
    ]
    return "\n".join(lines) + "\n"
