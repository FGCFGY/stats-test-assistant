# -*- coding: utf-8 -*-
"""阶段 5 · A6/A7：agent1 方法卡 schema、校验、mock 生成与用户版渲染。

本模块先不调用真实模型：用 mock_agent1 按数据事实生成一张方法卡，
验证 schema、跨字段约束和用户版展示；真实模型接入放在下一步。
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from . import llm_client

SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_method_card.schema.json"
KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5_知识注入.json"

P_VALUE_FIELDS = {"p_value", "p_perm", "p_chi", "p_ks", "p_runs", "p"}
STATISTIC_FIELDS = {"statistic", "max_abs_z", "chi2", "ks_d", "runs_r", "longest_block"}


def load_method_card_schema(path: Path = SCHEMA_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少方法卡 schema：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_method_card_schema(card: dict, schema: dict | None = None) -> list[str]:
    """只做 JSON Schema 校验（类型、必填、枚举、额外字段）。"""
    schema = schema or load_method_card_schema()
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(card), key=lambda error: list(error.path))
    return [
        f"{'/'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in errors
    ]


def validate_method_card(
    card: dict,
    task_card: dict,
    facts_column: dict,
    rules: dict,
    schema: dict | None = None,
) -> list[str]:
    """schema + 跨字段约束：方法族、K/E、行序、输出字段、偏离说明。"""
    problems = validate_method_card_schema(card, schema)
    if problems:
        return problems

    column = str(facts_column.get("column", ""))
    if card.get("column") != column:
        problems.append(f"column 与方法卡不一致：{card.get('column')} != {column}")
    if card.get("task_id") != task_card.get("task_id"):
        problems.append("task_id 与任务卡不一致")

    if facts_column.get("hard_exclusion"):
        problems.append("硬排除列不应生成方法卡")

    row_order = str(task_card.get("row_order_semantics", {}).get("value", "unknown"))
    if card.get("row_order_used") and row_order in ("unknown", "random"):
        problems.append("行序语义为 unknown/random 时，row_order_used 不能为 true")

    m = int(facts_column["m"])
    min_expected = int(facts_column["k_constraint"]["min_expected"])
    k_cap = int(facts_column["k_constraint"]["k_cap"])
    k_max = int(facts_column["k_constraint"]["k_max_by_E"])
    k_choice = card.get("k_choice")
    expected_e = card.get("expected_e")
    sparsity = facts_column.get("sparsity_hint")

    if sparsity == "dense":
        if not isinstance(k_choice, int):
            problems.append("dense 列必须给出 k_choice")
        else:
            if not 1 <= k_choice <= min(k_cap, k_max):
                problems.append(f"k_choice 越界：{k_choice} 不在 [1, {min(k_cap, k_max)}]")
            if expected_e is None or float(expected_e) < min_expected:
                problems.append("dense 列的 expected_e 必须 ≥ min_expected")
            elif abs(float(expected_e) - m / k_choice) > 1e-3:
                problems.append("expected_e 与 m / k_choice 不一致")
    elif sparsity == "sparse":
        if k_choice is not None:
            if not isinstance(k_choice, int) or not 1 <= k_choice <= min(k_cap, k_max):
                problems.append(f"sparse 列若分箱，k_choice 必须在 [1, {min(k_cap, k_max)}]")
            if expected_e is None or float(expected_e) < min_expected:
                problems.append("sparse 列若分箱，expected_e 必须 ≥ min_expected")
            elif abs(float(expected_e) - m / k_choice) > 1e-3:
                problems.append("expected_e 与 m / k_choice 不一致")
        elif expected_e is not None:
            problems.append("sparse 且不分箱时，expected_e 应为 null")

    family = card.get("method_family")
    if family == "dense_four_tests" and sparsity != "dense":
        problems.append("dense_four_tests 只能用于 dense 列")
    if family == "sparse_permutation" and sparsity != "sparse":
        problems.append("sparse_permutation 只能用于 sparse 列")
    if family == "other" and not card.get("deviations"):
        problems.append("method_family=other 时必须写偏离说明")

    names = {
        str(field.get("name"))
        for field in card.get("output_fields", [])
        if isinstance(field, dict)
    }
    if family == "dense_four_tests":
        required = {"p_perm", "p_chi", "ks_d", "n", "m", "k", "e"}
        missing = required - names
        if missing:
            problems.append("dense 方法卡缺少输出字段：" + "、".join(sorted(missing)))
    elif family == "sparse_permutation":
        required = {"p_perm", "longest_block", "n", "m"}
        missing = required - names
        if missing:
            problems.append("sparse 方法卡缺少输出字段：" + "、".join(sorted(missing)))
    else:
        if not names & P_VALUE_FIELDS:
            problems.append("输出字段缺少 p 值")
        if not names & STATISTIC_FIELDS:
            problems.append("输出字段缺少统计量")

    return problems


def mock_agent1(task_card: dict, facts_column: dict, rules: dict) -> dict:
    """按数据事实生成 mock 方法卡；只用于验证契约，不代表真实模型输出。"""
    if facts_column.get("hard_exclusion"):
        raise ValueError(f"{facts_column.get('column')} 是硬排除列，不生成方法卡")
    column = str(facts_column["column"])
    m = int(facts_column["m"])
    n = int(facts_column["n"])
    row_order = str(task_card.get("row_order_semantics", {}).get("value", "unknown"))
    row_order_used = row_order in ("time", "variable_order")
    sparsity = facts_column.get("sparsity_hint")
    created_at = datetime.now().isoformat(timespec="seconds")

    if sparsity == "dense":
        k_choice = facts_column["k_constraint"]["k_recommended"]
        expected_e = facts_column["k_constraint"]["e_at_recommended"]
        runs_label = "游程补盲" if row_order_used else "游程登记"
        runs_note = "行序语义有意义，游程参与结论" if row_order_used else "行序语义为 unknown，游程只登记、不参与结论"
        return {
            "schema_version": "stage5.method_card.v1",
            "task_id": task_card["task_id"],
            "column": column,
            "method_name": f"四检验组合（max|z| 置换主判 + 卡方一致性 + KS 效应量 + {runs_label}）",
            "method_family": "dense_four_tests",
            "why_suitable": (
                f"m={m}，K={k_choice}，E={expected_e}，每箱期望缺失不低于 10；"
                f"max|z| 能定位局部热点，卡方查整体密度，KS 量整体偏离幅度，游程查相邻成团；{runs_note}。"
            ),
            "math_form": (
                "共用 H0：缺失位置在 n 个行位置中均匀分布，单格缺失概率 p=m/n="
                f"{facts_column['missing_rate']}。K={k_choice}，E=m/K={expected_e}；"
                "卡方统计量 Σ(obs-E)^2/[Var]，Var=E(1-p)，df=K-1；"
                "max|z| 的 p 值由 B 次置换得到，p=(#(sim≥obs)+1)/(B+1)，热点 hot=argmax|z|；"
                "KS 的 D 与均匀分布比；游程 R 检验相邻符号变化。"
            ),
            "data_adjustments": [
                f"K={k_choice}，E={expected_e}（按本列 m 单独定，不与其他列统一箱数）",
                "置换使用同一套箱边界，随机种子 42，B=1000",
                f"行序语义为 {row_order}，游程只登记、不参与结论" if not row_order_used else "行序语义有意义，游程参与结论",
                "只统计原生缺失：0、-1、96/98 不算缺失",
            ],
            "assumptions": [
                "H0 下 m 个缺失位置是 n 个位置中的等概率子集",
                "每箱期望缺失不低于 10，卡方正态近似可用",
                "置换零分布与观测使用同一套箱边界",
                "位置层只能排除行序/批次效应，不能定性 MCAR/MAR/MNAR",
            ],
            "output_fields": [
                {"name": "n", "type": "integer", "description": "行数"},
                {"name": "m", "type": "integer", "description": "原生缺失数"},
                {"name": "k", "type": "integer", "description": "箱数"},
                {"name": "e", "type": "number", "description": "每箱期望缺失"},
                {"name": "max_abs_z", "type": "number", "description": "最大标准化偏离"},
                {"name": "p_perm", "type": "number", "description": "max|z| 置换 p 值"},
                {"name": "hot_bin", "type": "string", "description": "偏离最大的箱区间"},
                {"name": "chi2", "type": "number", "description": "卡方统计量"},
                {"name": "p_chi", "type": "number", "description": "卡方 p 值"},
                {"name": "ks_d", "type": "number", "description": "KS 的 D 效应量"},
                {"name": "p_runs", "type": "number", "description": "游程检验 p 值（行序有意义时才用）"},
            ],
            "script_requirements": [
                "读取 v1 与指定列，只读，不得修改数据",
                "输出单个 JSON 文件，字段与 output_fields 对齐",
                "随机种子 42，置换次数 1000",
                "边界防御：m=0 或全缺失返回未检出；K≤0 或 E<min_expected 报错；单箱跳过卡方；除法做除零保护；输出 p 值校验在 [0,1]",
                "只允许 import numpy/pandas/scipy/math/statistics/json",
                "异常时输出 {\"ok\": false, \"error\": {...}}，退出码非 0",
            ],
            "explanation_points": [
                "max|z| 作主判：能定位具体箱，置换自带多重比较校正",
                "卡方只作一致性检查，K 大时极易显著，不能单独下结论",
                "KS 的 D 是效应量，D<0.02 可视为实际均匀",
                "游程只在行序有业务含义时参与结论",
                "位置层通过不等于 MCAR",
                "结论模板（agent4 用）：显著→可排除行序/批次效应，也就排除了逐格随机丢失。",
                "结论模板（agent4 用）：不显著→未发现行序效应，但 MCAR 仍可能被别的变量推翻。",
            ],
            "knowledge_refs": [
                {"source": "2.1", "section": "§四 树 A", "usage": "选型与主判"},
                {"source": "2.1", "section": "§七 判读规则", "usage": "p 值与效应量双报"},
                {"source": "2.7", "section": "§八 卡方真实方差", "usage": "卡方分母 E(1-p)"},
                {"source": "2.8", "section": "KS", "usage": "效应量 D"},
                {"source": "2.9", "section": "游程", "usage": "相邻成团"},
                {"source": "2.10", "section": "max|z| 置换", "usage": "主判与定位"},
            ],
            "deviations": [],
            "k_choice": k_choice,
            "expected_e": expected_e,
            "row_order_used": row_order_used,
            "created_by": "mock_agent1",
            "created_at": created_at,
        }

    if sparsity == "sparse":
        return {
            "schema_version": "stage5.method_card.v1",
            "task_id": task_card["task_id"],
            "column": column,
            "method_name": "稀疏分支：最长连续缺失段 + 置换校准",
            "method_family": "sparse_permutation",
            "why_suitable": (
                f"m={m}，分箱后每箱期望不足 10，卡方近似失效；"
                "改用不依赖箱数的最长连续缺失段，并用置换造零分布。"
            ),
            "math_form": (
                "统计量 L=最长连续缺失段长度；H0 下从 n 个位置随机抽 m 个，重复 B 次得到 L 的零分布；"
                "p=(#(L_sim>=L)+1)/(B+1)。"
            ),
            "data_adjustments": [
                "不分箱",
                "置换 B=1000，随机种子 42",
                "只统计原生缺失：0、-1、96/98 不算缺失",
            ],
            "assumptions": [
                "H0 下缺失位置是 n 个位置中的等概率子集",
                "m 较小，稀疏分支功效有限，未检出不能断言随机",
                "位置层只能排除行序/批次效应，不能定性 MCAR/MAR/MNAR",
            ],
            "output_fields": [
                {"name": "n", "type": "integer", "description": "行数"},
                {"name": "m", "type": "integer", "description": "原生缺失数"},
                {"name": "longest_block", "type": "integer", "description": "最长连续缺失段长度"},
                {"name": "p_perm", "type": "number", "description": "最长连续段的置换 p 值"},
            ],
            "script_requirements": [
                "读取 v1 与指定列，只读，不得修改数据",
                "输出单个 JSON 文件，字段与 output_fields 对齐",
                "随机种子 42，置换次数 1000",
                "边界防御：m=0 或全缺失返回未检出；K≤0 或 E<min_expected 报错；单箱跳过卡方；除法做除零保护；输出 p 值校验在 [0,1]",
                "只允许 import numpy/pandas/scipy/math/statistics/json",
                "异常时输出 {\"ok\": false, \"error\": {...}}，退出码非 0",
            ],
            "explanation_points": [
                "m<30，分箱检验功效不足，改用不依赖箱数的最长连续段",
                "置换零分布用于校准，p 值分子分母都 +1",
                "稀疏分支只能写未检出，不能写缺失随机",
                "位置层通过不等于 MCAR",
                "结论模板（agent4 用）：显著→可排除行序/批次效应，也就排除了逐格随机丢失。",
                "结论模板（agent4 用）：不显著→未发现行序效应，但 MCAR 仍可能被别的变量推翻。",
            ],
            "knowledge_refs": [
                {"source": "2.1", "section": "§四 树 C", "usage": "稀疏分支选型"},
                {"source": "2.6", "section": "置换检验", "usage": "零分布与 p 值"},
                {"source": "2.10", "section": "max|z| 与置换", "usage": "置换实现"},
            ],
            "deviations": [
                {
                    "source": "2.1 §四 树 A",
                    "reason": "m<30，E=m/K<10，分箱近似失效",
                    "impact": "改用树 C 稀疏分支，只给弱结论",
                }
            ],
            "k_choice": None,
            "expected_e": None,
            "row_order_used": False,
            "created_by": "mock_agent1",
            "created_at": created_at,
        }

    raise ValueError(f"{column} 既不是 dense 也不是 sparse，无法生成方法卡")


def render_method_card(card: dict) -> str:
    """用户版方法卡：给人看的面板，不展示脚本。"""
    def bullets(items: list[str]) -> list[str]:
        return [f"- {item}" for item in items] or ["- 无"]

    k_text = "不分箱（稀疏分支）" if card["k_choice"] is None else f"K={card['k_choice']}，E={card['expected_e']}"
    lines = [
        f"### 方法卡 · {card['column']}",
        "",
        f"- **方法名**：{card['method_name']}",
        f"- **方法族**：{card['method_family']}",
        f"- **任务卡**：{card['task_id']}",
        f"- **K / E**：{k_text}",
        f"- **行序用于结论**：{'是' if card['row_order_used'] else '否'}",
        "",
        "**为什么适合本次数据**",
        "",
        card["why_suitable"],
        "",
        "**数学形式**",
        "",
        card["math_form"],
        "",
        "**针对数据特点的调整**",
        "",
        *bullets(card["data_adjustments"]),
        "",
        "**假设与前提**",
        "",
        *bullets(card["assumptions"]),
        "",
        "**输出字段**",
        "",
        *[f"- `{field['name']}`（{field['type']}）：{field['description']}" for field in card["output_fields"]],
        "",
        "**给 agent2 的脚本要求**",
        "",
        *bullets(card["script_requirements"]),
        "",
        "**给 agent4 的解释要点**",
        "",
        *bullets(card["explanation_points"]),
        "",
        "**知识引用**",
        "",
        *[f"- {ref['source']} {ref['section']}：{ref['usage']}" for ref in card["knowledge_refs"]],
        "",
        "**偏离说明**",
        "",
        *(
            [f"- 偏离 {item['source']}：{item['reason']}；影响：{item['impact']}" for item in card["deviations"]]
            if card["deviations"] else ["- 无"]
        ),
    ]
    return "\n".join(lines)


def load_knowledge(path: Path = KNOWLEDGE_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少知识注入清单：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def assemble_knowledge(manifest: dict) -> tuple[str, int]:
    """按清单拼接知识参考，超过 max_chars 就按条目截断，不硬塞。"""
    max_chars = int(manifest.get("max_chars", 8000))
    blocks: list[str] = []
    total = 0
    for section in manifest.get("sections", []):
        block = (
            f"[{section['id']}] 来源：{section['source']}；章节：{section['section']}；"
            f"标题：{section['title']}；用途：{section['usage']}\n{section['content']}"
        )
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks), total


def _parse_json(content: str) -> dict:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def _filter_projection(prompt_facts: dict, column: str) -> dict:
    """只给 agent1 当前列的事实，避免另一列的细节干扰。"""
    projection = json.loads(json.dumps(prompt_facts, ensure_ascii=False))
    projection["columns"] = [item for item in projection["columns"] if item["column"] == column]
    pairs = projection["dataset"].get("nesting_pairs", [])
    projection["dataset"]["nesting_pairs"] = [
        pair for pair in pairs if pair["a"] == column or pair["b"] == column
    ]
    return projection


def build_agent1_messages(task_card: dict, facts_projection: dict, knowledge_text: str) -> list[dict]:
    system = """你是风控 EDA 的阶段 5「位置层检验方法设计师」（agent1）。你不直接算结果，只设计一个可执行、可审查的方法，并输出固定 JSON 方法卡。

硬约束：
1. 只回答任务卡里的问题：缺失位置是否与行序独立。不判断 MCAR/MAR/MNAR，不判断列间层/目标层，不决定填充/删除，不修改数据。
2. 只能使用知识参考里的方法；knowledge_refs 至少一条，写清 source/section/usage。偏离知识参考或偏离推荐档时，deviations 必须写 source/reason/impact。
3. K 必须满足 K ≤ min(k_cap, m//min_expected)，且 E=m/K ≥ min_expected；dense 列必须给 k_choice 和 expected_e；sparse 列可以不分箱（k_choice=null, expected_e=null）。
4. 行序语义为 unknown/random 时，row_order_used 必须 false，游程不得用于结论。
5. method_family 只能是 dense_four_tests / sparse_permutation / other；other 必须写偏离说明。
6. output_fields 只列脚本要计算的统计量，不要列 conclusion；两句结论模板放 explanation_points，供 agent4 使用；只输出 JSON，不要 markdown、不要解释文字。"""

    user = f"""【任务卡】
{task_card['task_text']}

【数据事实】
{json.dumps(facts_projection, ensure_ascii=False, indent=2)}

【知识参考】（引用时用 source + section）
{knowledge_text}

【输出格式】
输出一个 JSON 对象，字段如下：
- schema_version: 固定 "stage5.method_card.v1"
- task_id: 任务卡里的 task_id
- column: 列名
- method_name: 方法名
- method_family: dense_four_tests / sparse_permutation / other
- why_suitable: 为什么适合本次数据，必须引用数据事实里的 m/K/E
- math_form: 数学形式与统计量
- data_adjustments: 字符串数组，针对本列 m/K/E/行序的调整
- assumptions: 字符串数组
- output_fields: 对象数组，每项 {{name, type, description}}，只列脚本要计算的统计量，不要列 conclusion，type 只能是 number/integer/string/boolean/object/array
- script_requirements: 字符串数组，给 agent2
- explanation_points: 字符串数组，给 agent4
- knowledge_refs: 对象数组，每项 {{source, section, usage}}，至少一条，必须来自上面的知识参考
- deviations: 对象数组，每项 {{source, reason, impact}}，没有就 []
- k_choice: 整数或 null
- expected_e: 数字或 null
- row_order_used: true/false
- created_by: "agent1"
- created_at: ISO 时间字符串

只输出 JSON。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def call_agent1(
    task_card: dict,
    facts_column: dict,
    facts_projection: dict,
    knowledge_text: str,
    rules: dict,
    schema: dict,
    max_attempts: int = 2,
) -> tuple[dict, list[dict]]:
    """真实 agent1：调用模型、解析 JSON、校验；失败带错误重试。"""
    messages = build_agent1_messages(task_card, facts_projection, knowledge_text)
    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        content = llm_client.chat(messages, json_mode=True)
        attempts.append({"attempt": attempt, "content": content})
        try:
            card = _parse_json(content)
        except Exception as exc:
            card = None
            problems = [f"JSON 解析失败：{exc}"]
        if card is not None:
            card.setdefault("schema_version", "stage5.method_card.v1")
            card.setdefault("task_id", task_card["task_id"])
            card.setdefault("column", task_card["columns"][0])
            card["created_by"] = "agent1"
            card["created_at"] = datetime.now().isoformat(timespec="seconds")
            problems = validate_method_card(card, task_card, facts_column, rules, schema)
        if not problems:
            return card, attempts
        messages.append({
            "role": "user",
            "content": "上一次输出未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })
    raise ValueError("agent1 连续 {} 次未通过校验：{}".format(max_attempts, "；".join(problems)))


def render_diff(mock_path: Path, ai_cards: list[dict]) -> str:
    """mock 与真实 agent1 的差异表，方便人工对照。"""
    mock_cards = json.loads(mock_path.read_text(encoding="utf-8"))
    mock_by = {card["column"]: card for card in mock_cards}
    lines = [
        "# mock 与真实 agent1 方法卡差异",
        "",
        "| 列 | 字段 | mock | agent1 |",
        "| --- | --- | --- | --- |",
    ]
    for card in ai_cards:
        column = card["column"]
        mock = mock_by.get(column, {})
        for field in ("method_name", "method_family", "k_choice", "expected_e", "row_order_used"):
            lines.append(f"| {column} | {field} | {mock.get(field)} | {card.get(field)} |")
        lines.append(
            f"| {column} | deviations | {len(mock.get('deviations', []))} 条 | {len(card.get('deviations', []))} 条 |"
        )
        lines.append(
            f"| {column} | output_fields | {len(mock.get('output_fields', []))} 个 | {len(card.get('output_fields', []))} 个 |"
        )
    return "\n".join(lines)


def run_agent1(session_dir: Path) -> dict:
    """真实 agent1：读 A1/A2/A4，生成每列一张方法卡，落盘并与 mock 对比。"""
    facts_path = session_dir / "stage5" / "facts.json"
    cards_path = session_dir / "stage5" / "task_cards.json"
    prompt_path = session_dir / "stage5" / "facts.prompt.json"
    for path in (facts_path, cards_path, prompt_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少阶段 5 产物：{path}")

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    task_cards = json.loads(cards_path.read_text(encoding="utf-8"))
    prompt_facts = json.loads(prompt_path.read_text(encoding="utf-8"))
    rules = json.loads(
        (Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json").read_text(encoding="utf-8")
    )
    manifest = load_knowledge()
    knowledge_text, knowledge_chars = assemble_knowledge(manifest)
    schema = load_method_card_schema()
    by_column = {item["column"]: item for item in facts["columns"]}

    cards: list[dict] = []
    raw: dict[str, list[dict]] = {}
    for task_card in task_cards:
        column = task_card["columns"][0]
        facts_column = by_column.get(column)
        if facts_column is None:
            raise ValueError(f"{column}: facts 里找不到对应列")
        projection = _filter_projection(prompt_facts, column)
        card, attempts = call_agent1(
            task_card, facts_column, projection, knowledge_text, rules, schema
        )
        card["data_fingerprint"] = facts["data_fingerprint"]
        cards.append(card)
        raw[column] = attempts

    stage5_dir = session_dir / "stage5"
    json_path = stage5_dir / "method_cards.ai.json"
    md_path = stage5_dir / "method_cards.ai.md"
    raw_path = stage5_dir / "agent1_raw.json"
    json_path.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n\n---\n\n".join(render_method_card(card) for card in cards), encoding="utf-8")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    diff_path = stage5_dir / "method_cards.diff.md"
    mock_path = stage5_dir / "method_cards.mock.json"
    if mock_path.exists():
        diff_path.write_text(render_diff(mock_path, cards), encoding="utf-8")

    return {
        "cards": cards,
        "json": json_path,
        "md": md_path,
        "raw": raw_path,
        "diff": diff_path if diff_path.exists() else None,
        "knowledge_chars": knowledge_chars,
        "knowledge_limit": int(manifest.get("max_chars", 8000)),
    }


def revise_agent1(
    card: dict,
    review: dict,
    task_card: dict,
    facts_column: dict,
    facts_projection: dict,
    knowledge_text: str,
    rules: dict,
    schema: dict,
    max_attempts: int = 2,
) -> tuple[dict, list[dict]]:
    """把 agent3 的预审意见回传给 agent1，让它改一版；最多 1 轮由调用方控制。"""
    messages = build_agent1_messages(task_card, facts_projection, knowledge_text)
    failed = [item for item in review.get("checks", []) if not item.get("passed")]
    blockers = [item for item in failed if item.get("severity") == "blocker"]
    warnings = [item for item in failed if item.get("severity") != "blocker"]

    def lines(items: list[dict]) -> str:
        if not items:
            return "- 无"
        return "\n".join(
            f"- [{item['id']}] {item['name']}：{item['evidence']}；建议：{item['suggestion']}"
            for item in items
        )

    messages.append({
        "role": "user",
        "content": (
            "上一版方法卡未通过 agent3 预审。请按以下意见修改，重新输出完整 JSON 方法卡。\n\n"
            f"【必须修改（blocker）】\n{lines(blockers)}\n\n"
            f"【建议修改（warning）】\n{lines(warnings)}\n\n"
            "要求：保持任务卡的问题不变，不要越界；output_fields 必须保留方法族要求的字段；"
            "只输出完整 JSON，不要只输出 diff。"
        ),
    })

    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        content = llm_client.chat(messages, json_mode=True)
        attempts.append({"attempt": attempt, "content": content})
        try:
            revised = _parse_json(content)
        except Exception as exc:
            revised = None
            problems = [f"JSON 解析失败：{exc}"]
        if revised is not None:
            revised.setdefault("schema_version", "stage5.method_card.v1")
            revised.setdefault("task_id", task_card["task_id"])
            revised.setdefault("column", task_card["columns"][0])
            revised["created_by"] = "agent1_revision"
            revised["created_at"] = datetime.now().isoformat(timespec="seconds")
            problems = validate_method_card(revised, task_card, facts_column, rules, schema)
        if not problems:
            return revised, attempts
        messages.append({
            "role": "user",
            "content": "修正版仍未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })
    raise ValueError("agent1 修订连续 {} 次未通过校验：{}".format(max_attempts, "；".join(problems)))


def load_effective_cards(session_dir: Path) -> tuple[list[dict], str]:
    """优先使用用户确认版；确认版必须与当前方法卡数据指纹一致，否则回退 final。"""
    final_path = session_dir / "stage5" / "method_cards.final.json"
    final_cards = json.loads(final_path.read_text(encoding="utf-8"))
    confirmed_path = session_dir / "stage5" / "method_card.confirmed.json"
    if not confirmed_path.exists():
        return final_cards, "final"
    confirmed = json.loads(confirmed_path.read_text(encoding="utf-8"))
    if not confirmed:
        return final_cards, "final"
    by_column = {item["column"]: item for item in confirmed}
    merged: list[dict] = []
    used = False
    for card in final_cards:
        alt = by_column.get(card["column"])
        if alt and alt.get("data_fingerprint") == card.get("data_fingerprint"):
            merged.append(alt)
            used = True
        else:
            merged.append(card)
    return merged, "confirmed" if used else "final"


def generate_mock_cards(session_dir: Path) -> dict:
    """读取 A1/A2 产物，生成并校验 mock 方法卡，落盘 json + md。"""
    facts_path = session_dir / "stage5" / "facts.json"
    cards_path = session_dir / "stage5" / "task_cards.json"
    if not facts_path.exists():
        raise FileNotFoundError(f"缺少 facts.json：{facts_path}")
    if not cards_path.exists():
        raise FileNotFoundError(f"缺少 task_cards.json：{cards_path}")

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    task_cards = json.loads(cards_path.read_text(encoding="utf-8"))
    rules = json.loads(
        (Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json").read_text(encoding="utf-8")
    )
    by_column = {item["column"]: item for item in facts["columns"]}
    schema = load_method_card_schema()

    cards: list[dict] = []
    problems: list[str] = []
    for task_card in task_cards:
        column = task_card["columns"][0]
        facts_column = by_column.get(column)
        if facts_column is None:
            problems.append(f"{column}: facts 里找不到对应列")
            continue
        card = mock_agent1(task_card, facts_column, rules)
        card_problems = validate_method_card(card, task_card, facts_column, rules, schema)
        if card_problems:
            problems.extend(f"{column}: {item}" for item in card_problems)
            continue
        cards.append(card)

    if problems:
        raise ValueError("方法卡校验未通过：" + "；".join(problems))

    stage5_dir = session_dir / "stage5"
    json_path = stage5_dir / "method_cards.mock.json"
    md_path = stage5_dir / "method_cards.mock.md"
    json_path.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n\n---\n\n".join(render_method_card(card) for card in cards), encoding="utf-8")
    return {"cards": cards, "json": json_path, "md": md_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 mock 方法卡完成（未调用真实模型）")
    print(f"方法卡：{len(result['cards'])} 张")
    for card in result["cards"]:
        print(
            f"- {card['column']}: {card['method_name']}；"
            f"family={card['method_family']}；K={card['k_choice']}；E={card['expected_e']}；"
            f"row_order_used={card['row_order_used']}"
        )
    print(f"JSON：{result['json']}")
    print(f"Markdown：{result['md']}")


def _print_real_summary(result: dict) -> None:
    print("阶段 5 真实 agent1 方法卡完成")
    print(
        f"知识注入：{result['knowledge_chars']} 字符 / 上限 {result['knowledge_limit']}；"
        f"方法卡 {len(result['cards'])} 张"
    )
    for card in result["cards"]:
        print(
            f"- {card['column']}: {card['method_name']}；"
            f"family={card['method_family']}；K={card['k_choice']}；E={card['expected_e']}；"
            f"row_order_used={card['row_order_used']}；"
            f"输出字段 {len(card['output_fields'])} 个；偏离 {len(card['deviations'])} 条"
        )
    print(f"JSON：{result['json']}")
    print(f"Markdown：{result['md']}")
    print(f"原始返回：{result['raw']}")
    if result.get("diff"):
        print(f"与 mock 对比：{result['diff']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 5 A6/A7：agent1 方法卡（mock 或真实模型）")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/facts.json 与 task_cards.json")
    parser.add_argument("--real", action="store_true", help="调用真实模型生成 agent1 方法卡")
    args = parser.parse_args()
    if args.real:
        result = run_agent1(Path(args.session_dir))
        _print_real_summary(result)
    else:
        result = generate_mock_cards(Path(args.session_dir))
        _print_summary(result)


if __name__ == "__main__":
    main()
