# -*- coding: utf-8 -*-
"""阶段 5 · E24–E27：agent4 解释与结论。

输入：方法卡 + 方法卡审查 + 脚本审查 + 执行结果 + 不变量测试结果。
输出：四段解释（做了什么 / 为什么 / 结果如何 / 局限），结论由程序先定，
       模型只能使用给定数字；数字不在白名单就重试，仍失败则用程序模板。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from . import llm_client
from . import stage5_agents as agents
from .stage5_agent2 import script_slug

RULES_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json"
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"缺少文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_numbers(obj) -> set[float]:
    numbers: set[float] = set()
    if isinstance(obj, bool):
        return numbers
    if isinstance(obj, (int, float)):
        numbers.add(float(obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            numbers |= _flatten_numbers(value)
    elif isinstance(obj, list):
        for value in obj:
            numbers |= _flatten_numbers(value)
    return numbers


def _extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for token in NUMBER_PATTERN.findall(text):
        try:
            values.append(float(token.replace(",", "")))
        except ValueError:
            continue
    return values


def _number_allowed(value: float, allowed: set[float]) -> bool:
    return any(math.isclose(value, item, rel_tol=0.01, abs_tol=0.005) for item in allowed)


def _unknown_numbers(text: str, allowed: set[float]) -> list[float]:
    return [value for value in _extract_numbers(text) if not _number_allowed(value, allowed)]


def _main_test(result: dict) -> dict | None:
    tests = result.get("tests") or []
    for test in tests:
        name = str(test.get("name", "")).lower()
        if "max_abs_z" in name or "perm" in name:
            return test
    return tests[0] if tests else None


def program_conclusion(result: dict, method_card: dict, invariant: dict, rules: dict) -> dict:
    """程序先定结论：显著/不显著两句 + 效应量 caveat；模型不能改。"""
    alpha = float(rules["invariants"]["alpha"])
    if not result.get("ok"):
        error = result.get("error") or {}
        return {
            "available": False,
            "significant": None,
            "p_value": None,
            "conclusion": f"本次检验不可用：{error.get('type', 'unknown')} {error.get('message', '')}".strip(),
            "caveat": "",
        }
    if invariant.get("overall_pass") is False:
        return {
            "available": False,
            "significant": None,
            "p_value": None,
            "conclusion": "本次脚本未通过任务级不变量测试，结果暂不可用。",
            "caveat": "",
        }

    test = _main_test(result)
    p_value = test.get("p_value") if test else None
    if p_value is None:
        return {
            "available": False,
            "significant": None,
            "p_value": None,
            "conclusion": "本次检验不可用：主判 p 值缺失。",
            "caveat": "",
        }

    significant = float(p_value) < alpha
    conclusion = (
        "可排除行序/批次效应，也就排除了逐格随机丢失。"
        if significant
        else "未发现行序效应，但 MCAR 仍可能被别的变量推翻。"
    )
    if result.get("method_family") == "chi_square_fallback":
        conclusion = "本次检验使用卡方回退（agent2 脚本未通过审查或执行失败）。" + conclusion
    effect = result.get("effect_summary") or {}
    chi2_df = effect.get("chi2_over_df", result.get("chi2_over_df"))
    ks_d = effect.get("ks_d", result.get("ks_d"))
    cohens_w = effect.get("cohens_w")
    tiny = (
        significant
        and (
            (chi2_df is not None and float(chi2_df) < 1.2)
            or (ks_d is not None and float(ks_d) < 0.02)
            or (cohens_w is not None and float(cohens_w) < 0.1)
        )
    )
    caveat = ""
    if tiny:
        parts = []
        if chi2_df is not None:
            parts.append(f"χ²/df={float(chi2_df):.4g}")
        if ks_d is not None:
            parts.append(f"KS D={float(ks_d):.4g}")
        if cohens_w is not None:
            parts.append(f"Cohen's w={float(cohens_w):.4g}")
        caveat = (
            "但效应量微小（" + "，".join(parts) + "），业务上可忽略；"
            "本次显著主要由局部箱波动驱动，建议回查 hot_range 附近的原始记录。"
        )
    return {
        "available": True,
        "significant": significant,
        "p_value": float(p_value),
        "conclusion": conclusion,
        "caveat": caveat,
    }


def _trim_result(result: dict) -> dict:
    """去掉 bin_table/edges，避免 prompt 过长。"""
    return {key: value for key, value in result.items() if key not in ("bin_table", "edges")}


def _review_digest(review: dict) -> dict:
    return {
        "passed": review.get("passed"),
        "blocking_issues": review.get("blocking_issues", []),
        "checks": [
            {"id": item.get("id"), "passed": item.get("passed"), "evidence": item.get("evidence")}
            for item in review.get("checks", [])
        ],
    }


def build_agent4_messages(
    method_card: dict,
    method_review: dict,
    script_review: dict,
    result: dict,
    invariant: dict,
    conclusion: dict,
) -> list[dict]:
    system = """你是风控 EDA 的阶段 5「报告解释员」（agent4）。你根据方法卡、审查依据、执行结果和不变量测试结果，写一段面向用户的解释。

硬性要求：
1. 四段固定结构：## 做了什么、## 为什么、## 结果如何、## 局限。
2. 只使用给定数字，不得编造；不得改写“程序结论”和 caveat。
3. 不判断 MCAR/MAR/MNAR，不判断列间层/目标层，不决定填充/删除。
4. 结论必须原样包含“程序结论”这一句；如果 caveat 非空，必须原样带上。
5. 中文，简洁，400 字以内；不要输出代码块。"""

    user = f"""【方法卡】
{json.dumps(method_card, ensure_ascii=False, indent=2)}

【方法卡审查摘要】
{json.dumps(_review_digest(method_review), ensure_ascii=False, indent=2)}

【脚本审查摘要】
{json.dumps(_review_digest(script_review), ensure_ascii=False, indent=2)}

【执行结果】
{json.dumps(_trim_result(result), ensure_ascii=False, indent=2)}

【不变量测试】
{json.dumps(invariant, ensure_ascii=False, indent=2)}

【程序结论】
结论：{conclusion['conclusion']}
Caveat：{conclusion['caveat'] or '无'}

请输出四段 Markdown。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _allowed_numbers(
    method_card: dict,
    method_review: dict,
    script_review: dict,
    result: dict,
    invariant: dict,
    conclusion: dict,
) -> set[float]:
    allowed: set[float] = set()
    for obj in (method_card, method_review, script_review, result, invariant, conclusion):
        allowed |= _flatten_numbers(obj)
    allowed |= {0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 0.05, 0.25, 0.8, 0.1, 0.02, 1.2}
    return allowed


def fallback_explanation(
    method_card: dict,
    result: dict,
    invariant: dict,
    conclusion: dict,
) -> str:
    """程序模板：模型不可用或数字核对失败时使用。"""
    column = method_card["column"]
    test = _main_test(result) or {}
    lines = [
        f"## 做了什么",
        "",
        f"对列 `{column}` 的 {result.get('m', '?')} 个原生缺失位置做位置层筛查；"
        f"K={result.get('k', '?')}，E={result.get('e', '?')}。",
        "",
        "## 为什么",
        "",
        f"该列 m={result.get('m', '?')}、缺失率={result.get('m', 0) and result.get('n', 1) and float(result.get('m', 0)) / float(result.get('n', 1)):.4f}，"
        "属于 dense 档；位置层检验用来判断缺失是否与行序独立。",
        "",
        "## 结果如何",
        "",
        f"主判：{test.get('name', '无')} 统计量={test.get('statistic', '无')}，p 值={test.get('p_value', '无')}。",
        f"程序结论：{conclusion['conclusion']}",
    ]
    if conclusion.get("caveat"):
        lines.append(conclusion["caveat"])
    if invariant:
        lines.extend([
            "",
            f"任务级不变量测试：{'通过' if invariant.get('overall_pass') else '未通过'}；"
            f"均匀显著率={invariant.get('uniform_significant_rate')}，"
            f"成段显著率={invariant.get('block_significant_rate')}。",
        ])
    lines.extend([
        "",
        "## 局限",
        "",
        "位置层只能排除行序/批次效应，不能定性 MCAR/MAR/MNAR；行序语义为 unknown 时游程不参与结论。",
    ])
    return "\n".join(lines)


def call_agent4(
    method_card: dict,
    method_review: dict,
    script_review: dict,
    result: dict,
    invariant: dict,
    conclusion: dict,
    max_attempts: int = 2,
) -> tuple[str, list[dict], str]:
    allowed = _allowed_numbers(method_card, method_review, script_review, result, invariant, conclusion)
    messages = build_agent4_messages(method_card, method_review, script_review, result, invariant, conclusion)
    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        try:
            text = llm_client.chat(messages, json_mode=False).strip()
        except Exception:
            break
        attempts.append({"attempt": attempt, "content": text})
        problems = []
        for heading in ("## 做了什么", "## 为什么", "## 结果如何", "## 局限"):
            if heading not in text:
                problems.append(f"缺少段落：{heading}")
        if conclusion["conclusion"] not in text:
            problems.append("没有原样包含程序结论")
        if conclusion.get("caveat") and conclusion["caveat"] not in text:
            problems.append("没有原样包含 caveat")
        unknown = _unknown_numbers(text, allowed)
        if unknown:
            problems.append("数字不在白名单：" + "、".join(f"{value:g}" for value in unknown[:10]))
        if not problems:
            return text, attempts, "agent4"
        messages.append({
            "role": "user",
            "content": "上一次输出未通过核对：\n- " + "\n- ".join(problems) + "\n请修正后重新输出四段 Markdown。",
        })
    return fallback_explanation(method_card, result, invariant, conclusion), attempts, "program_fallback"


def _polish_text(column: str, text: str) -> str:
    text = text.replace("程序结论：结论：", "程序结论：")
    text = text.replace("程序结论：", "**结论**：")
    text = text.replace("\nCaveat：无", "")
    text = text.replace("\nCaveat：", "\n**补充说明**：")
    return f"# 阶段 5 · {column}\n\n{text}"


def run_agent4(session_dir: Path) -> dict:
    stage5 = session_dir / "stage5"
    cards, _ = agents.load_effective_cards(session_dir)
    method_reviews = _load_json(stage5 / "reviews.final.json")
    script_reviews = _load_json(stage5 / "script_reviews.final.json")
    scripts = _load_json(stage5 / "scripts.ai.json")
    rules = _load_json(RULES_PATH)
    invariants = _load_json(stage5 / "invariants" / "report.json")

    method_by = {item["column"]: item for item in method_reviews}
    script_by = {item["column"]: item for item in script_reviews}
    invariant_by = {item["column"]: item for item in invariants.get("columns", [])}
    script_by_column = {item["column"]: item for item in scripts}

    explanations: list[dict] = []
    raw: dict[str, list[dict]] = {}
    combined: list[str] = []
    exp_dir = stage5 / "explanations"
    exp_dir.mkdir(parents=True, exist_ok=True)

    for card in cards:
        column = card["column"]
        script_item = script_by_column.get(column)
        if script_item is None:
            raise ValueError(f"{column}: 缺少脚本记录")
        result_path = stage5 / "results" / f"{script_item.get('slug') or script_slug(column)}.json"
        result = _load_json(result_path)
        invariant = invariant_by.get(column, {"overall_pass": None})
        conclusion = program_conclusion(result, card, invariant, rules)

        if not conclusion["available"]:
            text = fallback_explanation(card, result, invariant, conclusion)
            attempts: list[dict] = []
            source = "program_fallback"
        else:
            text, attempts, source = call_agent4(
                card,
                method_by.get(column, {}),
                script_by.get(column, {}),
                result,
                invariant,
                conclusion,
            )
        raw[column] = attempts
        text = _polish_text(column, text)
        md_path = exp_dir / f"{script_item.get('slug') or script_slug(column)}.md"
        md_path.write_text(text, encoding="utf-8")
        combined.append(text)
        explanations.append({
            "column": column,
            "significant": conclusion["significant"],
            "p_value": conclusion["p_value"],
            "conclusion": conclusion["conclusion"],
            "caveat": conclusion["caveat"],
            "source": source,
            "invariants_pass": invariant.get("overall_pass"),
            "path": str(md_path),
        })

    json_path = stage5 / "explanation.json"
    md_path = stage5 / "explanation.md"
    raw_path = stage5 / "agent4_raw.json"
    if not cards:
        combined.append("没有需要解释的列（m<10 或全缺失）。")
    json_path.write_text(json.dumps(explanations, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n\n---\n\n".join(combined), encoding="utf-8")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"explanations": explanations, "json": json_path, "md": md_path, "raw": raw_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 agent4 解释完成")
    for item in result["explanations"]:
        print(
            f"- {item['column']}: {item['source']}；显著={item['significant']}；"
            f"p={item['p_value']}；不变量={item['invariants_pass']}"
        )
        print(f"    结论：{item['conclusion']}")
    print(f"合并解释：{result['md']}")
    print(f"结构化摘要：{result['json']}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 E24–E27：agent4 解释")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/results 与 invariants/report.json")
    args = parser.parse_args()
    result = run_agent4(Path(args.session_dir))
    _print_summary(result)


if __name__ == "__main__":
    main()
