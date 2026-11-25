# -*- coding: utf-8 -*-
"""阶段 5 · C13–C15：agent3 方法卡预审。

审查分两层：
1. 程序预检：p 定义、Var、df、K/E、行序、输出字段、结论措辞等硬规则；
2. agent3 语义审查：按 `knowledge/阶段5审查清单.json` 逐条给结论。
程序预检的 blocker 会强制并入最终审查，模型漏掉也会被保留。
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator

from . import llm_client

CHECKLIST_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5审查清单.json"
REVIEW_SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_review.schema.json"

REVIEW_FIELDS = (
    "schema_version",
    "task_id",
    "column",
    "passed",
    "checks",
    "blocking_issues",
    "suggestions",
    "reviewed_by",
    "created_at",
)
CHECK_FIELDS = ("id", "name", "passed", "severity", "evidence", "suggestion")


def load_checklist(path: Path = CHECKLIST_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少审查清单：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_review_schema(path: Path = REVIEW_SCHEMA_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少审查 schema：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _check(
    check_id: str,
    name: str,
    passed: bool,
    severity: str,
    evidence: str,
    suggestion: str,
) -> dict:
    return {
        "id": check_id,
        "name": name,
        "passed": bool(passed),
        "severity": severity,
        "evidence": evidence,
        "suggestion": suggestion,
    }


def _find_forbidden_phrase(text: str) -> str | None:
    """找没有被“不得/禁止/不能/不要/不写”否定的禁用措辞。"""
    phrases = ("证明是 MCAR", "确认是 MNAR", "证明 MCAR", "确认 MNAR")
    negations = ("不得", "禁止", "不能", "不要", "不写")
    for phrase in phrases:
        start = 0
        while True:
            index = text.find(phrase, start)
            if index == -1:
                break
            prefix = text[max(0, index - 6):index]
            if not any(negation in prefix for negation in negations):
                return phrase
            start = index + len(phrase)
    return None


def deterministic_review(card: dict, task_card: dict, facts_column: dict, rules: dict) -> list[dict]:
    """程序预检：只查能确定性判断的硬规则，不代替 agent3 的语义判断。"""
    checks: list[dict] = []
    m = int(facts_column["m"])
    n = int(facts_column["n"])
    sparsity = facts_column.get("sparsity_hint")
    family = card.get("method_family")
    math_text = str(card.get("math_form", ""))
    math_norm = math_text.replace("−", "-").replace("–", "-").replace(" ", "")

    # S1 方法族与稀疏档
    family_ok = not (
        (family == "dense_four_tests" and sparsity != "dense")
        or (family == "sparse_permutation" and sparsity != "sparse")
    )
    checks.append(_check(
        "S1", "规格一致性", family_ok, "blocker",
        f"method_family={family}，sparsity_hint={sparsity}",
        "dense 列用 dense_four_tests，sparse 列用 sparse_permutation；其他方法必须写偏离说明。",
    ))

    # F1 K/E
    k = card.get("k_choice")
    e = card.get("expected_e")
    min_expected = int(facts_column["k_constraint"]["min_expected"])
    k_cap = int(facts_column["k_constraint"]["k_cap"])
    k_max = int(facts_column["k_constraint"]["k_max_by_E"])
    if sparsity == "dense":
        k_ok = (
            isinstance(k, int)
            and 1 <= k <= min(k_cap, k_max)
            and e is not None
            and float(e) >= min_expected
            and abs(float(e) - m / k) <= 1e-3
        )
        evidence = f"K={k}，E={e}；约束 K≤{min(k_cap, k_max)}，E≥{min_expected}"
    elif sparsity == "sparse":
        if k is None and e is None:
            k_ok = True
            evidence = "稀疏列选择不分箱（K=null, E=null）"
        else:
            k_ok = (
                isinstance(k, int)
                and 1 <= k <= min(k_cap, k_max)
                and e is not None
                and float(e) >= min_expected
                and abs(float(e) - m / k) <= 1e-3
            )
            evidence = f"稀疏列选择分箱：K={k}，E={e}；约束 K≤{min(k_cap, k_max)}，E≥{min_expected}"
    else:
        k_ok = False
        evidence = f"未知稀疏档：{sparsity}"
    checks.append(_check(
        "F1", "K/E 与箱数", k_ok, "blocker", evidence,
        "按本列 m 单独定 K；dense 必须满足 K≤min(k_cap,m//min_expected) 且 E≥min_expected。",
    ))

    # F2 p / Var / df：只对使用卡方的方法检查；稀疏分支不适用
    uses_chi = family == "dense_four_tests" or "卡方" in math_text or "chi" in math_text.lower()
    if uses_chi:
        p_wrong = bool(re.search(r"p=1/K", math_norm, re.I))
        p_ok = bool(re.search(r"p=m/n", math_norm, re.I))
        var_ok = "var" in math_norm.lower() and "(1-p)" in math_norm
        df_ok = "K-1" in math_norm
        f2_ok = (not p_wrong) and p_ok and var_ok and df_ok
        f2_evidence = []
        if p_wrong:
            f2_evidence.append(
                f"math_form 写了 p=1/K；位置层 p 应为 m/n = {m}/{n} = {facts_column['missing_rate']}"
            )
        elif not p_ok:
            f2_evidence.append("math_form 没有明确 p=m/n")
        if not var_ok:
            f2_evidence.append("没有明确卡方方差 Var=E(1-p)")
        if not df_ok:
            f2_evidence.append("没有明确 df=K-1")
    else:
        f2_ok = True
        f2_evidence = ["不涉及卡方，p/Var/df 不适用"]
    checks.append(_check(
        "F2", "p 与方差定义", f2_ok, "blocker",
        "；".join(f2_evidence) or f"p=m/n={facts_column['missing_rate']}，Var=E(1-p)，df=K-1",
        "把 p 定义为缺失率 m/n，卡方方差用 E(1-p)，自由度用 K-1。",
    ))

    # F3 置换 p 值
    mentions_perm = "置换" in math_text
    plus_one = "+1" in math_norm or "+ 1" in math_text
    f3_ok = (not mentions_perm) or plus_one
    checks.append(_check(
        "F3", "置换 p 值", f3_ok, "blocker",
        "math_form 提到置换，但没有写 +1 修正" if not f3_ok else "置换 p 值含 +1 修正或未使用置换",
        "置换 p 值写成 (#(sim≥obs)+1)/(B+1)，并复用同一套箱边界。",
    ))

    # A1 假设自检
    tier_ok = (
        (sparsity == "dense" and m >= 30)
        or (sparsity == "sparse" and 10 <= m < 30)
    )
    checks.append(_check(
        "A1", "假设自检", tier_ok, "blocker",
        f"m={m}，sparsity_hint={sparsity}；dense 要求 m≥30，sparse 要求 10≤m<30",
        "按 m 选择树 A / 树 C；只统计原生缺失，不把 0/-1/96/98 当缺失。",
    ))

    # R1 行序语义
    row_order = str(task_card.get("row_order_semantics", {}).get("value", "unknown"))
    r1_ok = not (row_order in ("unknown", "random") and card.get("row_order_used"))
    checks.append(_check(
        "R1", "行序语义", r1_ok, "blocker",
        f"row_order_semantics={row_order}，row_order_used={card.get('row_order_used')}",
        "unknown/random 时 row_order_used 必须 false，游程不进入结论。",
    ))

    # O1 输出字段
    names = {
        str(field.get("name"))
        for field in card.get("output_fields", [])
        if isinstance(field, dict)
    }
    if family == "dense_four_tests":
        required = {"p_perm", "p_chi", "ks_d", "n", "m", "k", "e"}
    elif family == "sparse_permutation":
        required = {"p_perm", "longest_block", "n", "m"}
    else:
        required = set()
    missing = required - names
    checks.append(_check(
        "O1", "输出字段", not missing, "blocker",
        "缺少：" + "、".join(sorted(missing)) if missing else "方法族要求的输出字段齐全",
        "补齐 p 值、统计量和样本口径字段；conclusion 由 agent4 生成，不进脚本输出。",
    ))

    # C1 结论模板：方法卡不输出 conclusion，只在 explanation_points 里给 agent4 两句模板
    explanation_text = " ".join(str(item) for item in card.get("explanation_points", []))
    forbidden = _find_forbidden_phrase(explanation_text)
    has_sig = "可排除" in explanation_text
    has_nosig = "未发现" in explanation_text
    c1_ok = (forbidden is None) and has_sig and has_nosig
    if forbidden:
        c1_evidence = "发现禁用措辞：" + forbidden
    elif not (has_sig and has_nosig):
        c1_evidence = "explanation_points 缺少“可排除/未发现”两句模板"
    else:
        c1_evidence = "explanation_points 含两句结论模板"
    checks.append(_check(
        "C1", "结论措辞", c1_ok, "blocker",
        c1_evidence,
        "在 explanation_points 里写两句模板：显著→可排除行序/批次效应；不显著→未发现行序效应；禁止写证明/确认。",
    ))

    # K1 引用与偏离
    refs_ok = bool(card.get("knowledge_refs"))
    deviation_ok = family != "other" or bool(card.get("deviations"))
    checks.append(_check(
        "K1", "引用与偏离", refs_ok and deviation_ok, "warning",
        f"knowledge_refs={len(card.get('knowledge_refs', []))} 条，deviations={len(card.get('deviations', []))} 条",
        "至少引用一条知识；method_family=other 时必须写偏离说明。",
    ))

    # B1 边界防御
    script_text = " ".join(str(item) for item in card.get("script_requirements", []))
    seed_ok = "随机种子" in script_text or "seed" in script_text
    error_ok = "异常" in script_text or "error" in script_text
    b1_ok = seed_ok and error_ok
    if not seed_ok and not error_ok:
        b1_evidence = "脚本要求缺少随机种子与异常处理"
    elif not seed_ok:
        b1_evidence = "脚本要求缺少随机种子"
    elif not error_ok:
        b1_evidence = "脚本要求缺少异常处理"
    else:
        b1_evidence = "脚本要求已写随机种子与异常处理"
    checks.append(_check(
        "B1", "边界防御", b1_ok, "warning",
        b1_evidence,
        "补上随机种子、异常输出和 m=0/全缺失/单箱等边界。",
    ))

    return checks


def build_agent3_messages(
    card: dict,
    task_card: dict,
    facts_column: dict,
    checklist: dict,
    deterministic_checks: list[dict],
) -> list[dict]:
    system = """你是风控 EDA 的阶段 5「方法卡审查员」（agent3）。你不生成方法，只审查 agent1 的方法卡能否安全交给 agent2 写脚本。

硬性要求：
1. 逐条检查审查清单，不能只看总体感觉；checks 必须覆盖清单里的每一个 id。
2. 只输出 JSON 审查结果，不要 markdown、不要解释文字。
3. 任何 blocker 不通过，passed 必须 false，并写进 blocking_issues。
4. 程序预检已经发现的问题必须原样纳入 checks，不得忽略或改成通过。
5. 证据必须引用方法卡里的原文或数据事实，不能空泛。
6. 不修改方法卡，只给审查结论和修改建议。"""

    checklist_text = "\n".join(
        f"- [{item['id']}] {item['name']}（{item['severity']}）：{item['check']}"
        for item in checklist["items"]
    )
    deterministic_text = "\n".join(
        f"- [{item['id']}] {'通过' if item['passed'] else '不通过'}：{item['evidence']}"
        for item in deterministic_checks
    )

    user = f"""【审查清单】
{checklist_text}

【程序预检发现】（必须原样纳入 checks）
{deterministic_text}

【任务卡】
{task_card['task_text']}

【数据事实】
{json.dumps(facts_column, ensure_ascii=False, indent=2)}

【待审方法卡】
{json.dumps(card, ensure_ascii=False, indent=2)}

【输出格式】
输出一个 JSON 对象：
- schema_version: 固定 "stage5.review.v1"
- task_id: 方法卡的 task_id
- column: 列名
- passed: 是否通过；任何 blocker 不通过都必须 false
- checks: 数组，每项 {{id, name, passed, severity, evidence, suggestion}}，必须覆盖清单全部 id
- blocking_issues: 字符串数组；passed=false 时至少一条
- suggestions: 字符串数组
- reviewed_by: "agent3"
- created_at: ISO 时间字符串

只输出 JSON。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _parse_json(content: str) -> dict:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def _sanitize_review(review: dict, task_card: dict) -> dict:
    cleaned = {key: review.get(key) for key in REVIEW_FIELDS}
    cleaned["checks"] = [
        {key: item.get(key) for key in CHECK_FIELDS}
        for item in review.get("checks", [])
        if isinstance(item, dict)
    ]
    cleaned.setdefault("schema_version", "stage5.review.v1")
    cleaned.setdefault("task_id", task_card.get("task_id"))
    cleaned.setdefault("column", task_card.get("columns", [""])[0])
    cleaned.setdefault("passed", False)
    cleaned.setdefault("blocking_issues", [])
    cleaned.setdefault("suggestions", [])
    cleaned["reviewed_by"] = "agent3"
    cleaned["created_at"] = datetime.now().isoformat(timespec="seconds")
    return cleaned


def _merge_deterministic(review: dict, deterministic_checks: list[dict]) -> dict:
    by_id = {item.get("id"): item for item in review.get("checks", []) if item.get("id")}
    for item in deterministic_checks:
        existing = by_id.get(item["id"])
        if existing is None:
            review["checks"].append(item)
            by_id[item["id"]] = item
        elif item["severity"] == "blocker" and not item["passed"]:
            # 程序预检的 blocker 优先，避免模型漏判
            existing.update(item)

    blockers = [
        f"{item['id']} {item['name']}：{item['evidence']}"
        for item in review["checks"]
        if item.get("severity") == "blocker" and not item.get("passed")
    ]
    review["passed"] = not blockers
    review["blocking_issues"] = blockers
    suggestions = list(review.get("suggestions") or [])
    for item in review["checks"]:
        if not item.get("passed") and item.get("suggestion") and item["suggestion"] not in suggestions:
            suggestions.append(item["suggestion"])
    review["suggestions"] = suggestions
    return review


def validate_review(review: dict, checklist: dict, schema: dict) -> list[str]:
    problems = [
        f"{'/'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in sorted(Draft202012Validator(schema).iter_errors(review), key=lambda error: list(error.path))
    ]
    if problems:
        return problems

    expected_ids = {item["id"] for item in checklist["items"]}
    actual_ids = {item.get("id") for item in review.get("checks", [])}
    missing = expected_ids - actual_ids
    if missing:
        problems.append("审查清单未覆盖：" + "、".join(sorted(missing)))

    blockers = [
        item for item in review.get("checks", [])
        if item.get("severity") == "blocker" and not item.get("passed")
    ]
    if blockers and review.get("passed"):
        problems.append("存在 blocker 不通过，但 passed=true")
    if blockers and not review.get("blocking_issues"):
        problems.append("存在 blocker 不通过，但 blocking_issues 为空")
    if not blockers and not review.get("passed"):
        problems.append("没有 blocker 不通过，但 passed=false")
    return problems


def call_agent3(
    card: dict,
    task_card: dict,
    facts_column: dict,
    checklist: dict,
    schema: dict,
    max_attempts: int = 2,
) -> tuple[dict, list[dict]]:
    deterministic = deterministic_review(card, task_card, facts_column, {})
    messages = build_agent3_messages(card, task_card, facts_column, checklist, deterministic)
    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        content = llm_client.chat(messages, json_mode=True)
        attempts.append({"attempt": attempt, "content": content})
        try:
            review = _sanitize_review(_parse_json(content), task_card)
        except Exception as exc:
            review = None
            problems = [f"JSON 解析失败：{exc}"]
        if review is not None:
            review = _merge_deterministic(review, deterministic)
            problems = validate_review(review, checklist, schema)
        if not problems:
            return review, attempts
        messages.append({
            "role": "user",
            "content": "上一次审查输出未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })

    # 模型不可用或连续不合规：退化为程序预检结果，不让流程卡死
    fallback = {
        "schema_version": "stage5.review.v1",
        "task_id": task_card["task_id"],
        "column": task_card["columns"][0],
        "passed": False,
        "checks": deterministic,
        "blocking_issues": [],
        "suggestions": [],
        "reviewed_by": "program_only（agent3 不可用）",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    fallback = _merge_deterministic(fallback, deterministic)
    return fallback, attempts


def render_review(review: dict) -> str:
    lines = [
        f"### 审查结果 · {review['column']}",
        "",
        f"- **结论**：{'通过' if review['passed'] else '不通过'}",
        f"- **审查人**：{review['reviewed_by']}",
        "",
        "**阻断问题**",
        "",
        *([f"- {item}" for item in review["blocking_issues"]] or ["- 无"]),
        "",
        "**逐条检查**",
        "",
    ]
    for item in review["checks"]:
        mark = "通过" if item["passed"] else "不通过"
        lines.append(
            f"- [{item['id']}] {item['name']}（{item['severity']}）：{mark}；"
            f"{item['evidence']}；建议：{item['suggestion']}"
        )
    lines.extend(["", "**修改建议**", ""])
    lines.extend([f"- {item}" for item in review["suggestions"]] or ["- 无"])
    return "\n".join(lines)


def run_agent3(session_dir: Path) -> dict:
    facts_path = session_dir / "stage5" / "facts.json"
    cards_path = session_dir / "stage5" / "method_cards.ai.json"
    task_path = session_dir / "stage5" / "task_cards.json"
    for path in (facts_path, cards_path, task_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少阶段 5 产物：{path}")

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    task_cards = json.loads(task_path.read_text(encoding="utf-8"))
    checklist = load_checklist()
    schema = load_review_schema()
    by_column = {item["column"]: item for item in facts["columns"]}
    task_by_column = {item["columns"][0]: item for item in task_cards}

    reviews: list[dict] = []
    raw: dict[str, list[dict]] = {}
    for card in cards:
        column = card["column"]
        task_card = task_by_column.get(column)
        facts_column = by_column.get(column)
        if task_card is None or facts_column is None:
            raise ValueError(f"{column}: 缺少任务卡或数据事实")
        review, attempts = call_agent3(card, task_card, facts_column, checklist, schema)
        reviews.append(review)
        raw[column] = attempts

    stage5_dir = session_dir / "stage5"
    json_path = stage5_dir / "reviews.ai.json"
    md_path = stage5_dir / "reviews.ai.md"
    raw_path = stage5_dir / "agent3_raw.json"
    json_path.write_text(json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n\n---\n\n".join(render_review(item) for item in reviews), encoding="utf-8")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"reviews": reviews, "json": json_path, "md": md_path, "raw": raw_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 agent3 方法卡预审完成")
    for review in result["reviews"]:
        print(
            f"- {review['column']}：{'通过' if review['passed'] else '不通过'}；"
            f"阻断 {len(review['blocking_issues'])} 条；审查人 {review['reviewed_by']}"
        )
        for issue in review["blocking_issues"]:
            print("    - " + issue)
    print(f"JSON：{result['json']}")
    print(f"Markdown：{result['md']}")
    print(f"原始返回：{result['raw']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 5 C13–C15：agent3 方法卡预审")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/method_cards.ai.json")
    args = parser.parse_args()
    result = run_agent3(Path(args.session_dir))
    _print_summary(result)


if __name__ == "__main__":
    main()
