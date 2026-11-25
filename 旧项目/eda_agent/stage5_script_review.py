# -*- coding: utf-8 -*-
"""阶段 5 · C13–C16 的脚本审查：agent3 审 agent2 生成的脚本。

复用 `stage5_review` 的审查结果 schema 与合并工具；脚本审查有独立清单。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from . import llm_client
from . import stage5_agent2 as agent2
from .stage5_review import (
    _merge_deterministic,
    _parse_json,
    _sanitize_review,
    load_review_schema,
    render_review,
    validate_review,
)

SCRIPT_CHECKLIST_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5脚本审查清单.json"
INPUT_SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_script_input.schema.json"
RESULT_SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_result.schema.json"


def load_script_checklist(path: Path = SCRIPT_CHECKLIST_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少脚本审查清单：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _check(check_id: str, name: str, passed: bool, severity: str, evidence: str, suggestion: str) -> dict:
    return {
        "id": check_id,
        "name": name,
        "passed": bool(passed),
        "severity": severity,
        "evidence": evidence,
        "suggestion": suggestion,
    }


def deterministic_script_review(code: str, method_card: dict, facts_column: dict) -> list[dict]:
    """程序预检：语法、import 白名单、输入输出契约、明显公式错误、边界标记。"""
    problems = agent2.static_validate_script(code, method_card)
    checks: list[dict] = []

    family = str(method_card.get("method_family", ""))
    checks.append(_check(
        "SC1", "规格一致性", True, "warning",
        "method_family 不要求代码字面量；检验组合、K、输出字段由 agent3 语义判断",
        "脚本实现方法卡的检验组合、K、输出字段即可。",
    ))

    input_ok = not any(("STAGE5_INPUT" in item) or ("output_path" in item) for item in problems)
    checks.append(_check(
        "SC2", "输入契约", input_ok, "blocker",
        "STAGE5_INPUT / output_path 缺失" if not input_ok else "从 STAGE5_INPUT 读取输入并写 output_path",
        "只从 STAGE5_INPUT 读取输入；不得硬编码列名或路径。",
    ))

    output_ok = not any(
        ("JSON 输出" in item) or ("输出 schema_version" in item) or ("error 字段" in item)
        for item in problems
    )
    checks.append(_check(
        "SC3", "输出契约", output_ok, "blocker",
        "缺少 JSON/schema/error" if not output_ok else "JSON 输出与 schema_version 标记齐全",
        "只写一个 stage5.result.v1 JSON 到 output_path。",
    ))

    p_wrong = bool(re.search(r"p\s*=\s*1\s*/\s*K", code, re.IGNORECASE))
    has_p = bool(re.search(r"(?:p\w*)\s*=\s*.*\bm\b.*/.*\bn\b", code, re.IGNORECASE))
    has_var = bool(re.search(r"1(?:\.0)?\s*-\s*p", code, re.IGNORECASE))
    has_df = bool(re.search(r"df\s*=\s*.*\bk\b\s*-\s*1", code, re.IGNORECASE))
    has_plus = bool(re.search(r"\+\s*1", code))
    markers_ok = has_p and has_var and has_df and has_plus
    sc4_ok = not p_wrong
    checks.append(_check(
        "SC4", "公式正确性", sc4_ok, "blocker" if p_wrong else "warning",
        "脚本出现 p=1/K" if p_wrong else (
            "未发现 p=1/K；公式标记由 agent3 复核" if not markers_ok else "p=m/n、1-p、K-1、+1 标记齐全"
        ),
        "p=m/n；Var=E(1-p)；df=K-1；置换 p=(#(sim>=obs)+1)/(B+1)。",
    ))

    has_m0 = bool(re.search(r"m\s*(==|<=|<)\s*0", code)) or "m == 0" in code
    has_k0 = bool(re.search(r"\bk\w*\s*<=\s*0", code, re.IGNORECASE))
    has_error = "error" in code
    has_exit = ("sys.exit" in code) or ("exit(" in code) or ("SystemExit" in code)
    sc5_ok = has_m0 and has_error and has_exit
    checks.append(_check(
        "SC5", "边界防御", sc5_ok, "blocker" if not has_error or not has_exit else "warning",
        f"m=0 处理={has_m0}，K<=0 处理={has_k0}，error={has_error}，非零退出={has_exit}",
        "补 m=0/全缺失/单箱/K<=0/除零；异常写 error JSON 并非零退出。",
    ))

    security_problems = [
        item for item in problems
        if any(key in item for key in ("禁止 import", "不在 import 白名单", "禁止调用", "禁止写回"))
    ]
    checks.append(_check(
        "SC6", "安全与可复现", not security_problems, "blocker",
        "；".join(security_problems) if security_problems else "import 白名单与安全调用通过",
        "只允许白名单 import；禁止网络、subprocess、eval/exec、写回数据。",
    ))

    return checks


def build_script_review_messages(
    method_card: dict,
    code: str,
    facts_column: dict,
    checklist: dict,
    deterministic_checks: list[dict],
    input_schema: dict,
    result_schema: dict,
) -> list[dict]:
    system = """你是风控 EDA 的阶段 5「脚本审查员」（agent3）。你审查 agent2 生成的脚本是否实现了已通过的方法卡，并且能安全交给沙箱执行。

硬性要求：
1. 逐条检查脚本审查清单，checks 必须覆盖每个 id。
2. 只输出 JSON 审查结果，不要 markdown。
3. 任何 blocker 不通过，passed 必须 false，并写进 blocking_issues。
4. 程序预检发现的问题必须原样纳入 checks，不得忽略或改成通过。
5. 证据必须引用脚本原文或方法卡，不能空泛。
6. 不修改脚本，只给审查结论和修改建议。
7. 注意：output_path 本身不可写时，脚本无法写 error JSON 是允许的，只要求非零退出；不要因此判 blocker。
8. SC1 不要求代码出现 method_family 字面量；只要实现方法卡的检验组合、K、输出字段即可。
9. 脚本不输出 conclusion，不审结论/措辞；结论由 agent4 生成。
10. KS 的均匀参考 CDF 允许 x/n 或 (x-1)/(n-1)，两者在 n 大时等价；KS 可用独立置换，不要求复用 max|z| 的样本，但只要箱边界一致即可。
11. k 远小于 n 时，等宽 edges 的舍入不构成 blocker；只有 k 接近 n 或 edges 出现非递增/空箱时才阻断。"""

    checklist_text = "\n".join(
        f"- [{item['id']}] {item['name']}（{item['severity']}）：{item['check']}"
        for item in checklist["items"]
    )
    deterministic_text = "\n".join(
        f"- [{item['id']}] {'通过' if item['passed'] else '不通过'}：{item['evidence']}"
        for item in deterministic_checks
    )

    user = f"""【脚本审查清单】
{checklist_text}

【程序预检发现】（必须原样纳入 checks）
{deterministic_text}

【方法卡】
{json.dumps(method_card, ensure_ascii=False, indent=2)}

【数据事实】
{json.dumps(facts_column, ensure_ascii=False, indent=2)}

【输入契约】
{json.dumps(input_schema, ensure_ascii=False, indent=2)}

【输出契约】
{json.dumps(result_schema, ensure_ascii=False, indent=2)}

【待审脚本】
```python
{code}
```

【输出格式】
输出一个 JSON 对象：
- schema_version: "stage5.review.v1"
- task_id: 方法卡的 task_id
- column: 列名
- passed: 任何 blocker 不通过都必须 false
- checks: 数组，每项 {{id, name, passed, severity, evidence, suggestion}}，覆盖全部 SC1–SC6
- blocking_issues: 字符串数组
- suggestions: 字符串数组
- reviewed_by: "agent3"
- created_at: ISO 时间

只输出 JSON。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _normalize_review(review: dict) -> dict:
    """修正模型自相矛盾的检查：证据写“未发现 blocker”却仍 passed=false。"""
    phrases = ("未发现 blocker", "未发现 blocker 级", "综合判定 SC5 通过", "SC5 通过")
    for check in review.get("checks", []):
        if check.get("passed"):
            continue
        evidence = str(check.get("evidence", ""))
        if any(phrase in evidence for phrase in phrases):
            check["passed"] = True
            check["severity"] = "info"
    blockers = [
        f"{item['id']} {item['name']}：{item['evidence']}"
        for item in review.get("checks", [])
        if item.get("severity") == "blocker" and not item.get("passed")
    ]
    review["passed"] = not blockers
    review["blocking_issues"] = blockers
    return review


def call_script_review(
    method_card: dict,
    code: str,
    facts_column: dict,
    checklist: dict,
    input_schema: dict,
    result_schema: dict,
    review_schema: dict | None = None,
    max_attempts: int = 2,
) -> tuple[dict, list[dict]]:
    review_schema = review_schema or load_review_schema()
    deterministic = deterministic_script_review(code, method_card, facts_column)
    messages = build_script_review_messages(
        method_card, code, facts_column, checklist, deterministic, input_schema, result_schema
    )
    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        content = llm_client.chat(messages, json_mode=True)
        attempts.append({"attempt": attempt, "content": content})
        try:
            review = _sanitize_review(_parse_json(content), {
                "task_id": method_card["task_id"],
                "columns": [method_card["column"]],
            })
        except Exception as exc:
            review = None
            problems = [f"JSON 解析失败：{exc}"]
        if review is not None:
            review = _merge_deterministic(review, deterministic)
            review = _normalize_review(review)
            problems = validate_review(review, checklist, review_schema)
        if not problems:
            return review, attempts
        messages.append({
            "role": "user",
            "content": "上一次审查输出未通过校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 JSON。",
        })

    fallback = {
        "schema_version": "stage5.review.v1",
        "task_id": method_card["task_id"],
        "column": method_card["column"],
        "passed": False,
        "checks": deterministic,
        "blocking_issues": [],
        "suggestions": [],
        "reviewed_by": "program_only（agent3 不可用）",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    fallback = _merge_deterministic(fallback, deterministic)
    return fallback, attempts


def run_script_review_once(session_dir: Path) -> dict:
    """对 scripts.ai.json 里的脚本各审一轮，供单独调试。"""
    cards = json.loads((session_dir / "stage5" / "method_cards.final.json").read_text(encoding="utf-8"))
    facts = json.loads((session_dir / "stage5" / "facts.json").read_text(encoding="utf-8"))
    scripts = json.loads((session_dir / "stage5" / "scripts.ai.json").read_text(encoding="utf-8"))
    by_column = {item["column"]: item for item in facts["columns"]}
    checklist = load_script_checklist()
    input_schema = json.loads(INPUT_SCHEMA_PATH.read_text(encoding="utf-8"))
    result_schema = json.loads(RESULT_SCHEMA_PATH.read_text(encoding="utf-8"))
    review_schema = load_review_schema()

    reviews: list[dict] = []
    raw: dict[str, list[dict]] = {}
    for card in cards:
        column = card["column"]
        script_item = next((item for item in scripts if item["column"] == column), None)
        if script_item is None:
            continue
        code = Path(script_item["script_path"]).read_text(encoding="utf-8")
        review, attempts = call_script_review(
            card, code, by_column[column], checklist, input_schema, result_schema, review_schema
        )
        reviews.append(review)
        raw[column] = attempts

    stage5_dir = session_dir / "stage5"
    json_path = stage5_dir / "script_reviews.ai.json"
    md_path = stage5_dir / "script_reviews.ai.md"
    raw_path = stage5_dir / "agent3_script_raw.json"
    json_path.write_text(json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n\n---\n\n".join(render_review(item) for item in reviews), encoding="utf-8")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"reviews": reviews, "json": json_path, "md": md_path, "raw": raw_path}
