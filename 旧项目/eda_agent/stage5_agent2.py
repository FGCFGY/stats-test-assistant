# -*- coding: utf-8 -*-
"""阶段 5 · B9–B12：agent2 脚本生成与静态校验。

脚本契约：
- 只从环境变量 STAGE5_INPUT 读取 JSON 输入；
- 只写一个 JSON 到 output_path，schema_version=stage5.result.v1；
- 只允许白名单 import，禁止网络、subprocess、eval/exec、写回数据文件。
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from . import llm_client

INPUT_SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_script_input.schema.json"
RESULT_SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_result.schema.json"
SCRIPT_CHECKLIST_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5脚本审查清单.json"

ALLOWED_IMPORTS = {"numpy", "pandas", "scipy", "math", "statistics", "json", "os", "sys", "pathlib"}
FORBIDDEN_MODULES = {
    "subprocess", "socket", "requests", "urllib", "http", "ftplib",
    "telnetlib", "smtplib", "ctypes", "multiprocessing", "shutil", "pickle",
}
FORBIDDEN_NAMES = {"eval", "exec", "compile", "__import__"}


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少契约文件：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_contracts() -> tuple[dict, dict, dict]:
    return (
        _load_json(INPUT_SCHEMA_PATH),
        _load_json(RESULT_SCHEMA_PATH),
        _load_json(SCRIPT_CHECKLIST_PATH),
    )


def build_agent2_messages(
    method_card: dict,
    input_schema: dict,
    result_schema: dict,
    checklist: dict,
) -> list[dict]:
    system = """你是风控 EDA 的阶段 5「脚本实现工程师」（agent2）。你只写一个可运行的 Python 脚本，不解释。

硬约束：
1. 脚本只读 v1，不修改数据、不产生新版本。
2. 只从环境变量 STAGE5_INPUT 读取 JSON 输入：data_path、column、k、seed、output_path、min_expected、n_perm、method_family。
3. 只写一个 JSON 到 output_path，schema_version="stage5.result.v1"，字段：ok、column、method_family、n、m、k、e、seed、tests、effect_size、hot_bin、hot_range、error。不要输出 conclusion，不判断显著/不显著；结论由 agent4 生成。
4. 只允许 import：numpy、pandas、scipy、math、statistics、json、os、sys、pathlib。禁止网络、subprocess、eval/exec、写回数据文件。
5. 公式：p=m/n；卡方 Var=E(1-p)，df=K-1；置换 p=(#(sim>=obs)+1)/(B+1)，观测与置换使用同一套箱边界。
6. 边界：m=0、全缺失、单箱、K<=0、除零必须显式处理；异常时写 error JSON 并非零退出；p 值必须在 [0,1]。
7. m=0 或全缺失时：ok=false，tests=[]，conclusion="本次检验不可用"，error={type,message}；不得给出显著/不显著结论。
8. 方法卡 output_fields 里的附加字段（effect_summary、bin_table、row_order_used、perm_B 等）放在结果顶层；结果 schema 允许附加字段。
9. KS 的 D=sup_x|F_emp(x)-F_unif(x)|，F_unif 是均匀 CDF，不是排序后的位置本身。
10. 读取 data_path 是允许的；只禁止写回数据文件。
11. K 必须使用输入 k；k=null 时用 min(k_cap, m//min_expected) 推导；K>m 或 K>n 不得静默改参，写 error 退出；必须校验 E=m/K>=min_expected。
12. 单箱（K=1）时跳过卡方，但继续 max|z|/KS/游程，不要整体失败。
13. tests 是数组，每个检验一项：{name, statistic, p_value, extra}；name 用方法卡 output_fields 里的名字。
14. 不输出 conclusion，不判断显著/不显著，不写“可排除/未发现”；这些由 agent4 根据统计量生成。只输出统计量、p 值、效应量和 hot_range。
15. 只输出 Python 代码，放在一个 ```python 代码块里，不要解释。"""

    checklist_text = "\n".join(
        f"- [{item['id']}] {item['name']}（{item['severity']}）：{item['check']}"
        for item in checklist["items"]
    )
    sample_input = {
        "schema_version": "stage5.script_input.v1",
        "data_path": "/path/to/v1.csv",
        "column": "列名",
        "k": 1000,
        "seed": 42,
        "output_path": "/tmp/result.json",
        "min_expected": 10,
        "n_perm": 1000,
        "method_family": "dense_four_tests",
    }

    user = f"""【方法卡】
{json.dumps(method_card, ensure_ascii=False, indent=2)}

【输入契约】
{json.dumps(input_schema, ensure_ascii=False, indent=2)}

【输出契约】
{json.dumps(result_schema, ensure_ascii=False, indent=2)}

【脚本审查清单】
{checklist_text}

【输入示例】
{json.dumps(sample_input, ensure_ascii=False, indent=2)}

请生成脚本。"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def extract_script(content: str) -> str:
    """从模型返回里取第一个 python 代码块；没有代码块就用全文。"""
    match = re.search(r"```(?:python)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    code = match.group(1) if match else content
    return code.strip()


def static_validate_script(code: str, method_card: dict) -> list[str]:
    """程序静态校验：语法、import 白名单、危险调用、输入输出契约。"""
    problems: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"脚本语法错误：第 {exc.lineno} 行：{exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    problems.append(f"禁止 import：{root}")
                elif root not in ALLOWED_IMPORTS:
                    problems.append(f"不在 import 白名单：{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_MODULES:
                problems.append(f"禁止 import：{root}")
            elif root and root not in ALLOWED_IMPORTS:
                problems.append(f"不在 import 白名单：{root}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"禁止调用：{node.id}")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr in ("system", "popen"):
                problems.append(f"禁止调用：os.{node.attr}")

    for method in ("to_csv", "to_pickle", "to_excel", "to_parquet"):
        if f".{method}(" in code:
            problems.append(f"禁止写回数据文件：.{method}()")

    required_markers = {
        "STAGE5_INPUT": "环境变量 STAGE5_INPUT",
        "output_path": "输出路径 output_path",
        "stage5.result.v1": "输出 schema_version",
        "seed": "随机种子 seed",
        "n_perm": "置换次数 n_perm",
    }
    for marker, label in required_markers.items():
        if marker not in code:
            problems.append(f"缺少{label}")

    if "json.dump" not in code and "json.dumps" not in code:
        problems.append("缺少 JSON 输出（json.dump / json.dumps）")
    if "error" not in code:
        problems.append("缺少 error 字段处理")
    if re.search(r"p\s*=\s*1\s*/\s*K", code, re.IGNORECASE):
        problems.append("脚本出现 p=1/K，位置层 p 必须是 m/n")
    return problems


def call_agent2(
    method_card: dict,
    input_schema: dict,
    result_schema: dict,
    checklist: dict,
    max_attempts: int = 2,
) -> tuple[str, list[dict]]:
    messages = build_agent2_messages(method_card, input_schema, result_schema, checklist)
    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        content = llm_client.chat(messages, json_mode=False)
        attempts.append({"attempt": attempt, "content": content})
        code = extract_script(content)
        problems = static_validate_script(code, method_card)
        if not problems:
            return code, attempts
        messages.append({
            "role": "user",
            "content": "上一版脚本未通过静态校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 Python 脚本。",
        })
    raise ValueError("agent2 连续 {} 次未通过静态校验：{}".format(max_attempts, "；".join(problems)))


def revise_agent2(
    code: str,
    review: dict,
    method_card: dict,
    input_schema: dict,
    result_schema: dict,
    checklist: dict,
    max_attempts: int = 2,
) -> tuple[str, list[dict]]:
    messages = build_agent2_messages(method_card, input_schema, result_schema, checklist)
    failed = [item for item in review.get("checks", []) if not item.get("passed")]
    feedback = "\n".join(
        f"- [{item['id']}] {item['name']}：{item['evidence']}；建议：{item['suggestion']}"
        for item in failed
    ) or "- 无"
    messages.append({
        "role": "user",
        "content": (
            "上一版脚本未通过 agent3 审查。请按以下意见修改，重新输出完整 Python 脚本。\n\n"
            f"{feedback}\n\n只输出一个 ```python 代码块，不要解释。"
        ),
    })

    attempts: list[dict] = []
    problems: list[str] = []
    for attempt in range(1, max_attempts + 1):
        content = llm_client.chat(messages, json_mode=False)
        attempts.append({"attempt": attempt, "content": content})
        code = extract_script(content)
        problems = static_validate_script(code, method_card)
        if not problems:
            return code, attempts
        messages.append({
            "role": "user",
            "content": "修正版仍未通过静态校验：\n- " + "\n- ".join(problems) + "\n请修正后只输出完整 Python 脚本。",
        })
    raise ValueError("agent2 修订连续 {} 次未通过静态校验：{}".format(max_attempts, "；".join(problems)))


def script_slug(column: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(column)).strip("._")
    if not safe:
        safe = "column"
    return f"{safe}_{hashlib.sha1(str(column).encode('utf-8')).hexdigest()[:6]}"


def save_script(session_dir: Path, method_card: dict, code: str) -> dict[str, Path]:
    slug = script_slug(method_card["column"])
    script_dir = session_dir / "stage5" / "scripts" / slug
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / "script.py"
    meta_path = script_dir / "meta.json"
    script_path.write_text(code, encoding="utf-8")
    meta = {
        "column": method_card["column"],
        "task_id": method_card["task_id"],
        "method_family": method_card["method_family"],
        "k_choice": method_card["k_choice"],
        "expected_e": method_card["expected_e"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"script": script_path, "meta": meta_path, "slug": slug}


def run_agent2(session_dir: Path) -> dict:
    """为每张最终方法卡生成脚本，落盘并返回摘要。"""
    cards_path = session_dir / "stage5" / "method_cards.final.json"
    if not cards_path.exists():
        raise FileNotFoundError(f"缺少最终方法卡：{cards_path}")
    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    input_schema, result_schema, checklist = load_contracts()

    scripts: list[dict] = []
    raw: dict[str, list[dict]] = {}
    paths: dict[str, dict] = {}
    for card in cards:
        code, attempts = call_agent2(card, input_schema, result_schema, checklist)
        saved = save_script(session_dir, card, code)
        scripts.append({
            "column": card["column"],
            "script_path": str(saved["script"]),
            "slug": saved["slug"],
            "method_family": card["method_family"],
            "k_choice": card["k_choice"],
        })
        raw[card["column"]] = attempts
        paths[card["column"]] = {key: str(value) for key, value in saved.items()}

    stage5_dir = session_dir / "stage5"
    summary_path = stage5_dir / "scripts.ai.json"
    raw_path = stage5_dir / "agent2_raw.json"
    summary_path.write_text(json.dumps(scripts, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"scripts": scripts, "paths": paths, "summary": summary_path, "raw": raw_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 agent2 脚本生成完成")
    for item in result["scripts"]:
        print(f"- {item['column']}: {item['script_path']}")
    print(f"摘要：{result['summary']}")
    print(f"原始返回：{result['raw']}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 B9–B12：agent2 生成脚本")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/method_cards.final.json")
    args = parser.parse_args()
    result = run_agent2(Path(args.session_dir))
    _print_summary(result)


if __name__ == "__main__":
    main()
