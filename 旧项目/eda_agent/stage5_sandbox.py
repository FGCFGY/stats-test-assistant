# -*- coding: utf-8 -*-
"""阶段 5 · D19：脚本沙箱执行。

子进程、超时、临时工作目录、清空密钥环境变量、STAGE5_INPUT 单一入口；
执行后校验 stage5.result.v1 schema。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator

from .stage5_agent2 import script_slug

RESULT_SCHEMA_PATH = Path(__file__).resolve().parent / "contracts" / "stage5_result.schema.json"
DRIVER_PATH = Path(__file__).resolve().parent / "stage5_invariants_driver.py"


def _load_result_schema() -> dict:
    return json.loads(RESULT_SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_result(result: dict, schema: dict | None = None) -> list[str]:
    schema = schema or _load_result_schema()
    errors = sorted(Draft202012Validator(schema).iter_errors(result), key=lambda error: list(error.path))
    return [
        f"{'/'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in errors
    ]


def _clean_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(token in upper for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            continue
        env[key] = value
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _error_result(column: str, method_family: str, k, seed: int, error_type: str, message: str) -> dict:
    return {
        "schema_version": "stage5.result.v1",
        "ok": False,
        "column": column,
        "method_family": method_family,
        "n": 0,
        "m": 0,
        "k": k,
        "e": None,
        "seed": seed,
        "tests": [],
        "effect_size": {"name": "none", "value": None},
        "hot_bin": None,
        "hot_range": None,
        "error": {"type": error_type, "message": message[:1000]},
    }


def _read_output(
    output_path: Path,
    column: str,
    method_family: str,
    k,
    seed: int,
) -> tuple[bool, dict]:
    """读取脚本输出并校验 schema；返回 (结果是否可信, result)。"""
    if not output_path.exists():
        return False, _error_result(column, method_family, k, seed, "no_output", "脚本没有写出结果 JSON")
    try:
        result = json.loads(output_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, _error_result(column, method_family, k, seed, "bad_json", f"结果 JSON 解析失败：{exc}")

    # agent2 不应输出 conclusion；脚本多带了就在沙箱边界剥掉，避免下游误读
    if isinstance(result, dict):
        result.pop("conclusion", None)
        output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    problems = validate_result(result)
    if problems:
        return False, _error_result(
            column, method_family, k, seed,
            "schema_error", "结果不符合 stage5.result.v1：" + "；".join(problems),
        )
    return True, result


def run_script(
    script_path: Path,
    data_path: Path,
    column: str,
    k,
    seed: int,
    output_path: Path,
    min_expected: int,
    n_perm: int,
    method_family: str,
    timeout: int = 120,
) -> dict:
    """在子进程里跑脚本；返回 result / returncode / stdout / stderr / timed_out。"""
    script_path = Path(script_path).resolve()
    data_path = Path(data_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "stage5.script_input.v1",
        "data_path": str(data_path),
        "column": column,
        "k": k,
        "seed": seed,
        "output_path": str(output_path),
        "min_expected": min_expected,
        "n_perm": n_perm,
        "method_family": method_family,
    }
    env = _clean_env()
    env["STAGE5_INPUT"] = json.dumps(payload, ensure_ascii=False)

    with tempfile.TemporaryDirectory(prefix="stage5_", dir=str(output_path.parent)) as workdir:
        try:
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "ok": False,
                "result": _error_result(column, method_family, k, seed, "timeout", f"脚本超过 {timeout} 秒"),
                "returncode": None,
                "stdout": (exc.stdout or "")[:4000],
                "stderr": (exc.stderr or "")[:4000],
                "timed_out": True,
            }

    stdout = (completed.stdout or "")[:4000]
    stderr = (completed.stderr or "")[:4000]
    readable, result = _read_output(output_path, column, method_family, k, seed)
    return {
        "ok": readable and bool(result.get("ok")) and completed.returncode == 0,
        "result": result,
        "returncode": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": False,
    }


def run_batch(
    script_path: Path,
    cases: list[dict],
    timeout: int = 300,
) -> dict:
    """在一个子进程里批量执行同一脚本的多个用例。

    cases: [{"id": str, "input": dict, "output_path": Path}]，input 为
    stage5.script_input.v1 的字段（output_path 由本函数统一写入）。
    返回 {"cases": [{"id", "ok", "result", "timed_out"}], "timed_out", "stdout", "stderr"}。
    """
    script_path = Path(script_path).resolve()
    prepared: list[dict] = []
    for item in cases:
        output_path = Path(item["output_path"]).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload_input = dict(item["input"])
        payload_input["output_path"] = str(output_path)
        if payload_input.get("data_path"):
            payload_input["data_path"] = str(Path(payload_input["data_path"]).resolve())
        prepared.append({"id": str(item["id"]), "input": payload_input, "output_path": output_path})

    if not prepared:
        return {"cases": [], "timed_out": False, "stdout": "", "stderr": ""}

    batch_root = prepared[0]["output_path"].parent
    marks_path = batch_root / "_batch_marks.json"
    batch_payload = {
        "script_path": str(script_path),
        "marks_path": str(marks_path),
        "cases": [{"id": item["id"], "input": item["input"]} for item in prepared],
    }
    env = _clean_env()
    env["STAGE5_BATCH_INPUT"] = json.dumps(batch_payload, ensure_ascii=False)

    stdout = ""
    stderr = ""
    timed_out = False
    with tempfile.TemporaryDirectory(prefix="stage5_batch_", dir=str(batch_root)) as workdir:
        try:
            completed = subprocess.run(
                [sys.executable, str(DRIVER_PATH)],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            stdout = (completed.stdout or "")[:8000]
            stderr = (completed.stderr or "")[:8000]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            if isinstance(exc.stdout, str):
                stdout = exc.stdout[:8000]
            if isinstance(exc.stderr, str):
                stderr = exc.stderr[:8000]

    results: list[dict] = []
    for item in prepared:
        input_ = item["input"]
        column = str(input_.get("column", ""))
        method_family = str(input_.get("method_family", ""))
        k = input_.get("k")
        seed = int(input_.get("seed", 0))
        if timed_out and not item["output_path"].exists():
            results.append({
                "id": item["id"],
                "ok": False,
                "result": _error_result(column, method_family, k, seed, "timeout", f"批量执行超过 {timeout} 秒"),
                "timed_out": True,
            })
            continue
        readable, result = _read_output(item["output_path"], column, method_family, k, seed)
        results.append({
            "id": item["id"],
            "ok": readable and bool(result.get("ok")),
            "result": result,
            "timed_out": False,
        })

    return {"cases": results, "timed_out": timed_out, "stdout": stdout, "stderr": stderr}


def run_script_for_card(
    session_dir: Path,
    method_card: dict,
    script_path: Path,
    rules: dict,
) -> dict:
    column = method_card["column"]
    slug = script_slug(column)
    result_dir = session_dir / "stage5" / "results"
    output_path = result_dir / f"{slug}.json"
    run = run_script(
        script_path=script_path,
        data_path=session_dir / "v1.csv",
        column=column,
        k=method_card.get("k_choice"),
        seed=42,
        output_path=output_path,
        min_expected=int(rules["position"]["min_expected"]),
        n_perm=int(rules["position"]["n_perm"]),
        method_family=str(method_card["method_family"]),
        timeout=int(rules["invariants"]["timeout_seconds"]),
    )

    run_dir = session_dir / "stage5" / "script_runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{slug}.json"
    log = {
        "column": column,
        "script": str(script_path),
        "output": str(output_path),
        "returncode": run["returncode"],
        "ok": run["ok"],
        "timed_out": run["timed_out"],
        "stdout": run["stdout"],
        "stderr": run["stderr"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**run, "log": log_path, "output": output_path}


def run_all(session_dir: Path) -> dict:
    cards_path = session_dir / "stage5" / "method_cards.final.json"
    scripts_path = session_dir / "stage5" / "scripts.ai.json"
    rules_path = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json"
    for path in (cards_path, scripts_path, rules_path):
        if not path.exists():
            raise FileNotFoundError(f"缺少文件：{path}")

    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    scripts = json.loads(scripts_path.read_text(encoding="utf-8"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    by_column = {item["column"]: item for item in scripts}

    runs: list[dict] = []
    for card in cards:
        item = by_column.get(card["column"])
        if item is None:
            runs.append({"column": card["column"], "ok": False, "error": "缺少脚本"})
            continue
        run = run_script_for_card(session_dir, card, Path(item["script_path"]), rules)
        runs.append({
            "column": card["column"],
            "ok": run["ok"],
            "returncode": run["returncode"],
            "output": str(run["output"]),
            "log": str(run["log"]),
            "result": run["result"],
        })

    summary_path = session_dir / "stage5" / "script_runs.ai.json"
    summary_path.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"runs": runs, "summary": summary_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 沙箱执行完成")
    for run in result["runs"]:
        print(f"- {run['column']}: ok={run['ok']}；returncode={run.get('returncode')}；output={run.get('output')}")
    print(f"汇总：{result['summary']}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 D19：沙箱执行 agent2 脚本")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/method_cards.final.json 与 scripts.ai.json")
    args = parser.parse_args()
    result = run_all(Path(args.session_dir))
    _print_summary(result)


if __name__ == "__main__":
    main()
