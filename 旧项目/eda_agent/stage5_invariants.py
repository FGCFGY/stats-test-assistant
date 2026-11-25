# -*- coding: utf-8 -*-
"""阶段 5 · D20–D22：任务级不变量测试。

合成四类数据，跑 agent2 生成的脚本：
- 均匀缺失：主判 p 值不应大量显著；
- 成段缺失：主判 p 值应大量显著；
- 无缺失 / 极少缺失 / 全缺失：不应崩溃，应写清晰 error；
- 单箱：不应崩溃，卡方可跳过。
同时检查 n/m/K/E、p∈[0,1] 等数值不变量。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stage5_agent2 as agent2
from . import stage5_agents as agents
from . import stage5_sandbox as sandbox

RULES_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json"


def _make_csv(path: Path, n: int, column: str, positions: list[int] | None) -> None:
    values = np.ones(n, dtype=float)
    if positions:
        values[np.array(positions, dtype=int)] = np.nan
    pd.DataFrame({"id": np.arange(n), column: values}).to_csv(path, index=False, encoding="utf-8-sig")


def _uniform_positions(n: int, m: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(n, size=m, replace=False))


def _block_positions(n: int, size: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, max(1, n - size + 1)))
    return list(range(start, min(n, start + size)))


def _main_p(result: dict) -> float | None:
    tests = result.get("tests") or []
    for test in tests:
        name = str(test.get("name", "")).lower()
        if "max_abs_z" in name or "perm" in name:
            return test.get("p_value")
    for test in tests:
        if test.get("p_value") is not None:
            return test.get("p_value")
    return None


def _numeric_problems(result: dict, expected_n: int, expected_m: int, expected_k: int | None) -> list[str]:
    problems: list[str] = []
    if result.get("n") != expected_n:
        problems.append(f"n={result.get('n')} != {expected_n}")
    if result.get("m") != expected_m:
        problems.append(f"m={result.get('m')} != {expected_m}")
    if expected_k is not None and result.get("k") is not None and result.get("k") != expected_k:
        problems.append(f"k={result.get('k')} != {expected_k}")
    k = result.get("k")
    e = result.get("e")
    if k and e is not None and abs(float(e) - expected_m / k) > 0.01:
        problems.append(f"e={e} 与 m/k={expected_m / k:.4f} 不一致")
    for test in result.get("tests") or []:
        p = test.get("p_value")
        if p is not None and not 0 <= float(p) <= 1:
            problems.append(f"{test.get('name')} p={p} 越界")
    return problems


def _error_text(result: dict) -> str:
    error = result.get("error") or {}
    return f"{error.get('type', '')} {error.get('message', '')}".lower()


def _case_input(csv_path: Path, column: str, k: int, seed: int, rules: dict) -> dict:
    return {
        "data_path": str(csv_path),
        "column": column,
        "k": k,
        "seed": seed,
        "min_expected": int(rules["position"]["min_expected"]),
        "n_perm": int(rules["invariants"]["n_perm"]),
        "method_family": "dense_four_tests",
    }


def _batch_timeout(case_count: int, rules: dict) -> int:
    """整列批量的兜底超时；正常情况下 44 个用例约 6 秒完成。"""
    base = int(rules["invariants"]["timeout_seconds"])
    return max(base, min(600, 30 * case_count))


def run_invariants(session_dir: Path) -> dict:
    cards, _ = agents.load_effective_cards(session_dir)
    scripts = json.loads((session_dir / "stage5" / "scripts.ai.json").read_text(encoding="utf-8"))
    rules = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    script_by_column = {item["column"]: item for item in scripts}

    inv_rules = rules["invariants"]
    repeats = int(inv_rules["repeats"])
    alpha = float(inv_rules["alpha"])
    n_perm = int(inv_rules["n_perm"])
    min_expected = int(rules["position"]["min_expected"])
    k_cap = int(rules["position"]["k_cap"])

    columns: list[dict] = []
    for card in cards:
        column = card["column"]
        script_item = script_by_column.get(column)
        if script_item is None:
            columns.append({"column": column, "overall_pass": False, "error": "缺少脚本"})
            continue
        script_path = Path(script_item["script_path"])
        slug = agent2.script_slug(column)
        inv_dir = session_dir / "stage5" / "invariants" / slug
        data_dir = inv_dir / "data"
        result_dir = inv_dir / "results"
        data_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

        details: dict[str, object] = {}
        numeric_ok = True
        cases: list[dict] = []

        # 1. 均匀缺失：先构造数据，统一在下面批量执行
        n = int(inv_rules["uniform_rows"])
        m = int(inv_rules["uniform_missing"])
        k = max(2, min(k_cap, m // min_expected))
        uniform_ids: list[str] = []
        for i in range(repeats):
            case_id = f"uniform_{i:02d}"
            csv_path = data_dir / f"{case_id}.csv"
            _make_csv(csv_path, n, column, _uniform_positions(n, m, seed=1000 + i))
            cases.append({
                "id": case_id,
                "input": _case_input(csv_path, column, k, 2000 + i, rules),
                "output_path": result_dir / f"{case_id}.json",
            })
            uniform_ids.append(case_id)

        # 2. 成段缺失
        block_n = int(inv_rules["block_rows"])
        block_size = int(inv_rules["block_size"])
        block_k = max(2, min(k_cap, block_size // min_expected))
        block_ids: list[str] = []
        for i in range(repeats):
            case_id = f"block_{i:02d}"
            csv_path = data_dir / f"{case_id}.csv"
            _make_csv(csv_path, block_n, column, _block_positions(block_n, block_size, seed=3000 + i))
            cases.append({
                "id": case_id,
                "input": _case_input(csv_path, column, block_k, 4000 + i, rules),
                "output_path": result_dir / f"{case_id}.json",
            })
            block_ids.append(case_id)

        # 3. 无缺失
        none_n = int(inv_rules["uniform_rows"])
        none_csv = data_dir / "none.csv"
        _make_csv(none_csv, none_n, column, None)
        cases.append({
            "id": "none",
            "input": _case_input(none_csv, column, k_cap, 5001, rules),
            "output_path": result_dir / "none.json",
        })

        # 4. 极少缺失
        few_m = int(inv_rules["few_missing"])
        few_csv = data_dir / "few.csv"
        _make_csv(few_csv, none_n, column, _uniform_positions(none_n, few_m, seed=6000))
        cases.append({
            "id": "few",
            "input": _case_input(few_csv, column, max(2, min(k_cap, few_m)), 6001, rules),
            "output_path": result_dir / "few.json",
        })

        # 5. 全缺失
        all_csv = data_dir / "all.csv"
        _make_csv(all_csv, none_n, column, list(range(none_n)))
        cases.append({
            "id": "all",
            "input": _case_input(all_csv, column, k_cap, 7000, rules),
            "output_path": result_dir / "all.json",
        })

        # 6. 单箱
        single_n = int(inv_rules["single_bin_rows"])
        single_m = int(inv_rules["single_bin_missing"])
        single_csv = data_dir / "single_bin.csv"
        _make_csv(single_csv, single_n, column, _uniform_positions(single_n, single_m, seed=8000))
        cases.append({
            "id": "single_bin",
            "input": _case_input(single_csv, column, 1, 8001, rules),
            "output_path": result_dir / "single_bin.json",
        })

        # 一列一个子进程，进程内依次跑完 44 个用例
        batch = sandbox.run_batch(script_path, cases, timeout=_batch_timeout(len(cases), rules))
        by_id = {item["id"]: item for item in batch["cases"]}

        # 1. 均匀缺失判定
        sig_count = 0
        uniform_problems: list[str] = []
        for case_id in uniform_ids:
            result = by_id[case_id]["result"]
            if not result.get("ok"):
                uniform_problems.append(f"{case_id}: ok=false {_error_text(result)}")
                continue
            numeric_ok = numeric_ok and not _numeric_problems(result, n, m, k)
            p = _main_p(result)
            if p is not None and float(p) < alpha:
                sig_count += 1
        uniform_rate = sig_count / repeats
        details["uniform"] = {"significant_rate": uniform_rate, "problems": uniform_problems}

        # 2. 成段缺失判定
        block_sig = 0
        block_problems: list[str] = []
        for case_id in block_ids:
            result = by_id[case_id]["result"]
            if not result.get("ok"):
                block_problems.append(f"{case_id}: ok=false {_error_text(result)}")
                continue
            numeric_ok = numeric_ok and not _numeric_problems(result, block_n, block_size, block_k)
            p = _main_p(result)
            if p is not None and float(p) < alpha:
                block_sig += 1
        block_rate = block_sig / repeats
        details["block"] = {"significant_rate": block_rate, "problems": block_problems}

        # 3. 无缺失
        none_result = by_id["none"]["result"]
        none_pass = (not none_result.get("ok")) and ("missing" in _error_text(none_result) or "no_missing" in _error_text(none_result))
        details["none"] = {"pass": none_pass, "error": _error_text(none_result)}

        # 4. 极少缺失
        few_result = by_id["few"]["result"]
        few_pass = (not few_result.get("ok")) and bool(few_result.get("error"))
        details["few"] = {"pass": few_pass, "error": _error_text(few_result)}

        # 5. 全缺失
        all_result = by_id["all"]["result"]
        all_pass = (not all_result.get("ok")) and ("all_missing" in _error_text(all_result) or "allmissing" in _error_text(all_result))
        details["all"] = {"pass": all_pass, "error": _error_text(all_result)}

        # 6. 单箱
        single_entry = by_id["single_bin"]
        single_result = single_entry["result"]
        single_pass = (not single_entry.get("timed_out")) and bool(single_result.get("ok") or single_result.get("error"))
        details["single_bin"] = {
            "pass": single_pass,
            "ok": single_result.get("ok"),
            "error": _error_text(single_result),
        }

        uniform_pass = uniform_rate <= float(inv_rules["uniform_significant_rate_max"]) and not uniform_problems
        block_pass = block_rate >= float(inv_rules["block_significant_rate_min"]) and not block_problems
        overall = all([uniform_pass, block_pass, none_pass, few_pass, all_pass, single_pass, numeric_ok])
        columns.append({
            "column": column,
            "uniform_significant_rate": uniform_rate,
            "uniform_pass": uniform_pass,
            "block_significant_rate": block_rate,
            "block_pass": block_pass,
            "none_pass": none_pass,
            "few_pass": few_pass,
            "all_pass": all_pass,
            "single_bin_pass": single_pass,
            "numeric_pass": numeric_ok,
            "overall_pass": overall,
            "details": details,
        })

    report = {
        "schema_version": "stage5.invariants.v1",
        "alpha": alpha,
        "repeats": repeats,
        "n_perm": n_perm,
        "columns": columns,
    }
    inv_root = session_dir / "stage5" / "invariants"
    inv_root.mkdir(parents=True, exist_ok=True)
    json_path = inv_root / "report.json"
    md_path = inv_root / "report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_report(report), encoding="utf-8")
    return {"report": report, "json": json_path, "md": md_path}


def render_report(report: dict) -> str:
    lines = [
        "# 阶段 5 · 任务级不变量测试",
        "",
        f"- repeats={report['repeats']}，alpha={report['alpha']}，n_perm={report['n_perm']}",
        "",
        "| 列 | 均匀显著率 | 成段显著率 | 无缺失 | 极少 | 全缺失 | 单箱 | 数值 | 总判定 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report["columns"]:
        if item.get("error"):
            lines.append(f"| {item['column']} | — | — | — | — | — | — | — | 失败：{item['error']} |")
            continue
        lines.append(
            f"| {item['column']} | {item['uniform_significant_rate']:.2f} | "
            f"{item['block_significant_rate']:.2f} | {item['none_pass']} | {item['few_pass']} | "
            f"{item['all_pass']} | {item['single_bin_pass']} | {item['numeric_pass']} | "
            f"{'通过' if item['overall_pass'] else '不通过'} |"
        )
    return "\n".join(lines)


def _print_summary(result: dict) -> None:
    print("阶段 5 任务级不变量测试完成")
    for item in result["report"]["columns"]:
        if item.get("error"):
            print(f"- {item['column']}: 失败：{item['error']}")
            continue
        print(
            f"- {item['column']}: {'通过' if item['overall_pass'] else '不通过'}；"
            f"均匀显著率={item['uniform_significant_rate']:.2f}，成段显著率={item['block_significant_rate']:.2f}，"
            f"无缺失={item['none_pass']}，极少={item['few_pass']}，全缺失={item['all_pass']}，"
            f"单箱={item['single_bin_pass']}，数值={item['numeric_pass']}"
        )
    print(f"报告：{result['json']}")
    print(f"Markdown：{result['md']}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 D20–D22：任务级不变量测试")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/method_cards.final.json 与 scripts.ai.json")
    args = parser.parse_args()
    result = run_invariants(Path(args.session_dir))
    _print_summary(result)


if __name__ == "__main__":
    main()
