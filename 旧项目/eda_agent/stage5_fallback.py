# -*- coding: utf-8 -*-
"""阶段 5 · F28/F29：程序预制卡方回退。

触发条件（由编排层判断）：agent2 脚本 3 轮审查不过，或沙箱/不变量失败。
回退脚本只做卡方拟合优度（p=m/n，Var=E(1-p)，df=K-1），
不含 max|z| 置换、KS、游程；结果单独落盘，并写回退标注。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from . import stage5_invariants as invariants
from . import stage5_sandbox as sandbox
from .stage5_agent2 import script_slug

FALLBACK_SCRIPT = r'''# -*- coding: utf-8 -*-
"""阶段 5 程序预制卡方回退脚本（只做卡方一致性检查）。"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist


def _fail(output_path, column, error_type, message):
    result = {
        "schema_version": "stage5.result.v1",
        "ok": False,
        "column": column,
        "method_family": "chi_square_fallback",
        "n": 0,
        "m": 0,
        "k": None,
        "e": None,
        "seed": 42,
        "tests": [],
        "effect_size": {"name": "none", "value": None},
        "hot_bin": None,
        "hot_range": None,
        "error": {"type": error_type, "message": message},
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False)
    sys.exit(1)


def main():
    cfg = json.loads(os.environ["STAGE5_INPUT"])
    data_path = cfg["data_path"]
    column = cfg["column"]
    output_path = cfg["output_path"]
    seed = int(cfg.get("seed", 42))
    n_perm = int(cfg.get("n_perm", 1000))
    min_expected = int(cfg.get("min_expected", 10))
    k_cap = 1000

    df = pd.read_csv(data_path, usecols=[column])
    series = df[column]
    n = int(len(series))
    m = int(series.isna().sum())
    if m == 0:
        _fail(output_path, column, "no_missing", "没有原生缺失")
    if m == n:
        _fail(output_path, column, "all_missing", "整列全缺失")

    k = cfg.get("k")
    if k is None:
        k = min(k_cap, m // min_expected)
    k = int(k)
    if k <= 1:
        _fail(output_path, column, "invalid_k", "卡方至少需要 2 箱")
    if k > m or k > n:
        _fail(output_path, column, "k_too_large", "K 超过 m 或 n")

    p = m / n
    e = m / k
    if e < min_expected:
        _fail(output_path, column, "e_too_small", "每箱期望缺失不足")

    pos = np.where(series.isna().to_numpy())[0]
    edges = np.linspace(0, n, k + 1)
    obs = np.histogram(pos, bins=edges)[0].astype(float)
    var = e * (1 - p)
    if var <= 0:
        _fail(output_path, column, "zero_variance", "方差为 0")
    z = (obs - e) / np.sqrt(var)
    chi2 = float(np.sum(z ** 2))
    p_chi = float(chi2_dist.sf(chi2, df=k - 1))
    p_chi = min(max(p_chi, 0.0), 1.0)
    hot = int(np.argmax(np.abs(z)))
    cohens_w = float(np.sqrt(chi2 * (1 - p) / n)) if n else None

    result = {
        "schema_version": "stage5.result.v1",
        "ok": True,
        "column": column,
        "method_family": "chi_square_fallback",
        "n": n,
        "m": m,
        "k": k,
        "e": e,
        "seed": seed,
        "tests": [
            {
                "name": "chi2",
                "statistic": chi2,
                "p_value": p_chi,
                "extra": {"df": k - 1, "p": p, "var": var, "n_perm": n_perm},
            }
        ],
        "effect_size": {"name": "chi2_over_df", "value": chi2 / (k - 1)},
        "hot_bin": hot,
        "hot_range": [int(edges[hot]), int(edges[hot + 1])],
        "error": None,
        "p_missing": p,
        "chi2_over_df": chi2 / (k - 1),
        "cohens_w": cohens_w,
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False)


if __name__ == "__main__":
    main()
'''

FALLBACK_NOTE = """# 卡方回退说明

本次使用程序预制卡方回退：agent2 脚本未通过审查，或沙箱/任务级不变量测试失败时触发。

- 方法：卡方拟合优度，p=m/n，Var=E(1-p)，df=K-1；
- 不包含：max|z| 置换主判、KS、游程；
- 用途：只作一致性参考，报告必须注明「本次检验使用卡方回退」；
- 回退结果同样经过数值检查；不变量测试见同目录 `invariants.json`。
"""


def write_fallback_script(session_dir: Path, column: str) -> Path:
    slug = script_slug(column)
    fallback_dir = session_dir / "stage5" / "fallback" / slug
    fallback_dir.mkdir(parents=True, exist_ok=True)
    script_path = fallback_dir / "script.py"
    script_path.write_text(FALLBACK_SCRIPT, encoding="utf-8")
    (fallback_dir / "meta.json").write_text(
        json.dumps(
            {
                "column": column,
                "source": "program_fallback",
                "method": "chi_square",
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (fallback_dir / "note.md").write_text(FALLBACK_NOTE, encoding="utf-8")
    return script_path


def check_fallback_invariants(
    session_dir: Path,
    column: str,
    script_path: Path,
    rules: dict,
) -> dict:
    """对回退脚本做 10 次均匀 + 10 次成段缺失的快速不变量检查。"""
    repeats = 10
    n = 1000
    m = 200
    k = 20
    min_expected = int(rules["position"]["min_expected"])
    n_perm = int(rules["invariants"]["n_perm"])
    alpha = float(rules["invariants"]["alpha"])
    slug = script_slug(column)
    data_dir = session_dir / "stage5" / "fallback" / slug / "invariants_data"
    result_dir = session_dir / "stage5" / "fallback" / slug / "invariants_results"
    data_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    def run(csv_path: Path, seed: int, output_name: str) -> dict:
        return sandbox.run_script(
            script_path=script_path,
            data_path=csv_path,
            column=column,
            k=k,
            seed=seed,
            output_path=result_dir / output_name,
            min_expected=min_expected,
            n_perm=n_perm,
            method_family="chi_square_fallback",
            timeout=int(rules["invariants"]["timeout_seconds"]),
        )["result"]

    uniform_sig = 0
    block_sig = 0
    for i in range(repeats):
        uniform_csv = data_dir / f"uniform_{i:02d}.csv"
        invariants._make_csv(uniform_csv, n, column, invariants._uniform_positions(n, m, 1000 + i))
        result = run(uniform_csv, 2000 + i, f"uniform_{i:02d}.json")
        p = invariants._main_p(result)
        if result.get("ok") and p is not None and float(p) < alpha:
            uniform_sig += 1

        block_csv = data_dir / f"block_{i:02d}.csv"
        invariants._make_csv(block_csv, n, column, invariants._block_positions(n, m, 3000 + i))
        result = run(block_csv, 4000 + i, f"block_{i:02d}.json")
        p = invariants._main_p(result)
        if result.get("ok") and p is not None and float(p) < alpha:
            block_sig += 1

    uniform_rate = uniform_sig / repeats
    block_rate = block_sig / repeats
    return {
        "repeats": repeats,
        "uniform_significant_rate": uniform_rate,
        "block_significant_rate": block_rate,
        "pass": uniform_rate <= float(rules["invariants"]["uniform_significant_rate_max"])
        and block_rate >= float(rules["invariants"]["block_significant_rate_min"]),
    }


def run_fallback(session_dir: Path, card: dict, rules: dict) -> dict:
    column = card["column"]
    script_path = write_fallback_script(session_dir, column)
    slug = script_slug(column)
    fallback_dir = session_dir / "stage5" / "fallback" / slug
    result_path = fallback_dir / "result.json"
    run = sandbox.run_script(
        script_path=script_path,
        data_path=session_dir / "v1.csv",
        column=column,
        k=card.get("k_choice"),
        seed=42,
        output_path=result_path,
        min_expected=int(rules["position"]["min_expected"]),
        n_perm=int(rules["invariants"]["n_perm"]),
        method_family="chi_square_fallback",
        timeout=int(rules["invariants"]["timeout_seconds"]),
    )
    invariant = check_fallback_invariants(session_dir, column, script_path, rules)
    (fallback_dir / "invariants.json").write_text(
        json.dumps(invariant, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "column": column,
        "ok": run["ok"],
        "result": str(result_path),
        "invariants": invariant,
        "script": str(script_path),
        "note": str(fallback_dir / "note.md"),
    }


def run_all_fallbacks(session_dir: Path) -> dict:
    cards = json.loads((session_dir / "stage5" / "method_cards.final.json").read_text(encoding="utf-8"))
    rules = json.loads(
        (Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json").read_text(encoding="utf-8")
    )
    runs = [run_fallback(session_dir, card, rules) for card in cards]
    report_path = session_dir / "stage5" / "fallback" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"runs": runs, "report": report_path}


def _print_summary(result: dict) -> None:
    print("阶段 5 卡方回退完成")
    for item in result["runs"]:
        print(
            f"- {item['column']}: ok={item['ok']}；"
            f"回退不变量={'通过' if item['invariants']['pass'] else '不通过'}；"
            f"结果={item['result']}"
        )
    print(f"回退报告：{result['report']}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="阶段 5 F28/F29：程序预制卡方回退")
    parser.add_argument("session_dir", help="会话目录，需包含 stage5/method_cards.final.json")
    args = parser.parse_args()
    result = run_all_fallbacks(Path(args.session_dir))
    _print_summary(result)


if __name__ == "__main__":
    main()
