# -*- coding: utf-8 -*-
"""第一张切片的命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_layer import (
    DataLayerError,
    build_context,
    build_sample_flow,
    detect_independence,
    load_csv,
)
from .evidence import write_evidence
from .llm_client import is_configured
from .mean_card import MeanOptions, run_mean_diff
from .models import SentinelConfig


def _parse_codes(text: str) -> tuple:
    codes = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            codes.append(int(part))
        except ValueError:
            try:
                codes.append(float(part))
            except ValueError:
                codes.append(part)
    return tuple(codes)


def _parse_overrides(text: str) -> dict:
    if not text.strip():
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("--sentinel-overrides 需要 JSON 对象，例如 {\"Income\": []}")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="统计检验助手 · 两组均值差异（第一张切片）")
    parser.add_argument("--data", required=True, help="CSV 路径")
    parser.add_argument("--target", required=True, help="目标列")
    parser.add_argument("--positive", default=None, help="正类取值；不填则自动建议")
    parser.add_argument("--group", default=None, help="分组列；默认等于目标列")
    parser.add_argument("--variable", required=True, help="被检验的连续变量")
    parser.add_argument("--aspect", default="mean", choices=["mean"], help="比较方面")
    parser.add_argument(
        "--method", default="auto",
        choices=["auto", "welch", "permutation"],
        help="方法；默认 auto",
    )
    parser.add_argument(
        "--bootstrap", type=int, default=None,
        help="不填则自动：默认 1000；n_analysis>50000 时 500；填了则按填写值（200–5000）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sentinel-codes", default="0,96,98,-1",
        help="全局哨兵码，逗号分隔；默认 0,96,98,-1",
    )
    parser.add_argument(
        "--sentinel-overrides", default="{}",
        help="列级哨兵码覆盖，JSON 对象；空列表表示该列不排除任何值",
    )
    parser.add_argument("--not-independent", action="store_true", help="声明行不独立")
    parser.add_argument("--independent", action="store_true", help="确认行独立")
    parser.add_argument("--no-llm", action="store_true", help="关闭 agent1/agent4，只用规则与模板")
    parser.add_argument("--out", default="output/first_slice", help="输出目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    group = args.group or args.target
    try:
        sentinel_config = SentinelConfig(
            global_codes=_parse_codes(args.sentinel_codes),
            overrides=_parse_overrides(args.sentinel_overrides),
            enabled=True,
        )
        df, encoding = load_csv(args.data)
        context = build_context(
            df,
            args.data,
            args.target,
            args.positive,
            sentinel_config,
            dedup_mode="keep",
            duplicate_id_column=None,
            excluded_duplicates=0,
            n_total_raw=len(df),
        )
        sample_flow = build_sample_flow(
            df,
            args.target,
            group,
            args.variable,
            sentinel_config,
            n_total_raw=len(df),
            dedup_mode="keep",
            duplicate_id_column=None,
            excluded_duplicates=0,
        )
        confirmation = (
            "confirmed_not_independent" if args.not_independent
            else "confirmed_independent" if args.independent
            else "assumed"
        )
        independence = detect_independence(df, context, confirmation=confirmation)
        use_llm = (not args.no_llm) and is_configured()
        options = MeanOptions(
            method=args.method,
            bootstrap=args.bootstrap,
            seed=args.seed,
            independence_confirmation=confirmation,
            use_llm=use_llm,
        )
        result = run_mean_diff(
            df, context, group, args.variable, sample_flow, independence, options
        )
        if result.status == "blocked":
            paths = {}
        else:
            paths = write_evidence(result, args.out)
    except (DataLayerError, ValueError) as exc:
        print(f"错误：{exc}")
        return 1

    print(f"文件：{args.data}（编码 {encoding}）")
    print(f"状态：{result.status}")
    if result.status == "blocked":
        print("已阻断：未生成正式证据包。")
    print(f"LLM：{'开启' if use_llm else '关闭'}")
    print(f"分组：{group}；变量：{args.variable}")
    print(f"分析样本：{sample_flow.n_analysis} / {sample_flow.n_total}")
    if result.method:
        print(f"方法：{result.method.method}（来源 {result.method.source}）")
    if result.result:
        print(
            f"均值差：{result.result.estimate:.4g}；"
            f"95% CI：[{result.result.ci_low:.4g}, {result.result.ci_high:.4g}]；"
            f"p={result.result.p_value:.4g}"
        )
        b_text = f"B={result.result.bootstrap_B}（{result.result.bootstrap_source}）"
        if result.result.p_resolution:
            b_text += f"；置换 p 值分辨率约 {result.result.p_resolution:.4f}"
        print(b_text)
    print(f"解释来源：{result.explanation.get('source', 'template')}")
    if paths:
        print(f"报告：{paths['report']}")
        print(f"证据：{paths['evidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
