# -*- coding: utf-8 -*-
"""统计检验助手 · 第一张切片的网页入口（Streamlit）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stat_agent.data_layer import (  # noqa: E402
    DataLayerError,
    build_context,
    build_sample_flow,
    detect_independence,
    load_csv,
)
from stat_agent.evidence import write_evidence  # noqa: E402
from stat_agent.llm_client import is_configured  # noqa: E402
from stat_agent.mean_card import (  # noqa: E402
    METHOD_LABELS,
    MeanOptions,
    apply_permutation_choice,
    execute_mean_diff,
    prepare_mean_diff,
)
from stat_agent.models import SentinelConfig  # noqa: E402

st.set_page_config(page_title="统计检验助手", page_icon="📊", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px;}
    .hero {padding: 1.4rem 1.6rem; border-radius: 16px;
           background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #2563eb 100%);
           color: #f8fafc; margin-bottom: 1.2rem;}
    .hero h1 {margin: 0 0 .4rem 0; font-size: 2rem;}
    .hero p {margin: 0; color: #cbd5e1; font-size: 1rem;}
    .muted {color: #64748b; font-size: .9rem;}
    .pill {display: inline-block; padding: .15rem .55rem; border-radius: 999px;
           background: #e0f2fe; color: #0369a1; font-size: .78rem; margin-right: .3rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULTS = {
    "df": None,
    "data_path": None,
    "upload_signature": None,
    "context": None,
    "target": None,
    "positive": None,
    "intent": None,
    "group": None,
    "variable": None,
    "prepared": None,
    "result": None,
    "evidence_paths": None,
    "use_llm": is_configured(),
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset_analysis(keep_data: bool = True) -> None:
    st.session_state.context = None
    st.session_state.target = None
    st.session_state.positive = None
    st.session_state.intent = None
    st.session_state.group = None
    st.session_state.variable = None
    st.session_state.prepared = None
    st.session_state.result = None
    st.session_state.evidence_paths = None
    if not keep_data:
        st.session_state.df = None
        st.session_state.data_path = None
        st.session_state.upload_signature = None


def load_path(path: str | Path) -> None:
    try:
        df, _ = load_csv(path)
    except DataLayerError as exc:
        st.sidebar.error(str(exc))
        return
    st.session_state.df = df
    st.session_state.data_path = str(path)
    st.session_state.upload_signature = f"path:{path}"
    reset_analysis(keep_data=True)
    st.rerun()


def _binary_candidates(df: pd.DataFrame) -> list[str]:
    return [str(col) for col in df.columns if df[col].dropna().nunique() == 2]


def _precondition_table(preconditions) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"前提": item.name, "判定": item.verdict, "处理": item.handling}
            for item in preconditions
        ]
    )


def _render_warnings(prepared) -> tuple[bool, bool, dict]:
    """渲染 P4 分析前警示；返回（确认齐全, 是否放弃置换, 用户选择）。"""
    facts = prepared.facts
    preconditions = {item.id: item for item in prepared.preconditions}
    sample_flow = prepared.sample_flow
    variable_profile = next(
        (item for item in prepared.context.columns if item.name == facts.get("variable")),
        None,
    )
    warnings: list[dict] = []

    missing = preconditions.get("pre_missing")
    missing_rates = facts.get("missing_rates") or {}
    max_missing = max(missing_rates.values()) if missing_rates else 0.0
    if missing and missing.verdict == "warn" and max_missing >= 0.10:
        excluded = sample_flow.n_total - sample_flow.n_analysis
        warnings.append({
            "id": "missing", "title": "缺失值警示", "kind": "ack", "status": "待确认",
            "message": f"涉及列最大缺失率 {max_missing:.1%}；complete-case 将排除 {excluded:,} 行。",
        })

    balance = preconditions.get("pre_balance")
    if balance and balance.verdict == "warn":
        warnings.append({
            "id": "balance", "title": "平衡警示", "kind": "ack", "status": "待确认",
            "message": (
                f"少数群体 {facts['minority_share']:.1%}，n={facts['minority_n']:,}；"
                "功效和解释受限。"
            ),
        })

    group_n = preconditions.get("pre_group_n")
    if group_n and group_n.verdict == "warn":
        warnings.append({
            "id": "small_sample", "title": "小样本警示", "kind": "ack", "status": "待确认",
            "message": (
                f"两组 n={facts['group1']['n']:,}/{facts['group2']['n']:,}；"
                "小样本组功效有限。"
            ),
        })

    normality = preconditions.get("pre_normality")
    outlier = preconditions.get("pre_outlier")
    if (
        (normality and normality.verdict in {"warn", "fail"})
        or (outlier and outlier.verdict == "warn")
    ) and prepared.method and prepared.method.method == "permutation_mean":
        warnings.append({
            "id": "skew_outlier", "title": "偏度/离群警示", "kind": "permutation",
            "status": "待选择",
            "message": (
                f"偏度绝对值最大 {facts['max_abs_skew']:.2f}；"
                f"离群比例最大 {facts['max_outlier_rate']:.1%}。"
                "系统推荐置换检验；置换更稳健，但耗时较长。"
            ),
        })

    if variable_profile is not None and variable_profile.inferred_type == "count":
        warnings.append({
            "id": "count", "title": "计数列警示", "kind": "ack", "status": "待确认",
            "message": (
                "该列是计数列；系统默认按连续变量处理。"
                "若它实际是分类编码（如 0/1/2），请返回修改类型。"
            ),
        })

    if prepared.independence.warnings:
        warnings.append({
            "id": "independence", "title": "独立性警示", "kind": "ack", "status": "待确认",
            "message": (
                "检测到：" + "；".join(prepared.independence.warnings)
                + "。系统默认按独立样本分析；如果同一客户多行，请先聚合。"
            ),
        })

    if not warnings:
        with st.expander("分析前警示信息（0 类待处理）", expanded=False):
            st.caption("未发现需要处理的前提问题。")
        return True, False, {}

    all_checked = True
    give_up = False
    choices: dict = {}
    with st.expander(f"分析前警示信息（{len(warnings)} 类待处理）", expanded=True):
        for item in warnings:
            st.markdown(f"**{item['title']}**（{item['status']}）")
            st.markdown(item["message"])
            if item["kind"] == "ack":
                checked = st.checkbox("我已知晓，继续", key=f"ack_{item['id']}")
                choices[f"{item['id']}_ack"] = checked
                all_checked = all_checked and checked
            else:
                give_up = st.checkbox(
                    "放弃置换检验，改用 Welch t 快速查看结果",
                    key="give_up_permutation",
                )
                choices["give_up_permutation"] = give_up
            st.divider()
    return all_checked, give_up, choices


# ---------------------------------------------------------------- sidebar
st.sidebar.title("统计检验助手")
st.sidebar.caption("二分类截面数据的可信统计检验")

uploaded = st.sidebar.file_uploader("上传 CSV", type=["csv"])
if uploaded is not None:
    signature = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.upload_signature != signature:
        out_path = ROOT / "output" / "uploads" / f"{datetime.now():%Y%m%d-%H%M%S}_{uploaded.name}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(uploaded.getvalue())
        st.session_state.upload_signature = signature
        st.session_state.data_path = str(out_path)
        try:
            df, _ = load_csv(out_path)
        except DataLayerError as exc:
            st.sidebar.error(str(exc))
        else:
            st.session_state.df = df
            reset_analysis(keep_data=True)
            st.rerun()

if st.sidebar.button("载入示例数据", key="load_example"):
    example = ROOT / "旧项目" / "data" / "test" / "credit_risk_numeric.csv"
    if example.exists():
        load_path(example)
    else:
        st.sidebar.error("示例数据不存在。")

if st.session_state.df is not None:
    df = st.session_state.df
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**当前数据**：{df.shape[0]:,} 行 × {df.shape[1]} 列")
    st.sidebar.caption(Path(st.session_state.data_path).name if st.session_state.data_path else "")
    if st.sidebar.button("重新选择目标", key="reset_target"):
        reset_analysis(keep_data=True)
        st.rerun()
    if st.sidebar.button("换一份数据", key="reset_data"):
        reset_analysis(keep_data=False)
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.toggle(
    "使用 AI（agent1 + agent4）",
    key="use_llm",
    disabled=not is_configured(),
)
if not is_configured():
    st.sidebar.caption("未检测到 Key：将只用规则选方法、模板写解释。")
else:
    st.sidebar.caption("AI 只在白名单内选方法、写解释；计算仍由代码完成。")

st.sidebar.markdown("---")
st.sidebar.markdown(
    '<span class="pill">当前开放</span> 比较 → 两组均值差异<br>'
    '<span class="pill">即将支持</span> 波动、构成、关系、比例、质量',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- landing
if st.session_state.df is None:
    st.markdown(
        """
        <div class="hero">
          <h1>统计检验助手</h1>
          <p>上传二分类截面数据，选意图和变量，系统自动匹配检验任务，给出方法、前提、结果、效应量和可复现的证据包。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    cards = [
        ("比较", "这两组有差别吗", "均值 / 波动"),
        ("关系", "这两个变量有关系吗", "相关 / 关联"),
        ("比例与风险", "比例 / 坏率是多少", "单组 / 两组"),
        ("质量", "数据本身有没有问题", "缺失 / 重复 / 异常"),
    ]
    for col, (title, question, detail) in zip(cols, cards):
        with col:
            st.markdown(f"### {title}")
            st.caption(question)
            st.markdown(f'<span class="muted">{detail}</span>', unsafe_allow_html=True)
    st.info("先上传 CSV 或载入示例数据。当前版本只开放“比较 → 两组均值差异”。")
    st.stop()

df = st.session_state.df

# ---------------------------------------------------------------- target
if st.session_state.context is None:
    st.markdown("## ① 确认目标变量")
    st.caption("目标必须是二分类；正类通常是坏客户、违约或事件发生。")
    st.dataframe(df.head(8), width="stretch")
    candidates = _binary_candidates(df)
    if not candidates:
        st.error("没有找到二分类目标列。本期只支持二分类目标。")
        st.stop()
    c1, c2 = st.columns(2)
    with c1:
        target = st.selectbox("目标列", candidates, key="target_select")
    values = df[target].dropna().unique().tolist()
    default_index = values.index(1) if 1 in values else 0
    with c2:
        positive = st.selectbox(
            "正类取值", values, index=default_index,
            format_func=lambda value: str(value), key="positive_select",
        )
    st.caption(f"目标列取值：{[str(value) for value in values]}")
    if st.button("确认目标，进入检验", type="primary", key="confirm_target"):
        try:
            with st.spinner("正在读取数据画像…"):
                context = build_context(
                    df, st.session_state.data_path, target, positive, SentinelConfig()
                )
        except (DataLayerError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state.context = context
            st.session_state.target = target
            st.session_state.positive = positive
            st.rerun()
    st.stop()

context = st.session_state.context
target = st.session_state.target
positive = st.session_state.positive

# ---------------------------------------------------------------- intent
if st.session_state.intent is None:
    st.markdown("## ② 选择意图")
    st.caption("先选你想回答的问题；方法由系统匹配，不需要自己选检验。")
    cols = st.columns(4)
    with cols[0]:
        st.markdown("### 比较")
        st.caption("这两组有差别吗")
        if st.button("进入比较", type="primary", key="intent_compare"):
            st.session_state.intent = "compare"
            st.rerun()
    with cols[1]:
        st.markdown("### 关系")
        st.caption("这两个变量有关系吗")
        st.button("即将支持", disabled=True, key="intent_relation")
    with cols[2]:
        st.markdown("### 比例与风险")
        st.caption("比例 / 坏率是多少")
        st.button("即将支持", disabled=True, key="intent_proportion")
    with cols[3]:
        st.markdown("### 质量")
        st.caption("数据本身有没有问题")
        st.button("即将支持", disabled=True, key="intent_quality")
    st.info("当前版本先打通“比较 → 两组均值差异”；其余意图在后续版本开放。")
    st.stop()

# ---------------------------------------------------------------- select
if st.session_state.group is None or st.session_state.variable is None:
    st.markdown("## ③ 选择变量")
    st.caption("分组默认是目标变量，可以换成其他二分类列；被检验变量需要是连续或计数列。")
    group_candidates = [item for item in context.group_candidates if item["allowed_for_mean"]]
    if not group_candidates:
        st.error("没有可用的二分类分组列。")
        st.stop()
    group_labels = {
        f"{item['column']}（{item['type']}，{item['n_levels']} 组）": item["column"]
        for item in group_candidates
    }
    default_group = target if target in [item["column"] for item in group_candidates] else None
    group_label = st.selectbox(
        "分组变量", list(group_labels.keys()),
        index=list(group_labels.values()).index(default_group) if default_group else 0,
        key="group_select",
    )
    group = group_labels[group_label]

    variable_candidates = [
        profile for profile in context.columns
        if profile.inferred_type in {"continuous", "count"}
        and not profile.is_id_candidate and not profile.is_constant
        and profile.name not in {group, target}
    ]
    if not variable_candidates:
        st.error("没有可用的连续变量。")
        st.stop()
    variable_labels = {
        f"{profile.name}（{profile.inferred_type}，缺失 {profile.missing_rate:.1%}）": profile.name
        for profile in variable_candidates
    }
    variable_label = st.selectbox("被检验变量", list(variable_labels.keys()), key="variable_select")
    variable = variable_labels[variable_label]

    st.radio(
        "比较方面", ["平均水平（均值）"], index=0, key="aspect_select",
        help="波动大小将在下一版开放。",
    )
    st.caption("分组顺序：正类组在前；结果页会显示原始标签和方向。")

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("下一步：确认", type="primary", key="confirm_columns"):
            st.session_state.group = group
            st.session_state.variable = variable
            st.session_state.prepared = None
            st.rerun()
    with c2:
        if st.button("返回意图", key="back_intent"):
            st.session_state.intent = None
            st.session_state.prepared = None
            st.rerun()
    st.stop()

group = st.session_state.group
variable = st.session_state.variable

# ---------------------------------------------------------------- prepare + confirm
if st.session_state.result is None:
    if st.session_state.prepared is not None:
        prepared = st.session_state.prepared
        st.markdown("## ④ 确认检验方案")
        st.caption("系统已选好方法；你只需要处理下面的警示，确认后开始计算。")

        if prepared.block_reason or prepared.method is None:
            st.error(f"本次检验已阻断：{prepared.block_reason or '当前检验不可执行'}")
            if st.button("返回修改", key="back_prepare_blocked"):
                st.session_state.prepared = None
                st.rerun()
            st.stop()

        method = prepared.method
        st.markdown(f"**本次将使用：{METHOD_LABELS.get(method.method, method.method)}**")
        st.caption(f"理由：{method.why}")
        if prepared.bootstrap_B:
            resolution = 1.0 / (prepared.bootstrap_B + 1)
            st.caption(
                f"B={prepared.bootstrap_B}（{prepared.bootstrap_source}）；"
                f"置换 p 值分辨率约 {resolution:.4f}。"
            )

        all_checked, give_up, user_choices = _render_warnings(prepared)
        if give_up and method.method == "permutation_mean":
            st.info("已选择放弃置换：本次将改用 Welch t 快速查看结果；偏度/离群风险仍在。")

        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("开始计算", type="primary", key="run_mean", disabled=not all_checked):
                try:
                    prepared.method = apply_permutation_choice(prepared, give_up)
                    progress = st.progress(0.0, text="准备计算…")

                    def _on_progress(stage: str, done: int, total: int) -> None:
                        label = {"permutation": "置换检验", "bootstrap": "bootstrap"}.get(stage, stage)
                        progress.progress(
                            min(done / max(total, 1), 1.0),
                            text=f"{label} {done}/{total}",
                        )

                    with st.spinner("正在计算检验、效应量与证据包…"):
                        result = execute_mean_diff(
                            prepared,
                            progress_callback=_on_progress,
                            user_choices=user_choices,
                        )
                        out_dir = ROOT / "output" / "ui_runs" / f"{datetime.now():%Y%m%d-%H%M%S}_mean_diff"
                        paths = write_evidence(result, out_dir)
                    progress.progress(1.0, text="完成")
                except (DataLayerError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    st.session_state.result = result
                    st.session_state.evidence_paths = paths
                    st.rerun()
        with c2:
            if st.button("返回修改", key="back_prepare"):
                st.session_state.prepared = None
                st.rerun()
        st.stop()

    st.markdown("## ④ 检查前提并匹配方法")
    st.caption("先做前提检查和方法匹配，确认方案后再计算。")

    group_profile = next((p for p in context.columns if p.name == group), None)
    variable_profile = next((p for p in context.columns if p.name == variable), None)
    with st.expander("数据提示", expanded=False):
        try:
            preview_flow = build_sample_flow(df, target, group, variable, SentinelConfig())
            st.markdown(
                f"**分析样本**：{preview_flow.n_analysis:,} / {preview_flow.n_total:,}；"
                f"哨兵码排除 {preview_flow.excluded_sentinel:,} 行。"
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"样本口径预览失败：{exc}")
        group_type = group_profile.inferred_type if group_profile else "—"
        variable_type = variable_profile.inferred_type if variable_profile else "—"
        missing_text = f"{variable_profile.missing_rate:.1%}" if variable_profile else "—"
        st.markdown(
            f"**分组**：{group}（{group_type}）；"
            f"**变量**：{variable}（{variable_type}，缺失 {missing_text}）"
        )
        st.caption("选择提示：无")

    st.caption("先匹配方法；确认页会展示方法、B 和分析前警示。")
    if st.button("检查前提并匹配方法", type="primary", key="prepare_mean"):
        try:
            with st.spinner("正在检查前提、匹配方法…"):
                sample_flow = build_sample_flow(df, target, group, variable, SentinelConfig())
                independence = detect_independence(df, context, "assumed")
                options = MeanOptions(
                    seed=42, use_llm=bool(st.session_state.use_llm)
                )
                prepared = prepare_mean_diff(
                    df, context, group, variable, sample_flow, independence, options
                )
        except (DataLayerError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state.prepared = prepared
            st.rerun()
    if st.button("返回选列", key="back_columns"):
        st.session_state.group = None
        st.session_state.variable = None
        st.session_state.prepared = None
        st.rerun()
    st.stop()

result = st.session_state.result
facts = result.facts
g1, g2 = facts["group1"], facts["group2"]

# ---------------------------------------------------------------- result
st.markdown("## ⑤ 检验结果")
if result.status == "verified":
    st.success("verified：结果已通过不变量自检，可进入证据包。")
elif result.status == "blocked":
    st.warning("blocked：检验被前提检查阻断或样本量不足；描述统计仍可参考。")
else:
    st.error(f"{result.status}：请查看不变量或错误信息。")

m = st.columns(6)
m[0].metric(f"{g1['label']} 均值", f"{g1['mean']:.4g}" if g1["mean"] is not None else "—")
m[1].metric(f"{g2['label']} 均值", f"{g2['mean']:.4g}" if g2["mean"] is not None else "—")
if result.result:
    estimate = result.result.estimate
    p_value = result.result.p_value
    m[2].metric("均值差", "—" if estimate is None else f"{estimate:.4g}")
    m[3].metric(
        "p 值",
        "—" if p_value is None else ("<0.001" if p_value < 0.001 else f"{p_value:.4g}"),
    )
    effect_map = {item.name: item for item in result.result.effect_sizes}
    m[4].metric("Hedges' g", f"{effect_map['hedges_g'].value:.3f}" if "hedges_g" in effect_map and effect_map["hedges_g"].value is not None else "—")
    m[5].metric("AUC", f"{effect_map['auc'].value:.3f}" if "auc" in effect_map and effect_map["auc"].value is not None else "—")
else:
    m[2].metric("均值差", "—")
    m[3].metric("p 值", "—")
    m[4].metric("Hedges' g", "—")
    m[5].metric("AUC", "—")

bootstrap_B = getattr(result.result, "bootstrap_B", None) if result.result else None
bootstrap_source = getattr(result.result, "bootstrap_source", None) if result.result else None
p_resolution = getattr(result.result, "p_resolution", None) if result.result else None
if bootstrap_B is not None:
    b_text = f"B={bootstrap_B}（{bootstrap_source}）"
    if p_resolution:
        b_text += f"；置换 p 值分辨率约 {p_resolution:.4f}"
    st.caption(b_text)

tabs = st.tabs(["结果", "前提", "口径", "方法与证据"])

with tabs[0]:
    st.markdown("### 描述统计")
    desc_rows = []
    for group_item in (g1, g2):
        desc_rows.append({
            "组": group_item["label"],
            "n": group_item["n"],
            "均值": group_item["mean"],
            "中位数": group_item["median"],
            "SD": group_item["sd"],
            "Q1": group_item["q1"],
            "Q3": group_item["q3"],
            "偏度": group_item["skewness"],
            "离群率": group_item["outlier_rate"],
        })
    st.dataframe(pd.DataFrame(desc_rows), width="stretch", hide_index=True)

    if result.blocks.get("test"):
        test = result.blocks["test"]
        st.markdown("### 检验结果")
        st.dataframe(pd.DataFrame([{
            "方法": test["method"],
            "统计量": test["statistic"],
            "自由度": test["df"],
            "p 值": test["p_value"],
            "判定": test["decision"],
            "方法来源": test["method_source"],
        }]), width="stretch", hide_index=True)
        st.caption(test.get("why", ""))

    if result.result:
        st.markdown("### 效应量")
        st.dataframe(pd.DataFrame([{
            "效应量": item.name,
            "值": item.value,
            "CI 下限": item.ci_low,
            "CI 上限": item.ci_high,
            "说明": item.note,
        } for item in result.result.effect_sizes]), width="stretch", hide_index=True)

    st.markdown("### 结论")
    st.info(result.explanation.get("text", ""))
    st.caption(f"解释来源：{result.explanation.get('source', 'template')}")
    st.markdown("### 结论边界")
    for item in result.blocks.get("boundary", []):
        st.markdown(f"- {item}")

with tabs[1]:
    st.markdown("### 前提检查")
    st.dataframe(pd.DataFrame([{
        "前提": item.name,
        "判定": item.verdict,
        "处理": item.handling,
        "事实": json.dumps(item.fact, ensure_ascii=False, default=str),
    } for item in result.preconditions]), width="stretch", hide_index=True)
    st.markdown("### 不变量自检")
    if result.invariants:
        st.dataframe(pd.DataFrame([{
            "场景": item.id,
            "结果": "通过" if item.passed else "失败",
            "详情": item.detail,
        } for item in result.invariants]), width="stretch", hide_index=True)
    else:
        st.caption("本次未运行不变量。")

with tabs[2]:
    st.markdown("### 样本口径")
    flow = result.sample_flow
    st.dataframe(pd.DataFrame([{
        "总行数": flow.n_total,
        "目标缺失排除": flow.excluded_target_missing,
        "分组缺失排除": flow.excluded_group_missing,
        "变量缺失排除": flow.excluded_variable_missing,
        "哨兵码排除": flow.excluded_sentinel,
        "分析样本": flow.n_analysis,
    }]), width="stretch", hide_index=True)
    st.json({"group_n": flow.group_n, "missing_rates": flow.missing_rates,
             "sentinel_rates": flow.sentinel_rates})
    st.markdown("### 独立性信号")
    st.json({
        "id_column_candidates": result.independence.id_column_candidates,
        "id_duplicate_rate": result.independence.id_duplicate_rate,
        "time_column_candidates": result.independence.time_column_candidates,
        "paired_column_candidates": result.independence.paired_column_candidates,
        "user_confirmation": result.independence.user_confirmation,
        "warnings": result.independence.warnings,
    })

with tabs[3]:
    st.markdown("### 方法与参数")
    if result.method:
        st.write({
            "method": result.method.method,
            "source": result.method.source,
            "params": result.method.params,
            "deviation_reason": result.method.deviation_reason,
        })
        st.caption(result.method.why)
    st.caption(f"执行来源：{result.execution_source}")
    if result.execution_source == "fallback":
        st.warning("adapter 异常，已使用内置最小实现；效应量 CI 未计算。")
    st.markdown("### 证据包")
    st.json({
        "card_id": result.card_id,
        "card_version": result.card_version,
        "status": result.status,
        "execution_source": result.execution_source,
        "data_fingerprint": result.context.data_fingerprint,
        "seed": result.seed,
        "code_version": result.code_version,
        "timestamp": result.timestamp,
    })
    paths = st.session_state.evidence_paths or {}
    if paths.get("report") and Path(paths["report"]).exists():
        st.download_button(
            "下载 Markdown 报告",
            Path(paths["report"]).read_bytes(),
            file_name="report.md",
            mime="text/markdown",
            key="download_report",
        )
    if paths.get("evidence") and Path(paths["evidence"]).exists():
        st.download_button(
            "下载证据包 JSON",
            Path(paths["evidence"]).read_bytes(),
            file_name="evidence.json",
            mime="application/json",
            key="download_evidence",
        )

st.markdown("---")
c1, c2 = st.columns(2)
with c1:
    if st.button("再做一个检验", type="primary", key="again"):
        st.session_state.group = None
        st.session_state.variable = None
        st.session_state.result = None
        st.session_state.evidence_paths = None
        st.rerun()
with c2:
    if st.button("换一份数据", key="new_data"):
        reset_analysis(keep_data=False)
        st.rerun()
