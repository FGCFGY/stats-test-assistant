# -*- coding: utf-8 -*-
"""统计检验助手 · 第一张切片的网页入口（Streamlit）。"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stat_agent.agents import agent_type_suggest  # noqa: E402
from stat_agent.data_layer import (  # noqa: E402
    DataLayerError,
    build_context,
    build_sample_flow,
    count_duplicate_rows,
    detect_independence,
    drop_duplicate_rows,
    load_csv,
)
from stat_agent.evidence import write_evidence  # noqa: E402
from stat_agent.fragility import build_flip_matrix, evaluate_at_alpha  # noqa: E402
from stat_agent.llm_client import is_configured  # noqa: E402
from stat_agent.mean_card import (  # noqa: E402
    METHOD_LABELS,
    MeanOptions,
    apply_permutation_choice,
    build_method_runs,
    execute_mean_diff,
    prepare_mean_diff,
)
from stat_agent.panel import (  # noqa: E402
    MEAN_DIFF_PANEL_SPEC,
    PanelCaliber,
    build_panel_run,
    build_panel_sample,
)

PANEL_SPEC = MEAN_DIFF_PANEL_SPEC
from stat_agent.models import (  # noqa: E402
    AlphaMethodDecision,
    FragilityReport,
    MethodRun,
    SentinelConfig,
)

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
    "raw_df": None,
    "duplicate_count": 0,
    "duplicate_removed": False,
    "dedup_mode": "剔除重复行",
    "duplicate_id_column": "无 ID 列（按全部列判断）",
    "applied_dedup_mode": "剔除重复行",
    "applied_duplicate_id_column": "无 ID 列（按全部列判断）",
    "context": None,
    "target": None,
    "positive": None,
    "intent": None,
    "group": None,
    "variable": None,
    "prepared": None,
    "result": None,
    "fragility": None,
    "panel_caliber": PANEL_SPEC.default_caliber,
    "panel_sample": None,
    "panel_run": None,
    "evidence_paths": None,
    "use_llm": is_configured(),
    "sentinel_config": SentinelConfig(),
    "sentinel_enabled": False,
    "sentinel_text": "96,98,-1,0",
    "sentinel_overrides_text": "{}",
    "type_overrides": {},
    "type_override_sources": {},
    "type_suggestions": {},
    "type_suggest_message": "",
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def _clear_panel_state() -> None:
    st.session_state.panel_caliber = PANEL_SPEC.default_caliber
    st.session_state.panel_sample = None
    st.session_state.panel_run = None


def _apply_duplicate_settings(
    raw_df: pd.DataFrame, mode: str, id_column: str | None
) -> tuple[pd.DataFrame, int, int]:
    """按用户选择去重；返回清理后数据、删除行数、当前口径下的重复行数。"""
    ignore = [id_column] if id_column is not None else None
    duplicate_count = count_duplicate_rows(raw_df, ignore)
    if mode == "保留重复行":
        return raw_df.copy(), 0, duplicate_count
    cleaned, removed = drop_duplicate_rows(raw_df, ignore)
    return cleaned, removed, duplicate_count


def _set_loaded_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    st.session_state.raw_df = raw_df
    st.session_state.duplicate_id_column = "无 ID 列（按全部列判断）"
    mode = str(st.session_state.get("dedup_mode", "剔除重复行"))
    cleaned, removed, duplicate_count = _apply_duplicate_settings(
        raw_df, mode, None
    )
    st.session_state.df = cleaned
    st.session_state.duplicate_count = duplicate_count
    st.session_state.duplicate_removed = removed > 0
    st.session_state.applied_dedup_mode = mode
    st.session_state.applied_duplicate_id_column = "无 ID 列（按全部列判断）"
    return cleaned


def _applied_dedup_kwargs() -> dict:
    """把已应用的去重口径传给 build_context，避免记录未提交的控件状态。"""
    mode = str(st.session_state.get("applied_dedup_mode", "剔除重复行"))
    id_label = st.session_state.get(
        "applied_duplicate_id_column", "无 ID 列（按全部列判断）"
    )
    count = int(st.session_state.get("duplicate_count", 0))
    raw_df = st.session_state.get("raw_df")
    return {
        "dedup_mode": "drop" if mode == "剔除重复行" else "keep",
        "duplicate_id_column": (
            None if str(id_label).startswith("无 ID 列") else str(id_label)
        ),
        "excluded_duplicates": count if mode == "剔除重复行" else 0,
        "n_total_raw": len(raw_df) if raw_df is not None else None,
    }


def _fmt_num(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(number) or np.isinf(number):
        return "—"
    return f"{number:.{digits}g}"


def _decision_label(decision: str) -> str:
    return {
        "reject": "拒绝 H0",
        "not_reject": "不拒绝 H0",
        "unavailable": "无法判定",
    }.get(decision, decision)


def _method_change_note(method: MethodRun) -> str:
    if method.is_main:
        return "—"
    return {
        "welch_t": "不要求方差齐",
        "student_t": "要求方差齐",
        "permutation_mean": "用交换性替代正态近似",
    }.get(method.method_id, "作为对照方法")


def _chart_domain(
    fragility: FragilityReport, evaluation
) -> tuple[float, float]:
    values: list[float] = []
    for method, decision in zip(fragility.methods, evaluation.methods):
        if method.estimate is not None:
            values.append(float(method.estimate))
        if decision.critical_low is not None:
            values.append(float(decision.critical_low))
        if decision.critical_high is not None:
            values.append(float(decision.critical_high))
        if method.null_values:
            values.extend([float(min(method.null_values)), float(max(method.null_values))])
    if not values:
        return -1.0, 1.0
    low, high = min(values), max(values)
    pad = max((high - low) * 0.12, 0.1)
    return low - pad, high + pad


def _axis() -> alt.Axis:
    return alt.Axis(
        title="均值差（H0 下）",
        titleFontSize=9,
        labelFontSize=8,
        tickCount=3,
    )


def _null_chart(
    method: MethodRun, decision: AlphaMethodDecision, domain: tuple[float, float]
) -> alt.Chart | None:
    if method.null_kind == "t":
        if method.standard_error is None or method.df is None or method.standard_error <= 0:
            return None
        grid = np.linspace(domain[0], domain[1], 220)
        density = sps.t.pdf(grid / method.standard_error, method.df) / method.standard_error
        frame = pd.DataFrame({"x": grid, "density": density})
        low = decision.critical_low if decision.critical_low is not None else domain[0]
        high = decision.critical_high if decision.critical_high is not None else domain[1]
        layers = []
        for subset, color, opacity in (
            (frame[frame.x <= low], "#B5473C", 0.2),
            (frame[(frame.x >= low) & (frame.x <= high)], "#1F4E79", 0.12),
            (frame[frame.x >= high], "#B5473C", 0.2),
        ):
            if subset.empty:
                continue
            layers.append(
                alt.Chart(subset)
                .mark_area(color=color, opacity=opacity)
                .encode(
                    x=alt.X("x:Q", scale=alt.Scale(domain=domain), axis=_axis()),
                    y=alt.Y("density:Q", axis=None),
                )
            )
        critical_values = [
            value for value in (decision.critical_low, decision.critical_high)
            if value is not None
        ]
        if critical_values:
            layers.append(
                alt.Chart(pd.DataFrame({"x": critical_values}))
                .mark_rule(color="#B5473C", strokeDash=[4, 4])
                .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)))
            )
        if method.estimate is not None:
            layers.append(
                alt.Chart(pd.DataFrame({"x": [method.estimate]}))
                .mark_rule(color="#17212B", strokeWidth=2)
                .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)))
            )
        if not layers:
            return None
        return alt.layer(*layers).properties(
            height=150,
            title=alt.TitleParams(text="H0 零分布（理论）", fontSize=10, anchor="start"),
        )

    if method.null_kind == "permutation" and method.null_values:
        values = np.asarray(method.null_values, dtype=float)
        counts, edges = np.histogram(values, bins=30)
        centers = (edges[:-1] + edges[1:]) / 2
        frame = pd.DataFrame({"x": centers, "count": counts})
        low = decision.critical_low if decision.critical_low is not None else domain[0]
        high = decision.critical_high if decision.critical_high is not None else domain[1]
        frame["reject"] = (frame.x < low) | (frame.x > high)
        layers = [
            alt.Chart(frame)
            .mark_bar()
            .encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=domain), axis=_axis()),
                y=alt.Y("count:Q", axis=None),
                color=alt.condition(
                    alt.datum.reject, alt.value("#B5473C"), alt.value("#8FB3D9")
                ),
                opacity=alt.value(0.75),
            )
        ]
        critical_values = [
            value for value in (decision.critical_low, decision.critical_high)
            if value is not None
        ]
        if critical_values:
            layers.append(
                alt.Chart(pd.DataFrame({"x": critical_values}))
                .mark_rule(color="#B5473C", strokeDash=[4, 4])
                .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)))
            )
        if method.estimate is not None:
            layers.append(
                alt.Chart(pd.DataFrame({"x": [method.estimate]}))
                .mark_rule(color="#17212B", strokeWidth=2)
                .encode(x=alt.X("x:Q", scale=alt.Scale(domain=domain)))
            )
        return alt.layer(*layers).properties(
            height=150,
            title=alt.TitleParams(text="H0 零分布（模拟）", fontSize=10, anchor="start"),
        )
    return None


def _render_method_card(
    method: MethodRun, decision: AlphaMethodDecision, domain: tuple[float, float]
) -> None:
    with st.container(border=True):
        if method.is_main:
            st.markdown(
                f"#### {method.label} "
                "<span style='background:#E8F0F7;color:#1F4E79;"
                "padding:2px 8px;border-radius:999px;font-size:11px;'>"
                "主结论采用的方法</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"#### {method.label} "
                "<span style='background:#EEF2F6;color:#5B6B7C;"
                "padding:2px 8px;border-radius:999px;font-size:11px;'>"
                "对照</span>",
                unsafe_allow_html=True,
            )

        st.caption("前提假设")
        for condition in method.preconditions:
            label = f"{condition.name}：{condition.detail}"
            if condition.status == "fail":
                st.error(label)
            elif condition.status == "warn":
                st.warning(label)
            elif condition.status == "not_applicable":
                st.caption(f"— {label}")
            else:
                st.caption(f"✓ {label}")

        st.markdown("**H0：**两组均值相等（差值为 0）")
        st.markdown(f"**结论：**{_decision_label(decision.decision)}")

        c1, c2 = st.columns(2)
        c1.metric("均值差", _fmt_num(method.estimate))
        c2.metric("p 值", _fmt_num(method.p_value))
        if method.ci_low is not None and method.ci_high is not None:
            st.caption(
                f"95% 不确定性范围：[{_fmt_num(method.ci_low)}, {_fmt_num(method.ci_high)}]"
            )
        st.caption(f"翻转点：p = {_fmt_num(method.p_value)}")

        chart = _null_chart(method, decision, domain)
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        else:
            st.caption("零分布不可用。")

        st.caption(f"与默认方法相比：{_method_change_note(method)}")


def _reset_sentinel_settings() -> None:
    """换数据时关闭并清空哨兵码，避免把上一个业务域的口径带到新数据。"""
    st.session_state.sentinel_config = SentinelConfig()
    st.session_state.sentinel_enabled = False
    st.session_state.sentinel_text = "96,98,-1,0"
    st.session_state.sentinel_overrides_text = "{}"


def _init_context(df: pd.DataFrame, path: str) -> bool:
    """用默认目标建立上下文，目标标记为未确认。"""
    try:
        context = build_context(
            df,
            path,
            None,
            None,
            st.session_state.sentinel_config,
            target_confirmed=False,
            type_overrides=st.session_state.type_overrides,
            type_override_sources=st.session_state.type_override_sources,
            **_applied_dedup_kwargs(),
        )
    except (DataLayerError, ValueError) as exc:
        st.sidebar.error(str(exc))
        return False
    st.session_state.context = context
    st.session_state.target = context.target.column
    st.session_state.positive = context.target.positive_value
    return True


def _refresh_context(df: pd.DataFrame) -> bool:
    """数据预处理后，用当前目标/正类/哨兵/类型设置重建上下文。"""
    target = st.session_state.target
    positive = st.session_state.positive
    try:
        context = build_context(
            df,
            st.session_state.data_path,
            target,
            positive,
            st.session_state.sentinel_config,
            target_confirmed=target is not None,
            type_overrides=st.session_state.type_overrides,
            type_override_sources=st.session_state.type_override_sources,
            **_applied_dedup_kwargs(),
        )
    except (DataLayerError, ValueError) as exc:
        st.sidebar.error(str(exc))
        return False
    st.session_state.context = context
    st.session_state.target = context.target.column
    st.session_state.positive = context.target.positive_value
    return True


def reset_analysis(keep_data: bool = True) -> None:
    st.session_state.context = None
    st.session_state.target = None
    st.session_state.positive = None
    st.session_state.intent = None
    st.session_state.group = None
    st.session_state.variable = None
    st.session_state.prepared = None
    st.session_state.result = None
    st.session_state.fragility = None
    _clear_panel_state()
    st.session_state.evidence_paths = None
    st.session_state.type_overrides = {}
    st.session_state.type_suggestions = {}
    st.session_state.type_suggest_message = ""
    st.session_state.type_override_sources = {}
    for key in (
        "group_select", "variable_select", "aspect_select",
        "type_editor", "settings_target", "settings_positive",
    ):
        st.session_state.pop(key, None)
    if not keep_data:
        st.session_state.df = None
        st.session_state.raw_df = None
        st.session_state.duplicate_count = 0
        st.session_state.duplicate_removed = False
        st.session_state.applied_dedup_mode = "剔除重复行"
        st.session_state.applied_duplicate_id_column = "无 ID 列（按全部列判断）"
        st.session_state.data_path = None
        st.session_state.upload_signature = None


def load_path(path: str | Path) -> None:
    try:
        df, _ = load_csv(path)
    except DataLayerError as exc:
        st.sidebar.error(str(exc))
        return
    st.session_state.data_path = str(path)
    st.session_state.upload_signature = f"path:{path}"
    reset_analysis(keep_data=True)
    _reset_sentinel_settings()
    cleaned = _set_loaded_data(df)
    _init_context(cleaned, str(path))
    st.rerun()


def _binary_candidates(df: pd.DataFrame) -> list[str]:
    return [str(col) for col in df.columns if df[col].dropna().nunique() == 2]


def _type_payload(df: pd.DataFrame, profiles) -> list[dict]:
    """给类型识别模型的最小信息：不发全量数据，只发样例和统计量。"""
    payload: list[dict] = []
    for item in profiles:
        samples = [
            str(value)[:40]
            for value in df[item.name].dropna().unique()[:5]
        ]
        payload.append({
            "column": item.name,
            "dtype": item.dtype_raw,
            "auto_type": item.auto_type,
            "n_unique": item.n_unique,
            "missing_rate": item.missing_rate,
            "sample_values": samples,
        })
    return payload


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

    pending = [item for item in warnings if item["kind"] != "info"]
    if not pending:
        with st.expander(f"分析前提示信息（{len(warnings)} 条，无需确认）", expanded=False):
            for item in warnings:
                st.markdown(f"**{item['title']}**（{item['status']}）")
                st.caption(item["message"])
        return True, False, {}

    all_checked = True
    give_up = False
    choices: dict = {}
    with st.expander(f"分析前警示信息（{len(pending)} 类待处理）", expanded=True):
        for item in warnings:
            st.markdown(f"**{item['title']}**（{item['status']}）")
            if item["kind"] == "info":
                st.caption(item["message"])
                continue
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


@st.dialog("这个任务需要确认目标变量")
def _target_dialog() -> None:
    df = st.session_state.df
    candidates = _binary_candidates(df)
    current = st.session_state.target
    target_index = candidates.index(current) if current in candidates else 0
    target = st.selectbox("目标变量", candidates, index=target_index, key="dialog_target")
    values = df[target].dropna().unique().tolist()
    current_positive = st.session_state.positive
    positive_index = (
        values.index(current_positive)
        if current_positive in values
        else (values.index(1) if 1 in values else 0)
    )
    positive = st.selectbox(
        "正类",
        values,
        index=positive_index,
        format_func=lambda value: str(value),
        key="dialog_positive",
    )
    st.caption("正式版 UI 设计为自动弹出左侧边栏；当前版本用弹窗模拟。")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("确认并使用", type="primary", key="dialog_confirm"):
            try:
                context = build_context(
                    df,
                    st.session_state.data_path,
                    target,
                    positive,
                    st.session_state.sentinel_config,
                    target_confirmed=True,
                    type_overrides=st.session_state.type_overrides,
                    type_override_sources=st.session_state.type_override_sources,
                    **_applied_dedup_kwargs(),
                )
            except (DataLayerError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.session_state.context = context
                st.session_state.target = context.target.column
                st.session_state.positive = context.target.positive_value
                st.session_state.group = None
                st.session_state.variable = None
                st.session_state.prepared = None
                st.session_state.result = None
                st.session_state.fragility = None
                for key in (
                    "group_select", "variable_select", "aspect_select",
                    "settings_target", "settings_positive",
                ):
                    st.session_state.pop(key, None)
                st.rerun()
    with c2:
        if st.button("取消", key="dialog_cancel"):
            st.session_state.intent = None
            st.rerun()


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
            reset_analysis(keep_data=True)
            _reset_sentinel_settings()
            cleaned = _set_loaded_data(df)
            _init_context(cleaned, str(out_path))
            st.rerun()

if st.sidebar.button("载入示例数据", key="load_example"):
    example = ROOT / "examples" / "credit_risk_numeric.csv"
    if example.exists():
        load_path(example)
    else:
        st.sidebar.error("示例数据不存在。")

if st.session_state.df is not None:
    df = st.session_state.df
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**当前数据**：{df.shape[0]:,} 行 × {df.shape[1]} 列")
    st.sidebar.caption(Path(st.session_state.data_path).name if st.session_state.data_path else "")
    if st.sidebar.button("换一份数据", key="reset_data"):
        reset_analysis(keep_data=False)
        st.rerun()

    st.sidebar.markdown("### 重复值处理")
    dedup_mode = st.sidebar.radio(
        "是否去重",
        ["剔除重复行", "保留重复行"],
        key="dedup_mode",
        help="先确认是否去重；如果去重，再选择用于判断重复的 ID 列。",
    )
    raw_df = st.session_state.raw_df if st.session_state.raw_df is not None else df
    id_options = ["无 ID 列（按全部列判断）"] + [str(column) for column in raw_df.columns]
    selected_id_label = st.sidebar.selectbox(
        "用于判断重复的 ID 列",
        id_options,
        key="duplicate_id_column",
        disabled=dedup_mode == "保留重复行",
        help="选择 ID 列会忽略该列后再判断重复；选择“无 ID 列”则所有列完全一致才算重复。",
    )
    selected_id = (
        None if selected_id_label.startswith("无 ID 列") else selected_id_label
    )
    full_duplicates = int(raw_df.duplicated().sum())
    if selected_id is not None:
        subset = [column for column in raw_df.columns if column != selected_id]
        selected_duplicates = (
            int(raw_df.duplicated(subset=subset).sum())
            if subset else max(len(raw_df) - 1, 0)
        )
    else:
        selected_duplicates = full_duplicates
    st.sidebar.caption(f"全列完全重复：{full_duplicates:,} 行")
    if selected_id is not None:
        st.sidebar.caption(f"忽略 `{selected_id}` 后重复：{selected_duplicates:,} 行")
    st.sidebar.caption(
        f"当前口径：{'剔除' if dedup_mode == '剔除重复行' else '保留'}重复行。"
    )
    if st.sidebar.button("应用重复值设置", key="apply_duplicate_settings"):
        try:
            if st.session_state.raw_df is None:
                st.session_state.raw_df = raw_df
            cleaned, removed, duplicate_count = _apply_duplicate_settings(
                raw_df, dedup_mode, selected_id
            )
        except (KeyError, ValueError) as exc:
            st.sidebar.error(str(exc))
        else:
            st.session_state.df = cleaned
            st.session_state.duplicate_count = duplicate_count
            st.session_state.duplicate_removed = removed > 0
            st.session_state.applied_dedup_mode = dedup_mode
            st.session_state.applied_duplicate_id_column = selected_id_label
            st.session_state.prepared = None
            st.session_state.result = None
            st.session_state.fragility = None
            st.session_state.evidence_paths = None
            if _refresh_context(cleaned):
                st.rerun()

    with st.sidebar.expander("分析设置", expanded=False):
        candidates = _binary_candidates(df)
        current_target = st.session_state.target
        confirmed = bool(
            st.session_state.context and st.session_state.context.target_confirmed
        )
        target_options = ["（使用默认目标）"] + candidates
        default_index = (
            target_options.index(current_target)
            if confirmed and current_target in target_options
            else 0
        )
        selected_target = st.selectbox(
            "目标变量",
            target_options,
            index=default_index,
            key="settings_target",
        )
        selected_positive = None
        if selected_target != "（使用默认目标）":
            values = df[selected_target].dropna().unique().tolist()
            current_positive = st.session_state.positive
            positive_index = (
                values.index(current_positive)
                if current_positive in values
                else (values.index(1) if 1 in values else 0)
            )
            selected_positive = st.selectbox(
                "正类",
                values,
                index=positive_index,
                format_func=lambda value: str(value),
                key="settings_positive",
            )

        sentinel_enabled = st.toggle(
            "启用哨兵码排除",
            key="sentinel_enabled",
            help="默认关闭。只有确认 0/96/98 等代码在本业务里表示缺失时才开启，避免误排除真实取值。",
        )
        sentinel_text = st.text_input(
            "自定义哨兵码（逗号分隔）",
            key="sentinel_text",
            disabled=not sentinel_enabled,
        )
        overrides_text = st.text_area(
            "列级哨兵码覆盖（JSON）",
            key="sentinel_overrides_text",
            height=68,
            disabled=not sentinel_enabled,
        )

        type_options = [
            "", "continuous", "count", "binary", "categorical",
            "ordinal", "id", "constant", "text", "datetime",
        ]
        profiles = st.session_state.context.columns if st.session_state.context else []
        if profiles:
            if st.button(
                "用 AI 识别类型",
                key="suggest_types",
                disabled=not is_configured(),
                help="只发列名和少量样例；结果填入“改为”列，检查后点“应用设置”才生效。",
            ):
                with st.spinner("模型正在识别列类型…"):
                    suggestions = agent_type_suggest(_type_payload(df, profiles))
                if suggestions is None:
                    st.warning("AI 识别失败，已保留自动类型；可以再试或手动修改。")
                else:
                    auto_types = {item.name: item.auto_type for item in profiles}
                    changes = {
                        name: value for name, value in suggestions.items()
                        if auto_types.get(name) != value
                    }
                    st.session_state.type_suggestions = changes
                    st.session_state.type_suggest_message = (
                        f"AI 建议修改 {len(changes)} 列，已填入“改为”列；检查后点“应用设置”生效。"
                        if changes else "AI 认为当前自动类型都合适。"
                    )
                    st.session_state.pop("type_editor", None)
                    st.rerun()
            if st.session_state.type_suggest_message:
                st.caption(st.session_state.type_suggest_message)
            elif not is_configured():
                st.caption("未配置 Key：类型识别不可用，可直接手动修改。")

        suggestions = st.session_state.type_suggestions
        type_frame = pd.DataFrame([
            {
                "列名": item.name,
                "自动类型": item.auto_type,
                "改为": item.user_override_type or suggestions.get(item.name, ""),
            }
            for item in profiles
        ])
        edited_types = type_frame
        if profiles:
            edited_types = st.data_editor(
                type_frame,
                width="stretch",
                hide_index=True,
                disabled=["列名", "自动类型"],
                column_config={
                    "改为": st.column_config.SelectboxColumn(
                        "改为", options=type_options, required=False
                    )
                },
                key="type_editor",
            )

        if st.button("应用设置", key="apply_data_settings"):
            try:
                if sentinel_enabled:
                    codes = tuple(
                        int(item.strip())
                        for item in sentinel_text.split(",")
                        if item.strip()
                    )
                    overrides = json.loads(overrides_text or "{}")
                    if not isinstance(overrides, dict):
                        raise ValueError("列级哨兵码覆盖必须是 JSON 对象。")
                    for key, value in overrides.items():
                        if isinstance(value, (int, float, str)):
                            overrides[key] = [value]
                        else:
                            overrides[key] = list(value)
                else:
                    codes, overrides = (), {}
                type_overrides = {
                    str(row["列名"]): str(row["改为"])
                    for _, row in edited_types.iterrows()
                    if str(row.get("改为", "")).strip()
                }
                suggestions = st.session_state.type_suggestions
                type_override_sources = {
                    name: ("llm" if suggestions.get(name) == value else "user")
                    for name, value in type_overrides.items()
                }
                sentinel = SentinelConfig(
                    global_codes=codes,
                    overrides=overrides,
                    enabled=sentinel_enabled,
                )
                target = (
                    None if selected_target == "（使用默认目标）" else selected_target
                )
                context = build_context(
                    df,
                    st.session_state.data_path,
                    target,
                    selected_positive,
                    sentinel,
                    target_confirmed=target is not None,
                    type_overrides=type_overrides,
                    type_override_sources=type_override_sources,
                    **_applied_dedup_kwargs(),
                )
            except (DataLayerError, ValueError, json.JSONDecodeError) as exc:
                st.error(str(exc))
            else:
                st.session_state.sentinel_config = sentinel
                st.session_state.type_overrides = type_overrides
                st.session_state.type_override_sources = type_override_sources
                st.session_state.type_suggestions = {}
                st.session_state.type_suggest_message = ""
                st.session_state.context = context
                st.session_state.target = context.target.column
                st.session_state.positive = context.target.positive_value
                st.session_state.group = None
                st.session_state.variable = None
                st.session_state.prepared = None
                st.session_state.result = None
                st.session_state.fragility = None
                st.session_state.evidence_paths = None
                for key in ("group_select", "variable_select", "aspect_select"):
                    st.session_state.pop(key, None)
                st.rerun()

    if st.session_state.context is not None:
        status_text = "已确认" if st.session_state.context.target_confirmed else "未确认"
        st.sidebar.caption(
            f"当前目标：{st.session_state.context.target.column}（{status_text}）"
        )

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

# ---------------------------------------------------------------- context
if st.session_state.context is None:
    st.error("当前数据没有可用的二分类目标；请在左侧“分析设置”里检查目标，或换一份数据。")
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
if st.session_state.result is None and st.session_state.prepared is None:
    if not context.target_confirmed:
        _target_dialog()
        st.stop()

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

    group_profile = next((p for p in context.columns if p.name == group), None)
    variable_profile = next((p for p in context.columns if p.name == variable), None)
    with st.expander("数据提示", expanded=False):
        try:
            preview_flow = build_sample_flow(
                df, target, group, variable, st.session_state.sentinel_config,
                **_applied_dedup_kwargs(),
            )
            if st.session_state.sentinel_config.enabled:
                sentinel_note = f"哨兵码排除 {preview_flow.excluded_sentinel:,} 行"
            else:
                sentinel_note = "哨兵码未启用"
            st.markdown(
                f"**分析样本**：{preview_flow.n_analysis:,} / {preview_flow.n_total:,}；"
                f"{sentinel_note}。"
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

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("下一步：确认方案", type="primary", key="prepare_mean"):
            try:
                with st.spinner("正在检查前提、匹配方法…"):
                    sample_flow = build_sample_flow(
                        df, target, group, variable, st.session_state.sentinel_config,
                        **_applied_dedup_kwargs(),
                    )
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
                st.session_state.group = group
                st.session_state.variable = variable
                st.session_state.prepared = prepared
                st.rerun()
    with c2:
        if st.button("返回意图", key="back_intent"):
            st.session_state.intent = None
            st.session_state.prepared = None
            st.rerun()
    st.stop()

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
                st.session_state.fragility = None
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
                        fragility = build_method_runs(prepared)
                        out_dir = ROOT / "output" / "ui_runs" / f"{datetime.now():%Y%m%d-%H%M%S}_mean_diff"
                        paths = write_evidence(result, out_dir)
                    progress.progress(1.0, text="完成")
                except (DataLayerError, ValueError) as exc:
                    st.error(str(exc))
                else:
                    _clear_panel_state()
                    st.session_state.result = result
                    st.session_state.fragility = fragility
                    st.session_state.evidence_paths = paths
                    st.rerun()
        with c2:
            if st.button("返回修改", key="back_prepare"):
                st.session_state.prepared = None
                st.session_state.group = None
                st.session_state.variable = None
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

tabs = st.tabs(["结果", "前提", "口径", "方法与证据", "稳健性"])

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
    if st.session_state.duplicate_count:
        duplicate_state = "已剔除" if st.session_state.duplicate_removed else "当前保留"
        st.caption(
            f"按当前重复判断口径检测到 {st.session_state.duplicate_count:,} 行重复；"
            f"{duplicate_state}。下方样本流以当前数据为起点。"
        )
    st.dataframe(pd.DataFrame([{
        "原始行数": flow.n_total_raw if flow.n_total_raw is not None else flow.n_total,
        "去重排除": flow.excluded_duplicates,
        "A 后行数": flow.n_total,
        "目标缺失排除": flow.excluded_target_missing,
        "分组缺失排除": flow.excluded_group_missing,
        "原生缺失排除": flow.excluded_variable_missing_native,
        "哨兵转缺失排除": flow.excluded_variable_missing_sentinel,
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

with tabs[4]:
    st.markdown("### 稳健性：结论脆弱性")
    st.warning("本页面仅供参考与提供思路，不作为任何可靠的统计结论来源。")
    fragility = st.session_state.fragility
    if fragility is None:
        st.info("当前没有稳健性结果；请先完成一次检验。")
    elif fragility.status == "blocked":
        st.warning(fragility.summary)
        for caveat in fragility.caveats:
            st.caption(f"- {caveat}")
    else:
        panel_caliber = st.session_state.panel_caliber or PANEL_SPEC.default_caliber
        panel_sample = st.session_state.panel_sample
        panel_run = st.session_state.panel_run

        st.markdown("**数据口径**")
        missing_options = {
            item.label: item.value for item in PANEL_SPEC.missing_options
        }
        outlier_options = {
            item.label: item.value for item in PANEL_SPEC.outlier_options
        }
        missing_values = list(missing_options.values())
        outlier_values = list(outlier_options.values())
        c1, c2 = st.columns(2)
        with c1:
            missing_label = st.selectbox(
                "缺失值口径",
                list(missing_options),
                index=(
                    missing_values.index(panel_caliber.missing)
                    if panel_caliber.missing in missing_values else 0
                ),
                help=PANEL_SPEC.caliber_help,
                key="panel_missing",
            )
        with c2:
            outlier_label = st.selectbox(
                "离群值口径",
                list(outlier_options),
                index=(
                    outlier_values.index(panel_caliber.outlier)
                    if panel_caliber.outlier in outlier_values else 0
                ),
                help=PANEL_SPEC.caliber_help,
                key="panel_outlier",
            )

        selected = PanelCaliber(
            missing=missing_options[missing_label],
            outlier=outlier_options[outlier_label],
        )
        both_changed = (
            selected.missing != PANEL_SPEC.default_caliber.missing
            and selected.outlier != PANEL_SPEC.default_caliber.outlier
        )
        c3, c4 = st.columns(2)
        with c3:
            if st.button(
                "应用口径",
                disabled=both_changed,
                key="apply_panel_caliber",
            ):
                if selected == PANEL_SPEC.default_caliber:
                    _clear_panel_state()
                    st.rerun()
                if (
                    st.session_state.prepared is None
                    or st.session_state.context is None
                    or st.session_state.group is None
                    or st.session_state.variable is None
                ):
                    st.error("当前没有可用的正式结果，无法应用口径。")
                else:
                    try:
                        with st.spinner("正在按新口径重算…"):
                            sample = build_panel_sample(
                                df,
                                st.session_state.context,
                                st.session_state.group,
                                st.session_state.variable,
                                st.session_state.prepared,
                                caliber=selected,
                                spec=PANEL_SPEC,
                            )
                            run = build_panel_run(sample, st.session_state.prepared)
                    except (DataLayerError, ValueError) as exc:
                        st.error(str(exc))
                    else:
                        st.session_state.panel_caliber = selected
                        st.session_state.panel_sample = sample
                        st.session_state.panel_run = run
                        st.rerun()
        with c4:
            if st.button("恢复主结论口径", key="restore_panel_caliber"):
                _clear_panel_state()
                st.rerun()

        if both_changed:
            st.warning("UI 第一版一次只允许改一个维度；组合口径留给演示模式。")
        if selected != panel_caliber:
            st.caption("有未应用的更改；点“应用口径”后生效。")
        if panel_run is None:
            st.caption("当前采用主结论口径")
        elif panel_sample is not None:
            st.caption(
                f"当前演示口径：n={panel_sample.n_after}；"
                f"填充 {panel_sample.imputed}；"
                f"离群剔除 {panel_sample.outliers_removed}；"
                f"缩尾 {panel_sample.outliers_winsorized}"
            )

        active = panel_run if panel_run is not None else fragility
        alpha = st.slider(
            "显著性水平 α",
            min_value=0.01,
            max_value=0.20,
            value=float(active.alpha),
            step=0.01,
            format="%.2f",
            key="fragility_alpha",
        )
        evaluation = evaluate_at_alpha(active, alpha)
        main_method = next((item for item in active.methods if item.is_main), None)
        st.info(evaluation.summary)
        st.caption("p 值固定；α 只改变拒绝域和结论。红色区域表示拒绝域。")
        if main_method is not None:
            st.caption(f"主方法：{main_method.label}")

        domain = _chart_domain(active, evaluation)
        columns = st.columns(3)
        for column, method, decision in zip(columns, active.methods, evaluation.methods):
            with column:
                _render_method_card(method, decision, domain)

        st.markdown("### 翻转矩阵")
        matrix = build_flip_matrix(active, [0.01, 0.05, 0.10, 0.15, 0.20])
        rows = []
        for row in matrix.rows:
            item = {"方法": row.label, "翻转点": _fmt_num(row.flip_point)}
            for alpha_value, decision_value in zip(matrix.alpha_grid, row.decisions):
                item[f"{alpha_value:.0%}"] = _decision_label(decision_value)
            rows.append(item)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(matrix.summary)
        for caveat in active.caveats:
            st.caption(f"- {caveat}")

st.markdown("---")
c1, c2 = st.columns(2)
with c1:
    if st.button("再做一个检验", type="primary", key="again"):
        st.session_state.group = None
        st.session_state.variable = None
        st.session_state.result = None
        st.session_state.fragility = None
        st.session_state.evidence_paths = None
        st.rerun()
with c2:
    if st.button("换一份数据", key="new_data"):
        reset_analysis(keep_data=False)
        st.rerun()
