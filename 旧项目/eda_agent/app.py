# -*- coding: utf-8 -*-
"""风控 EDA Agent · 入口骨架：上传 → 初检 → 表单 → 字段映射 → 方案 → 分析。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from eda_agent import (
    assist,
    contract,
    llm_client,
    loader,
    mapping as mapping_mod,
    plan as plan_mod,
    session,
    stage6_charts,
    stage6_explain,
    stage6_facts,
    stage6_freeze,
    stage6_report,
    stage6_transform,
    stage_service,
)
from eda_agent import stage5_agents, stage5_assist, stage5_explain, stage5_facts, stage5_freeze, stage5_invariants, stage5_report, stage5_service

st.set_page_config(page_title="风控 EDA Agent · 入口", layout="wide")


def _stage5_load(session_dir: Path, name: str):
    path = session_dir / "stage5" / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _stage5_reference(facts: dict | None) -> None:
    if not facts:
        st.caption("尚未生成数据事实。")
        return
    st.markdown("**缺失清点**")
    rows = [
        {
            "列": item["column"],
            "m": item["m"],
            "缺失率": f"{item['missing_rate']:.2%}",
            "分档": item["missing_band"],
            "稀疏档": item["sparsity_hint"],
            "K建议": item["k_constraint"]["k_recommended"],
            "E": item["k_constraint"]["e_at_recommended"],
            "形状提示": item["position_shape"]["label"],
        }
        for item in facts["columns"]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown("**位置图（20 等宽行号箱）**")
    for item in facts["columns"]:
        hist = item["positions_summary"]["histogram_20"]
        chart = pd.DataFrame(
            {"缺失数": hist},
            index=[f"{i * 5}-{(i + 1) * 5}%" for i in range(20)],
        )
        st.caption(item["column"])
        st.bar_chart(chart, height=150)

    st.markdown("**缺失列嵌套**")
    nesting = facts["dataset"].get("nesting_pairs", [])
    if nesting:
        st.dataframe(
            pd.DataFrame([
                {
                    "列 A": pair["a"],
                    "列 B": pair["b"],
                    "形状": pair["shape"],
                    "方向": pair["direction"],
                    "P(B|A)": pair["p_b_given_a"],
                    "P(A|B)": pair["p_a_given_b"],
                    "双方都缺": pair["n_both_missing"],
                }
                for pair in nesting
            ]),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("没有两列同时有缺失。")

    st.markdown("**未检验列**")
    excluded = facts["dataset"].get("excluded_columns", [])
    if excluded:
        st.dataframe(pd.DataFrame(excluded), hide_index=True, width="stretch")
    else:
        st.caption("没有列因 m<10 或全缺失被排除。")


def _stage5_sidebar(nav: dict) -> None:
    session_dir = st.session_state["session_dir"]
    readonly = nav.get("view_mode") == "readonly"
    facts = _stage5_load(session_dir, "facts.json")
    st.markdown("### 阶段 5 工作台")
    if readonly:
        st.info("只读模式：工作台已冻结，只能查看报告。")

    facts_value = facts["dataset"]["row_order_semantics"]["value"] if facts else "unknown"
    options = ["unknown", "time", "variable_order", "random"]
    selected = st.selectbox(
        "行序语义",
        options,
        index=options.index(facts_value) if facts_value in options else 0,
        disabled=readonly,
        key="stage5_row_order",
    )
    if facts and selected != facts_value:
        st.warning("行序语义已改，请先重新生成数据事实。")

    with st.expander("本阶段操作参考信息", expanded=False):
        _stage5_reference(facts)

    if st.button("生成辅助决策信息", disabled=readonly or facts is None, width="stretch", key="stage5_assist_btn"):
        with st.spinner("解读前置分析…"):
            try:
                result = stage5_assist.generate_assist(session_dir)
                st.session_state["stage5_assist_text"] = result["text"]
            except Exception as exc:
                st.error(str(exc))
    if st.session_state.get("stage5_assist_text"):
        st.markdown(st.session_state["stage5_assist_text"])

    st.markdown("---")
    cards = _stage5_load(session_dir, "method_cards.final.json")
    scripts = _stage5_load(session_dir, "scripts.ai.json")
    invariants = _stage5_load(session_dir, "invariants/report.json")
    explanation = _stage5_load(session_dir, "explanation.json")
    report_exists = (session_dir / "stage5" / "report.md").exists()
    frozen = _stage5_load(session_dir, "frozen_index.json")
    inv_pass = bool(invariants and all(item.get("overall_pass") for item in invariants.get("columns", [])))

    if cards:
        with st.expander("高级确认（可选）", expanded=False):
            st.caption("默认自动。只有手动保存的确认版才会作为 agent2/agent3 的基准。")
            confirm_col = st.selectbox(
                "选择列",
                [item["column"] for item in cards],
                key="stage5_confirm_col",
                disabled=readonly,
            )
            card = next(item for item in cards if item["column"] == confirm_col)
            edited = st.text_area(
                "方法卡 JSON",
                value=json.dumps(card, ensure_ascii=False, indent=2),
                height=260,
                key=f"stage5_confirm_json_{confirm_col}",
                disabled=readonly,
            )
            if st.button("保存确认版", key="stage5_confirm_save", disabled=readonly):
                try:
                    parsed = json.loads(edited)
                    task_cards = _stage5_load(session_dir, "task_cards.json") or []
                    task_card = next(
                        (item for item in task_cards if item.get("columns") and item["columns"][0] == confirm_col),
                        None,
                    )
                    facts_column = next(
                        (item for item in facts.get("columns", []) if item["column"] == confirm_col),
                        None,
                    )
                    if task_card and facts_column:
                        rules = json.loads(
                            (Path(__file__).resolve().parent.parent / "knowledge" / "阶段5规则.json")
                            .read_text(encoding="utf-8")
                        )
                        problems = stage5_agents.validate_method_card(
                            parsed, task_card, facts_column, rules
                        )
                    else:
                        problems = stage5_agents.validate_method_card_schema(parsed)
                    if problems:
                        st.error("；".join(problems))
                    else:
                        path = session_dir / "stage5" / "method_card.confirmed.json"
                        existing = []
                        if path.exists():
                            existing = json.loads(path.read_text(encoding="utf-8"))
                        existing = [item for item in existing if item.get("column") != confirm_col]
                        existing.append(parsed)
                        path.write_text(
                            json.dumps(existing, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        st.success("已保存确认版；下一步脚本链会以它为准。")
                        st.rerun()
                except json.JSONDecodeError as exc:
                    st.error(f"JSON 解析失败：{exc}")
            if st.button("清除确认版", key="stage5_confirm_clear", disabled=readonly):
                (session_dir / "stage5" / "method_card.confirmed.json").write_text(
                    "[]", encoding="utf-8"
                )
                st.success("已清除确认版。")
                st.rerun()

    def run_step(label: str, enabled: bool, fn, key: str) -> None:
        if st.button(label, disabled=readonly or not enabled, width="stretch", key=key):
            with st.spinner("运行中…"):
                try:
                    fn()
                    st.success("完成")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    run_step(
        "① 生成数据事实",
        True,
        lambda: stage5_facts.run_session(
            session_dir,
            row_order_semantics=selected,
            row_order_source="user" if selected != "unknown" else "default_assumption",
        ),
        "stage5_step1",
    )
    reuse_cards = bool(cards and facts and cards[0].get("data_fingerprint") == facts["data_fingerprint"])
    run_step(
        "② 方法卡预审",
        facts is not None and not (facts and selected != facts_value),
        lambda: stage5_service.run_method_review_loop(session_dir, reuse_existing=reuse_cards),
        "stage5_step2",
    )
    run_step("③ 脚本链", bool(cards), lambda: stage5_service.run_script_chain(session_dir), "stage5_step3")
    run_step("④ 不变量测试", bool(scripts), lambda: stage5_invariants.run_invariants(session_dir), "stage5_step4")
    run_step("⑤ 生成解释", inv_pass, lambda: stage5_explain.run_agent4(session_dir), "stage5_step5")
    run_step("⑥ 生成阶段报告", bool(explanation), lambda: stage5_report.build_report(session_dir), "stage5_step6")
    run_step("⑦ 冻结", bool(explanation), lambda: stage5_freeze.run_freeze(session_dir), "stage5_step7")

    if st.button("重新冻结（旧版本标 superseded）", disabled=readonly or not bool(explanation), width="stretch", key="stage5_refreeze"):
        with st.spinner("重新冻结…"):
            try:
                for card in cards or []:
                    stage5_freeze.regenerate(session_dir, card["column"])
                stage5_freeze.run_freeze(session_dir)
                st.success("已生成新版本")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if st.button(
        "完成阶段 5",
        type="primary",
        disabled=readonly or not report_exists or not inv_pass,
        width="stretch",
        key="stage5_complete",
    ):
        nav["completed"]["5"] = True
        nav["view_mode"] = "readonly"
        st.rerun()


def _stage5_page(nav: dict) -> None:
    session_dir = st.session_state["session_dir"]
    st.subheader("阶段 5 · 缺失值探查（只读）")
    if nav.get("completed", {}).get("5"):
        st.success("阶段 5 已完成。")
    facts = _stage5_load(session_dir, "facts.json")
    if not facts:
        st.info("请先在左侧工作台点击「① 生成数据事实」。")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["前置分析", "方法卡与脚本", "检验结果", "阶段报告"])
    with tab1:
        _stage5_reference(facts)

    with tab2:
        cards = _stage5_load(session_dir, "method_cards.final.json") or []
        scripts = _stage5_load(session_dir, "scripts.ai.json") or []
        if not cards:
            st.info("还没有最终方法卡。")
        for card in cards:
            with st.expander(f"{card['column']} · 方法卡", expanded=False):
                st.markdown(stage5_agents.render_method_card(card))
        if not scripts:
            st.info("还没有脚本。")
        for item in scripts:
            with st.expander(f"{item['column']} · 脚本", expanded=False):
                code = Path(item["script_path"]).read_text(encoding="utf-8")
                st.code(code, language="python")
                st.download_button(
                    "下载脚本",
                    code,
                    file_name=f"{item['column']}_script.py",
                    key=f"stage5_dl_{item.get('slug')}",
                )

    with tab3:
        scripts = _stage5_load(session_dir, "scripts.ai.json") or []
        explanations = {item["column"]: item for item in (_stage5_load(session_dir, "explanation.json") or [])}
        rows = []
        for item in scripts:
            path = session_dir / "stage5" / "results" / f"{item.get('slug')}.json"
            if not path.exists():
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            for test in result.get("tests", []):
                rows.append({
                    "列": item["column"],
                    "方法": result.get("method_family"),
                    "检验": test.get("name"),
                    "统计量": test.get("statistic"),
                    "p 值": test.get("p_value"),
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("还没有检验结果。")
        for column, item in explanations.items():
            st.markdown(f"**{column}**：{item['conclusion']}")
            if item.get("caveat"):
                st.caption(item["caveat"])

    with tab4:
        report_path = session_dir / "stage5" / "report.md"
        if report_path.exists():
            text = report_path.read_text(encoding="utf-8")
            st.markdown(text)
            st.download_button(
                "下载阶段报告",
                text,
                file_name="阶段5报告.md",
                key="stage5_dl_report",
            )
        else:
            st.info("还没有阶段报告，请在左侧工作台点击「⑥ 生成阶段报告」。")


def _stage6_load(session_dir: Path, name: str):
    path = session_dir / "stage6" / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


_TYPE_OPTIONS = [
    "continuous",
    "count",
    "categorical",
    "binary",
    "constant",
    "all_missing",
    "suspected_id",
    "unknown",
]


def _stage6_transform_workspace(session_dir: Path, facts: dict, readonly: bool) -> None:
    high_columns = [
        item["column"]
        for item in facts["columns"]
        if any(
            candidate.get("confidence") == "high" and candidate.get("allowed_to_transform")
            for candidate in item.get("pseudo_candidates") or []
        )
    ]

    with st.expander("③ 伪值处理（可选）", expanded=False):
        if high_columns:
            selected = st.multiselect(
                "选择要转换的列（仅高置信度）",
                high_columns,
                key="stage6_transform_cols",
                disabled=readonly,
            )
        else:
            selected = []
            st.caption("没有高置信度伪值列；仍可生成 v2（v1 副本）。")

        if selected:
            rows = stage6_transform.preview(session_dir, selected)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        v2_exists = (session_dir / "v2.csv").exists()
        label = "重新生成 v2（覆盖）" if v2_exists else "生成 v2"
        if st.button(label, type="primary", disabled=readonly, width="stretch", key="stage6_v2"):
            with st.spinner("生成 v2…"):
                try:
                    result = stage6_transform.generate_v2(session_dir, selected, overwrite=v2_exists)
                    st.success(f"v2 已生成：转换 {len(result['records'])} 列。")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if v2_exists:
            transform = _stage6_load(session_dir, "transform.json") or {}
            records = transform.get("columns") or []
            if records:
                st.caption("已转换：" + "、".join(f"{item['column']} → {item['flag']}" for item in records))
            else:
                st.caption("v2 为 v1 副本（未转换任何列）。")
            st.download_button(
                "下载 v2.csv",
                (session_dir / "v2.csv").read_bytes(),
                file_name="v2.csv",
                key="stage6_dl_v2",
                disabled=readonly,
            )
            if st.button("回退 v2", disabled=readonly, width="stretch", key="stage6_rollback"):
                stage6_transform.rollback_v2(session_dir)
                st.rerun()


def _stage6_report_workspace(session_dir: Path, facts: dict, readonly: bool) -> None:
    v2_exists = (session_dir / "v2.csv").exists()
    report_path = session_dir / "stage6" / "report.md"
    explanation_path = session_dir / "stage6" / "explanation.md"

    with st.expander("④ 报告与冻结", expanded=False):
        if st.button(
            "生成阶段报告",
            disabled=readonly or not v2_exists,
            width="stretch",
            key="stage6_report",
        ):
            with st.spinner("生成报告…"):
                try:
                    stage6_report.build_report(session_dir)
                    st.success("报告已生成。")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        if st.button(
            "生成 EDA 说明",
            disabled=readonly or not facts.get("type_confirmed"),
            width="stretch",
            key="stage6_explain",
        ):
            with st.spinner("生成解读…"):
                try:
                    result = stage6_explain.run_agent4(session_dir)
                    label = "模型" if result["source"] == "agent4" else "程序回退"
                    st.success(f"解读已生成（{label}）。")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

        ready = report_path.exists() and explanation_path.exists() and v2_exists
        if st.button(
            "冻结阶段 6",
            type="primary",
            disabled=readonly or not ready,
            width="stretch",
            key="stage6_freeze",
        ):
            try:
                result = stage6_freeze.freeze(session_dir)
                suffix = "（复用已有冻结）" if result["reused"] else ""
                st.success(f"已冻结：{result['key']}/{result['version']}{suffix}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

        if st.button(
            "重新冻结（旧版本标 superseded）",
            disabled=readonly or not ready,
            width="stretch",
            key="stage6_refreeze",
        ):
            try:
                stage6_freeze.regenerate(session_dir)
                result = stage6_freeze.freeze(session_dir)
                st.success(f"已生成新版本：{result['key']}/{result['version']}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


def _stage6_sidebar(nav: dict) -> None:
    session_dir = st.session_state["session_dir"]
    readonly = nav.get("view_mode") == "readonly"
    facts = _stage6_load(session_dir, "facts.json")

    st.markdown("### 阶段 6 工作台")
    st.caption("先做类型判定与人工确认；确认后自动生成概括与图表。")

    if not facts:
        if st.button(
            "① 生成类型判定",
            type="primary",
            disabled=readonly,
            width="stretch",
            key="stage6_build",
        ):
            with st.spinner("判定中…"):
                try:
                    stage6_facts.build_facts(session_dir)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        return

    rows = [
        {
            "列名": item["column"],
            "程序判定": item["type"],
            "依据": item["type_reason"],
            "确认类型": item["type"],
        }
        for item in facts["columns"]
    ]
    edited = st.data_editor(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        disabled=["列名", "程序判定", "依据"],
        column_config={
            "确认类型": st.column_config.SelectboxColumn("确认类型", options=_TYPE_OPTIONS),
        },
        key=f"stage6_types_{facts.get('created_at', '')}",
    )
    if st.button(
        "② 确认类型判定并生成概括",
        type="primary",
        disabled=readonly,
        width="stretch",
        key="stage6_confirm",
    ):
        overrides = {
            row["列名"]: row["确认类型"]
            for row in edited.to_dict(orient="records")
            if row["确认类型"] != row["程序判定"]
        }
        with st.spinner("重算概括并生成图表…"):
            try:
                confirmed = stage6_facts.confirm_types(session_dir, overrides)
                stage6_charts.render_all(session_dir, confirmed, stage6_facts.load_rules())
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    if facts.get("type_confirmed"):
        st.success("类型判定已确认。")
        _stage6_transform_workspace(session_dir, facts, readonly)
        _stage6_report_workspace(session_dir, facts, readonly)
    else:
        st.info("类型尚未确认：确认后才能查看报告区。")


def _stage6_page(nav: dict) -> None:
    session_dir = st.session_state["session_dir"]
    st.subheader("阶段 6 · 单变量分析（只读 + 伪值转换）")
    if nav.get("completed", {}).get("6"):
        st.success("阶段 6 已完成。")

    facts = _stage6_load(session_dir, "facts.json")
    if not facts:
        st.info("请先在左侧工作台点击「① 生成类型判定」。")
        return

    confirmed = bool(facts.get("type_confirmed"))
    choice = st.radio(
        "报告分区",
        ["连续变量", "非连续变量"],
        horizontal=True,
        disabled=not confirmed,
        key="stage6_partition",
    )

    with st.expander("辅助决策信息", expanded=False):
        explanation_path = session_dir / "stage6" / "explanation.md"
        if explanation_path.exists():
            st.markdown(explanation_path.read_text(encoding="utf-8"))
        else:
            counts = {}
            for item in facts["columns"]:
                counts[item["type"]] = counts.get(item["type"], 0) + 1
            st.write("类型分布：" + "、".join(f"{key} {value}" for key, value in counts.items()))
            st.caption("点击工作台「生成 EDA 说明」后显示完整解读。")

    transform = _stage6_load(session_dir, "transform.json")
    if transform:
        with st.expander("伪值转换摘要", expanded=False):
            records = transform.get("columns") or []
            if records:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "列": item["column"],
                            "旗帜列": item["flag"],
                            "候选值": "、".join(item["values"]),
                            "转换行数": item["rows"],
                            "转换前缺失": item["missing_before"],
                            "转换后缺失": item["missing_after"],
                        }
                        for item in records
                    ]),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.caption("v2 为 v1 副本，未转换任何列。")

    if not confirmed:
        st.info("请先在左侧工作台完成类型判定并确认。")
        return

    charts_dir = session_dir / "stage6" / "charts"
    columns = facts["columns"]

    if choice == "连续变量":
        selected = [item for item in columns if item["type"] == "continuous"]
        with st.expander("可视化展示区", expanded=True):
            path = charts_dir / "continuous_grid.png"
            if path.exists():
                st.image(str(path), width="stretch")
            else:
                st.caption("图表尚未生成，请回到工作台确认类型。")
        with st.expander("统计信息展示区", expanded=True):
            rows = []
            for item in selected:
                summary = item.get("summary") or {}
                rows.append({
                    "列": item["column"],
                    "n": item["n"],
                    "缺失率": f"{item['missing_rate']:.2%}",
                    "偏度": summary.get("skew"),
                    "偏斜档位": summary.get("skew_level"),
                    "均值": summary.get("mean"),
                    "中位数": summary.get("median"),
                    "最小值": summary.get("min"),
                    "最大值": summary.get("max"),
                    "极端值方法": summary.get("outlier_method"),
                    "极端值个数": int(summary.get("outlier_low", 0)) + int(summary.get("outlier_high", 0)),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.caption("没有连续变量。")
    else:
        selected = [item for item in columns if item["type"] in ("categorical", "binary", "count")]
        with st.expander("可视化展示区", expanded=True):
            path = charts_dir / "discrete_grid.png"
            if path.exists():
                st.image(str(path), width="stretch")
            else:
                st.caption("图表尚未生成，请回到工作台确认类型。")
        with st.expander("统计信息展示区", expanded=True):
            rows = []
            for item in selected:
                summary = item.get("summary") or {}
                rows.append({
                    "列": item["column"],
                    "类型": item["type"],
                    "nunique": summary.get("nunique"),
                    "n": item["n"],
                    "缺失率": f"{item['missing_rate']:.2%}",
                    "众数": summary.get("mode"),
                    "众数占比": f"{summary.get('mode_share', 0):.2%}" if summary.get("mode_share") is not None else None,
                    "有序性": summary.get("ordinal"),
                    "零值占比": f"{summary.get('zero_share'):.2%}" if summary.get("zero_share") is not None else None,
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.caption("没有非连续变量。")

    special = [
        item for item in columns
        if item["type"] in ("constant", "all_missing", "suspected_id", "unknown")
    ]
    if special:
        with st.expander("单值 / 全缺失 / 疑似 ID / 待确认", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"列": item["column"], "类型": item["type"], "依据": item["type_reason"]}
                    for item in special
                ]),
                hide_index=True,
                width="stretch",
            )

    pseudo_rows = []
    for item in columns:
        for candidate in item.get("pseudo_candidates") or []:
            pseudo_rows.append({
                "列": item["column"],
                "候选值": candidate["value"],
                "频数": candidate["count"],
                "占比": f"{candidate['share']:.2%}",
                "业务不可能": candidate["witnesses"]["business_impossible"],
                "断档": candidate["witnesses"]["gap"],
                "聚集": candidate["witnesses"]["cluster"],
                "置信度": candidate["confidence"],
                "可转换": candidate["allowed_to_transform"],
            })
    with st.expander("伪值候选（只登记，暂不转换）", expanded=False):
        if pseudo_rows:
            st.dataframe(pd.DataFrame(pseudo_rows), hide_index=True, width="stretch")
        else:
            st.caption("没有发现伪值候选。")

    report_path = session_dir / "stage6" / "report.md"
    with st.expander("阶段报告", expanded=False):
        if report_path.exists():
            text = report_path.read_text(encoding="utf-8")
            st.markdown(text)
            st.download_button(
                "下载阶段报告",
                text,
                file_name="阶段6报告.md",
                key="stage6_dl_report",
            )
        else:
            st.caption("尚未生成阶段报告，请在左侧工作台点击「生成阶段报告」。")

    v2_exists = (session_dir / "v2.csv").exists()
    frozen = _stage6_load(session_dir, "frozen_index.json")
    if st.button(
        "完成阶段 6",
        type="primary",
        disabled=not (report_path.exists() and v2_exists and frozen),
        width="stretch",
        key="stage6_complete",
    ):
        nav["completed"]["6"] = True
        nav["view_mode"] = "readonly"
        st.rerun()


def _init_state() -> None:
    defaults = {
        "file_hash": "",
        "load_error": "",
        "df": None,
        "file_name": "",
        "encoding": "",
        "session_dir": None,
        "target_candidates": [],
        "index_columns": [],
        "phase": "upload",
        "form": None,
        "feature_columns": [],
        "mapping": None,
        "mapping_version": 0,
        "plan_text": "",
        "plan_meta": None,
        "stage_state": None,
        "stage_nav": None,
        "sidebar_view": "workbench",
        "switch_target": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _reset() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


def _start_analysis() -> None:
    """进入统合阶段：先划分，再准备去重与错值处置的工作台数据。"""
    form = st.session_state["form"]
    plan_meta = st.session_state["plan_meta"]
    df = st.session_state["df"]
    target = form["target"]
    mapping_rows = list(plan_meta.get("mapping", []))
    index_columns = [str(c) for c in st.session_state["index_columns"]]

    base, target_missing = stage_service.drop_missing_target(df, target)
    if form["split"]:
        train, test = stage_service.stratified_split(base, target, form["split_ratio"], form["seed"])
        split_info = {
            "done": True,
            "ratio": form["split_ratio"],
            "seed": form["seed"],
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_positive": int(train[target].sum()),
            "test_positive": int(test[target].sum()),
        }
    else:
        train, test = base, None
        split_info = {
            "done": False,
            "ratio": None,
            "seed": None,
            "train_rows": int(len(base)),
            "test_rows": 0,
            "train_positive": int(base[target].sum()),
            "test_positive": 0,
        }

    st.session_state["stage_state"] = {
        "train": train,
        "test": test,
        "split": split_info,
        "target_missing": target_missing,
        "dedupe": stage_service.dedupe_summary(train, target, index_columns),
        "issues": stage_service.find_error_issues(train, mapping_rows),
        "mapping_rows": mapping_rows,
        "target": target,
        "precision": form["precision"],
        "index_columns": index_columns,
        "completed": False,
        "cleaned": None,
        "facts": None,
        "dedupe_choice": "",
        "report": "",
        "eda_note": "",
        "assist_text": "",
        "assist_label": "",
    }
    st.session_state["stage_nav"] = {"current": "1-4", "view_mode": "edit", "completed": {}}
    st.session_state["sidebar_view"] = "workbench"
    st.session_state["switch_target"] = None
    st.session_state["phase"] = "stage1_4"


# ---------- 分析阶段导航 ----------

def _stage_label(key: str) -> str:
    if key == "1-4":
        return "统合阶段（阶段 1–4）"
    matrix = plan_mod.load_matrix()
    name = matrix.get("stage_names", {}).get(str(key), "")
    return f"阶段 {key} · {name}"


def _planned_stages() -> list[str]:
    meta = st.session_state.get("plan_meta") or {}
    stages = meta.get("stages", [1, 2, 3, 4])
    keys = ["1-4"]
    for number in stages:
        if int(number) >= 5:
            keys.append(str(number))
    return keys


def _stage_statuses() -> dict[str, str]:
    stage = st.session_state.get("stage_state") or {}
    nav = st.session_state.get("stage_nav") or {}
    completed = {"1-4": bool(stage.get("completed"))}
    completed.update(nav.get("completed", {}))
    statuses: dict[str, str] = {"1-4": "completed" if completed["1-4"] else "in_progress"}
    for key in _planned_stages():
        if key == "1-4":
            continue
        if key in completed:
            statuses[key] = "completed"
        elif not completed["1-4"]:
            statuses[key] = "locked"
        elif key in ("5", "6"):
            statuses[key] = "available"
        elif key == "7":
            statuses[key] = "available" if completed.get("5") and completed.get("6") else "locked"
        elif key == "8":
            statuses[key] = "available" if completed.get("7") else "locked"
        elif key == "9":
            statuses[key] = "available" if completed.get("8") else "locked"
    return statuses


def _analysis_toolbar() -> None:
    view = st.session_state.get("sidebar_view", "workbench")
    col1, col2, _ = st.columns([1, 1, 6])
    if col1.button("工作台", type="primary" if view == "workbench" else "secondary", width="stretch"):
        st.session_state["sidebar_view"] = "workbench"
        st.rerun()
    if col2.button("分析阶段", type="primary" if view == "stages" else "secondary", width="stretch"):
        st.session_state["sidebar_view"] = "stages"
        st.rerun()


def _stage_manager() -> None:
    st.markdown("### 分析阶段管理")
    nav = st.session_state["stage_nav"]
    statuses = _stage_statuses()
    current = nav["current"]
    labels = {"completed": "已完成", "in_progress": "进行中", "available": "可进入", "locked": "未解锁"}
    order = _planned_stages()

    for key in order:
        status = statuses.get(key, "locked")
        if key == current:
            suffix = "当前"
            if nav.get("view_mode") == "readonly":
                suffix = "当前 · 只读"
            st.button(f"{_stage_label(key)} · {suffix}", key=f"stage_btn_{key}", disabled=True, width="stretch")
            continue
        suffix = "只读查看" if status == "completed" else labels[status]
        if st.button(
            f"{_stage_label(key)} · {suffix}",
            key=f"stage_btn_{key}",
            disabled=status == "locked",
            width="stretch",
        ):
            if order.index(key) < order.index(current):
                st.session_state["switch_target"] = key
            else:
                nav["current"] = key
                nav["view_mode"] = "readonly" if status == "completed" else "edit"
            st.rerun()

    st.caption("从后往前切换会弹出「放弃 / 只读 / 重置」；前置未完成时不可进入。")


@st.dialog("切换阶段")
def _switch_dialog() -> None:
    target = st.session_state.get("switch_target")
    if not target:
        return
    nav = st.session_state["stage_nav"]
    st.write(f"即将从「{_stage_label(nav['current'])}」切换到「{_stage_label(target)}」。")
    st.caption(
        "只读切换：目标阶段工作台冻结，只能查看已有报告；"
        "重置切换：清除目标阶段及之后阶段的结论、数据与报告，从目标阶段重新开始。"
    )
    col1, col2, col3 = st.columns(3)
    if col1.button("放弃切换", width="stretch"):
        st.session_state["switch_target"] = None
        st.rerun()
    if col2.button("只读切换", width="stretch"):
        nav["current"] = target
        nav["view_mode"] = "readonly"
        st.session_state["stage_nav"] = nav
        st.session_state["switch_target"] = None
        st.rerun()
    if col3.button("重置切换", type="primary", width="stretch"):
        _reset_stage(target)
        st.session_state["switch_target"] = None
        st.rerun()


def _reset_stage(target: str) -> None:
    nav = st.session_state["stage_nav"]
    order = _planned_stages()
    if target == "1-4":
        _start_analysis()
        nav = st.session_state["stage_nav"]
        nav["current"] = "1-4"
        nav["view_mode"] = "edit"
        nav["completed"] = {}
        st.session_state["stage_nav"] = nav
        return
    for key in order[order.index(target):]:
        nav.get("completed", {}).pop(key, None)
    nav["current"] = target
    nav["view_mode"] = "edit"
    st.session_state["stage_nav"] = nav


def _assist_dedupe(stage: dict) -> None:
    dedupe = stage["dedupe"]
    dedupe_facts = {
        "完全重复行": dedupe["duplicates"],
        "重复占比": f"{dedupe['ratio']:.2%}",
        "去重前行数": dedupe["rows_before"],
        "去重后行数": dedupe["rows_after"],
        "去重前正类占比": f"{dedupe['bad_rate_before']:.2%}",
        "去重后正类占比": f"{dedupe['bad_rate_after']:.2%}",
    }
    fallback = (
        f"**去重**：完全重复行 {dedupe['duplicates']:,} 行（{dedupe['ratio']:.2%}）。"
        f"建议执行去重：去重前 {dedupe['rows_before']:,} 行 → 去重后 {dedupe['rows_after']:,} 行，"
        f"正类占比 {dedupe['bad_rate_before']:.2%} → {dedupe['bad_rate_after']:.2%}。"
        "保留重复行会造成信息泄漏与分布失真。"
    )
    with st.spinner("生成中…"):
        stage["assist_text"] = assist.generate_assist("去重", dedupe_facts, fallback)
    stage["assist_label"] = "去重"
    st.session_state["stage_state"] = stage


def _assist_errors(stage: dict) -> None:
    issues = stage["issues"]
    error_facts = {
        "问题列": [
            {
                "列名": item["列名"],
                "问题": item["问题"],
                "条数": item["条数"],
                "占比": f"{item['占比']:.2%}",
                "建议处置": item["建议处置"],
            }
            for item in issues
        ]
    }
    fallback_lines = ["**严重错误处置建议**："]
    for item in issues:
        fallback_lines.append(
            f"- {item['列名']}：{item['问题']}，共 {item['条数']:,} 条（{item['占比']:.2%}），"
            f"建议「{item['建议处置']}」。"
        )
    with st.spinner("生成中…"):
        stage["assist_text"] = assist.generate_assist("严重错误处置", error_facts, "\n".join(fallback_lines))
    stage["assist_label"] = "严重错误处置"
    st.session_state["stage_state"] = stage


def _render_stage_workspace(stage: dict, nav: dict) -> None:
    readonly = nav.get("view_mode") == "readonly"
    st.markdown("### 统合阶段工作台（阶段 1–4）")
    split = stage["split"]
    split_text = (
        f"训练集 {split['train_rows']:,} 行 / 测试集 {split['test_rows']:,} 行"
        if split["done"]
        else "未划分训练 / 测试集，全量统计"
    )
    st.caption(f"数据：{split_text}；目标列：{stage['target']}")

    # 1. 去重
    st.markdown("#### 1. 去重")
    dedupe = stage["dedupe"]
    st.write(f"完全重复行：**{dedupe['duplicates']:,}** 行（占比 {dedupe['ratio']:.2%}）")

    if stage["completed"]:
        st.caption(
            f"已按「{stage['dedupe_choice']}」执行："
            f"去重前 {dedupe['rows_before']:,} 行 → 去重后 {dedupe['rows_after']:,} 行。"
        )
        if st.button("生成辅助决策信息（去重）", key="assist_dedupe_done"):
            _assist_dedupe(stage)
    elif readonly:
        st.caption("只读查看：该阶段尚未完成，工作台已冻结。")
    else:
        if dedupe["duplicates"]:
            choice = st.radio(
                "完全重复行怎么处理",
                ["执行去重（推荐）", "保留重复行"],
                horizontal=True,
                key="dedupe_choice",
            )
            if choice == "保留重复行":
                st.warning("保留完全重复行会造成信息泄漏与分布失真，报告会记录该选择。")
        else:
            st.caption("未发现完全重复行，无需处理。")
        if st.button("生成辅助决策信息（去重）", key="assist_dedupe"):
            _assist_dedupe(stage)

    # 2. 严重错误处置
    st.markdown("#### 2. 严重错误处置")
    issues = stage["issues"]

    if stage["completed"]:
        error_summary = stage["facts"]["严重错误处置"]
        if error_summary["问题列"]:
            st.table(pd.DataFrame([
                {"列名": item["列名"], "问题": item["问题"], "条数": item["条数"], "处置方式": item["处置方式"]}
                for item in error_summary["问题列"]
            ]))
            st.caption(f"删除行 {error_summary['删除行数']:,} 行；处置后 {error_summary['处置后行数']:,} 行。")
        else:
            st.caption("未发现非法 0 / 低于下限 / 高于上限的严重错误。")
        if issues and st.button("生成辅助决策信息（错值处置）", key="assist_errors_done"):
            _assist_errors(stage)
    elif readonly:
        st.caption("只读查看：工作台已冻结。")
    else:
        edited_issues = pd.DataFrame(issues)
        if not issues:
            st.caption("按字段映射的合法范围检查，未发现非法 0 / 低于下限 / 高于上限。")
        else:
            st.caption("程序按列内占比给出建议：<1% 删除行、1%–5% 转 NaN、>5% 加 flag；可逐列修改。")
            display = pd.DataFrame([
                {
                    "列名": item["列名"],
                    "问题": item["问题"],
                    "条数": item["条数"],
                    "占比": f"{item['占比']:.2%}",
                    "建议处置": item["建议处置"],
                    "处置方式": item["处置方式"],
                }
                for item in issues
            ])
            edited_issues = st.data_editor(
                display,
                key="issues_editor",
                hide_index=True,
                width="stretch",
                disabled=["列名", "问题", "条数", "占比", "建议处置"],
                column_config={
                    "处置方式": st.column_config.SelectboxColumn(
                        "处置方式", options=list(stage_service.ACTIONS), required=True
                    ),
                },
            )
            if st.button("生成辅助决策信息（错值处置）", key="assist_errors"):
                _assist_errors(stage)

        if st.button("确认处置，完成统合阶段", type="primary"):
            choice = st.session_state.get("dedupe_choice", "执行去重（推荐）")
            dedupe_executed = choice == "执行去重（推荐）"
            decisions = (
                {str(row["列名"]): str(row["处置方式"]) for _, row in edited_issues.iterrows()}
                if issues
                else {}
            )
            final_issues = [
                {**item, "处置方式": decisions.get(item["列名"], item["建议处置"])}
                for item in issues
            ]
            cleaned, error_summary = stage_service.apply_actions(
                stage["train"],
                stage["mapping_rows"],
                final_issues,
                dedupe=dedupe_executed,
                ignore_columns=stage["index_columns"],
            )
            target_info = stage_service.target_summary(cleaned, stage["target"], stage["precision"])
            source = {
                "文件名": st.session_state["file_name"],
                "行数": int(st.session_state["df"].shape[0]),
                "列数": int(st.session_state["df"].shape[1]),
            }
            facts = stage_service.build_facts(
                source,
                stage["split"],
                stage["target_missing"],
                stage["dedupe"],
                dedupe_executed,
                error_summary,
                target_info,
            )
            stage_service.save_artifacts(
                st.session_state["session_dir"], stage["train"], stage["test"], cleaned, facts
            )
            stage.update({
                "completed": True,
                "cleaned": cleaned,
                "error_summary": error_summary,
                "facts": facts,
                "dedupe_choice": choice,
            })
            nav["completed"]["1-4"] = True
            if nav["current"] == "1-4":
                nav["view_mode"] = "edit"
            st.session_state["stage_nav"] = nav
            st.session_state["stage_state"] = stage
            st.rerun()


def _render_stage_reports(stage: dict, nav: dict) -> None:
    readonly = nav.get("view_mode") == "readonly"
    st.subheader("报告区")
    current = stage["cleaned"] if stage["completed"] else stage["train"]

    with st.expander("① 当前数据概览（点击展开）"):
        st.write(f"{len(current):,} 行 × {current.shape[1]} 列")
        st.dataframe(current.describe(include="all").transpose(), width="stretch")

    with st.expander("② 生成阶段报告"):
        if st.button("生成阶段报告", disabled=not stage["completed"] or readonly, key="btn_stage_report"):
            stage["report"] = stage_service.render_stage_report(stage["facts"])
            st.session_state["stage_state"] = stage
        if stage["report"]:
            parts = stage["report"].split("<!--TARGET_CHART-->")
            st.markdown(parts[0])
            if len(parts) > 1:
                target_facts = stage["facts"]["目标变量"]
                total = target_facts["样本量"]
                positive = target_facts["正类条数"]
                ratio = positive / total if total else 0.0
                chart = pd.DataFrame({
                    "类别": ["负类（0）", "正类（1）"],
                    "占比（%）": [round((1 - ratio) * 100, 2), round(ratio * 100, 2)],
                })
                st.bar_chart(chart, x="类别", y="占比（%）", height=240)
                st.caption(
                    f"负类 {total - positive:,} 条 / 正类 {positive:,} 条；"
                    f"正类占比 {target_facts['正类占比']}，"
                    f"95% 置信区间 {target_facts['置信区间']}（{target_facts['区间方法']}）"
                )
                st.markdown(parts[1])
        elif not stage["completed"]:
            st.caption("完成工作台操作后可生成。")
        elif readonly:
            st.caption("只读查看：该阶段尚未生成报告。")

    with st.expander("③ 生成 EDA 说明"):
        if st.button("生成 EDA 说明", disabled=not stage["completed"] or readonly, key="btn_eda_note"):
            fallback = (
                "**统合阶段（阶段 1–4）**把拿到数据、划分训练 / 测试集、清洗、目标分析合并为进入分析后的第一次操作。"
                "先划分，是为了让清洗参数只在训练集上学习、避免信息泄漏；再清洗，是为了让后续所有统计站在干净的数据上；"
                "最后分析目标，是为了先确认正类比例与评估口径，再进入缺失、单变量与双变量分析。"
            )
            with st.spinner("生成中…"):
                stage["eda_note"] = assist.generate_eda_note(stage["facts"], fallback)
            st.session_state["stage_state"] = stage
        if stage["eda_note"]:
            st.markdown(stage["eda_note"])
        elif not stage["completed"]:
            st.caption("完成工作台操作后可生成。")
        elif readonly:
            st.caption("只读查看：该阶段尚未生成 EDA 说明。")

    with st.expander("④ 辅助决策信息"):
        if stage["assist_text"]:
            st.caption(f"来源：{stage['assist_label']}")
            st.markdown(stage["assist_text"])
        else:
            st.caption("在工作台点击「生成辅助决策信息」后显示；一次只保留一项。")

    if stage["completed"]:
        st.success("统合阶段已完成，数据版本 v1 已落盘。")
        st.caption("可在「分析阶段」面板进入阶段 5 或阶段 6（页面待开发）。")


def _render_stage_placeholder() -> None:
    nav = st.session_state["stage_nav"]
    st.subheader(_stage_label(nav["current"]))
    st.info("该阶段页面待开发。")
    st.caption("导航已可用：可在左侧「分析阶段」面板切换；返回已完成阶段会提示只读或重置。")


_init_state()

with st.sidebar:
    st.markdown("### 会话")
    if st.session_state["df"] is not None:
        st.write(f"文件：{st.session_state['file_name']}")
        st.write(f"规模：{st.session_state['df'].shape[0]:,} 行 × {st.session_state['df'].shape[1]} 列")
        st.code(str(st.session_state["session_dir"]))
    st.caption("模型：" + ("已配置" if llm_client.is_configured() else "未配置（可纯手填）"))
    if st.button("重新开始", width="stretch"):
        _reset()

st.title("风控 EDA Agent")
st.caption("面向风控截面数据的自动化 EDA 工具 · 比赛极简版入口")

_phase_labels = {
    "upload": "1/5 上传与初检",
    "form": "2/5 填写表单",
    "mapping": "3/5 字段映射",
    "plan": "4/5 生成方案",
    "stage1_4": "5/5 进入分析",
}
st.info(f"当前步骤：{_phase_labels[st.session_state['phase']]}")

# ---------- 1. 上传与初检 ----------
if st.session_state["phase"] == "upload":
    uploaded = st.file_uploader("上传 CSV 文件", type=["csv"], key="uploader")

    if uploaded is not None:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if digest != st.session_state["file_hash"]:
            st.session_state["load_error"] = ""
            try:
                df, encoding = loader.read_csv_bytes(data)
            except loader.LoadError as exc:
                st.session_state["file_hash"] = digest
                st.session_state["df"] = None
                st.session_state["load_error"] = str(exc)
            else:
                if df.shape[0] == 0 or df.shape[1] < 2:
                    st.session_state["file_hash"] = digest
                    st.session_state["df"] = None
                    st.session_state["load_error"] = (
                        f"文件只有 {df.shape[0]} 行 × {df.shape[1]} 列，无法作为风控截面数据表使用。"
                    )
                else:
                    candidates = loader.find_binary_candidates(df)
                    if not candidates:
                        st.session_state["file_hash"] = digest
                        st.session_state["df"] = None
                        st.session_state["load_error"] = (
                            "没有找到二值目标列（非空取值恰好两个，例如 0/1 或 Yes/No）。"
                            "本工具只支持带二分类标签的风控截面数据，文件不在支持范围。"
                        )
                    else:
                        index_columns = loader.detect_index_columns(df, exclude=candidates)
                        session_dir = session.create_session(df, uploaded.name, encoding)
                        st.session_state.update({
                            "file_hash": digest,
                            "df": df,
                            "file_name": uploaded.name,
                            "encoding": encoding,
                            "session_dir": session_dir,
                            "target_candidates": candidates,
                            "index_columns": index_columns,
                            "form": None,
                            "mapping": None,
                            "plan_text": "",
                            "plan_meta": None,
                        })

    if st.session_state["load_error"]:
        st.error(st.session_state["load_error"])

    if st.session_state["df"] is not None:
        df = st.session_state["df"]
        st.success("初检通过：文件可解析，且找到二值目标列候选。")
        col1, col2, col3 = st.columns(3)
        col1.metric("行数", f"{df.shape[0]:,}")
        col2.metric("列数", df.shape[1])
        col3.metric("目标列候选", len(st.session_state["target_candidates"]))
        st.write("目标列候选：" + "、".join(st.session_state["target_candidates"]))
        if st.session_state["index_columns"]:
            st.caption("已识别索引列（仅排除，不参与分析）：" + "、".join(st.session_state["index_columns"]))
        with st.expander("数据预览（前 10 行）"):
            st.dataframe(df.head(10), width="stretch")
        if st.button("下一步：填写表单", type="primary"):
            st.session_state["phase"] = "form"
            st.rerun()

# ---------- 2. 填写表单 ----------
elif st.session_state["phase"] == "form":
    df = st.session_state["df"]
    candidates = st.session_state["target_candidates"]

    st.subheader("填写 EDA 需求")
    purpose_label = st.radio("最终目的", ["特征工程", "简单查看数据特征"], horizontal=True)
    purpose = "feature_engineering" if purpose_label == "特征工程" else "view"

    train_model, expected_model = "否", "未定"
    if purpose == "feature_engineering":
        train_model = st.radio("是否进行模型训练（只影响建议口径，工具不训练模型）", ["否", "是"], horizontal=True)
        expected_model = st.selectbox("预期模型", ["未定", "逻辑回归（LR）", "树模型"])

    split = st.radio("是否划分训练 / 测试集", ["是", "否"], horizontal=True) == "是"
    precision = st.radio("分析精度", ["标准", "严格"], horizontal=True)
    target = st.selectbox("目标列（二值标签）", candidates)

    target_mapping = None
    if target:
        values = df[target].dropna().unique().tolist()
        if set(values) != {0, 1}:
            suggestion = loader.suggest_target_mapping(df, target)
            source_label = {"llm": "模型建议", "keyword": "关键词规则", "frequency": "频次回退"}.get(
                suggestion["source"], suggestion["source"]
            )
            st.caption(f"该目标列不是 0/1，需要先映射；当前建议来源：{source_label}。")
            default_index = next(
                (index for index, value in enumerate(values) if str(value) == str(suggestion["positive"])),
                0,
            )
            positive = st.selectbox("正类取值（映射为 1）", values, index=default_index)
            negative = next(value for value in values if value != positive)
            target_mapping = {negative: 0, positive: 1}
            st.caption(f"映射预览：{negative} → 0，{positive} → 1；确认表单后生效。")

    split_ratio, seed = 0.7, 42
    if split:
        split_ratio = st.slider("训练集占比", 0.5, 0.9, 0.7, 0.05)
        seed = int(st.number_input("随机种子", 0, 999999, 42, step=1))

    mapping_mode = st.radio("字段映射方式", ["AI 建议 + 人工确认", "纯手填"], horizontal=True)

    if st.button("确认表单", type="primary"):
        feature_columns = [
            str(c) for c in df.columns
            if str(c) != target and str(c) not in st.session_state["index_columns"]
        ]
        if not feature_columns:
            st.error("除目标列与索引列外没有可分析的字段。")
        else:
            if target_mapping:
                df = loader.apply_target_mapping(df, target, target_mapping)
                st.session_state["df"] = df
            st.session_state["form"] = {
                "purpose": purpose,
                "purpose_label": purpose_label,
                "train_model": train_model,
                "expected_model": expected_model,
                "split": split,
                "split_ratio": float(split_ratio),
                "seed": seed,
                "precision": precision,
                "target": target,
                "target_mapping": (
                    {str(key): int(value) for key, value in target_mapping.items()}
                    if target_mapping else None
                ),
                "mapping_mode": mapping_mode,
            }
            st.session_state["feature_columns"] = feature_columns
            st.session_state["mapping"] = mapping_mod.blank_template(feature_columns)
            st.session_state["mapping_version"] += 1
            st.session_state["phase"] = "mapping"
            st.rerun()

# ---------- 3. 字段映射 ----------
elif st.session_state["phase"] == "mapping":
    form = st.session_state["form"]
    df = st.session_state["df"]
    columns = st.session_state["feature_columns"]

    st.subheader("字段映射确认")
    st.caption(
        f"目标列：{form['target']}；索引列不参与映射。"
        "每一列必须指定变量族或标记「忽略」；值类型与是否有序不确定时选「不确定」。"
    )

    if form["mapping_mode"].startswith("AI"):
        if not llm_client.is_configured():
            st.warning(
                "未配置模型 Key，已按纯手填处理。"
                "复制 config.example.json 为 config.local.json 并填写 api_key 后可用 AI 建议。"
            )
        elif st.button("调用模型识别（会覆盖当前表格）"):
            with st.spinner("模型识别中…"):
                try:
                    st.session_state["mapping"] = mapping_mod.ai_suggest(df, columns)
                    st.session_state["mapping_version"] += 1
                    st.rerun()
                except llm_client.LLMError as exc:
                    st.warning(str(exc) + " 已保留当前表格。")

    edited = st.data_editor(
        st.session_state["mapping"],
        key=f"mapping_editor_{st.session_state['mapping_version']}",
        width="stretch",
        hide_index=True,
        column_config={
            "列名": st.column_config.TextColumn("列名", disabled=True),
            "业务含义": st.column_config.TextColumn("业务含义"),
            "变量族": st.column_config.SelectboxColumn(
                "变量族", options=["", *contract.VALID_FAMILIES, contract.IGNORE_VALUE]
            ),
            "值类型": st.column_config.SelectboxColumn("值类型", options=list(contract.VALUE_KINDS)),
            "合法类别": st.column_config.TextColumn("合法类别（逗号分隔 / 空）"),
            "是否有序": st.column_config.SelectboxColumn("是否有序", options=list(contract.ORDINAL_OPTIONS)),
            "合法下限": st.column_config.TextColumn("合法下限（数字 / 空）"),
            "合法上限": st.column_config.TextColumn("合法上限（数字 / 空）"),
            "0 是否合法": st.column_config.SelectboxColumn("0 是否合法", options=list(mapping_mod.ZERO_OPTIONS)),
            "上限白名单": st.column_config.SelectboxColumn("上限白名单", options=["是", "否"]),
            "来源": st.column_config.TextColumn("来源", disabled=True),
        },
    )

    if st.button("完成映射，生成方案", type="primary"):
        problems: list[str] = []
        for _, row in edited.iterrows():
            for field in ("合法下限", "合法上限"):
                value = str(row[field]).strip()
                if value:
                    try:
                        float(value)
                    except ValueError:
                        problems.append(f"{row['列名']} 的{field}不是数字：{value}")
        if not problems:
            problems = contract.validate_target(df, form["target"]) + contract.validate_mapping(columns, edited)

        if problems:
            for problem in problems:
                st.error(problem)
        else:
            matrix = plan_mod.load_matrix()
            template = plan_mod.render_plan(
                matrix,
                form["purpose"],
                form["precision"],
                form["split"],
                form["split_ratio"],
                form["seed"],
                form["target"],
                edited,
            )
            with st.spinner("正在生成个性化 EDA 方案…"):
                final_text, ai_generated = plan_mod.generate_final_plan(template)
            plan_meta = {
                **form,
                "stages": plan_mod.build_stages(matrix, form["purpose"], form["split"]),
                "mapping": edited.to_dict(orient="records"),
                "plan_ai_generated": ai_generated,
            }
            session.freeze_plan(st.session_state["session_dir"], final_text, plan_meta)
            st.session_state.update({"plan_text": final_text, "plan_meta": plan_meta, "phase": "plan"})
            st.rerun()

# ---------- 4. 方案 ----------
elif st.session_state["phase"] == "plan":
    st.subheader("个性化 EDA 方案")
    st.markdown(st.session_state["plan_text"])

    st.download_button(
        "下载方案（Markdown）",
        data=st.session_state["plan_text"],
        file_name="EDA方案.md",
        mime="text/markdown",
    )

    if st.session_state["plan_meta"].get("plan_ai_generated"):
        st.caption("本方案由 AI 基于程序定稿直接生成；阶段清单与参数未改动。")
    else:
        st.warning("模型不可用或输出未通过核对，当前展示程序生成的方案。")

    if st.button("开始分析", type="primary"):
        _start_analysis()
        st.rerun()

    st.caption("方案已冻结并落盘：" + str(st.session_state["session_dir"] / "plan.md"))

# ---------- 5. 分析阶段 ----------
elif st.session_state["phase"] == "stage1_4":
    stage = st.session_state.get("stage_state")
    nav = st.session_state.get("stage_nav")
    if not stage or not nav:
        st.error("分析阶段状态丢失，请重新开始。")
        if st.button("重新开始"):
            _reset()
    else:
        _analysis_toolbar()

        with st.sidebar:
            st.markdown("---")
            if st.session_state.get("sidebar_view") == "stages":
                _stage_manager()
            elif nav["current"] == "1-4":
                _render_stage_workspace(stage, nav)
            elif nav["current"] == "5":
                _stage5_sidebar(nav)
            elif nav["current"] == "6":
                _stage6_sidebar(nav)
            else:
                st.markdown("### 工作台")
                st.caption("该阶段页面待开发。")

        if nav["current"] == "1-4":
            _render_stage_reports(stage, nav)
        elif nav["current"] == "5":
            _stage5_page(nav)
        elif nav["current"] == "6":
            _stage6_page(nav)
        else:
            _render_stage_placeholder()

        if st.session_state.get("switch_target"):
            _switch_dialog()
