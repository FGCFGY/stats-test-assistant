import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { fetchHistoryGroups } from "../api/client.js";
import HistoryDetail from "./HistoryDetail.jsx";

const CARD_TYPE_LABEL = { test: "检验", estimate: "估计", check: "检查" };
const INTENT_LABEL = {
  compare: "比较",
  relation: "关系",
  risk: "比例与风险",
  quality: "数据质量",
};
const DEDUP_LABEL = { keep: "保留重复行", drop: "剔除重复行" };

function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}`;
}

function shortId(group) {
  const value = group?.dataset?.instance_id || group?.dataset?.fingerprint || "";
  return value ? String(value).slice(0, 8) : "未知";
}

function formatASummary(group) {
  if (!group || group.legacy) return "口径未记录";
  const summary = group.dataset?.a_summary;
  if (!summary) return "口径未记录";
  const positive =
    summary.positive === "" || summary.positive == null ? "—" : summary.positive;
  const dedup = DEDUP_LABEL[summary.dedup_mode] || summary.dedup_mode || "—";
  return `目标 ${summary.target}=${positive} · ${dedup} · 哨兵${
    summary.sentinel_enabled ? "开" : "关"
  } · 类型覆盖 ${summary.type_overrides_count ?? 0}`;
}

export default function HistoryDrawer({ open, onClose }) {
  const navigate = useNavigate();
  const [state, setState] = useState({
    status: "loading",
    groups: [],
    totalGroups: 0,
    totalRecords: 0,
    message: "",
  });
  const [selectedId, setSelectedId] = useState(null);
  const [selectedIds, setSelectedIds] = useState([]);
  const [expandedGroups, setExpandedGroups] = useState([]);
  const closeRef = useRef(null);

  const load = useCallback(() => {
    setState((previous) => ({ ...previous, status: "loading", message: "" }));
    fetchHistoryGroups()
      .then((data) => {
        const groups = data.groups ?? [];
        const recordIds = new Set(
          groups.flatMap((group) => (group.records ?? []).map((item) => item.record_id)),
        );
        setState({
          status: "ready",
          groups,
          totalGroups: data.total_groups ?? groups.length,
          totalRecords: data.total_records ?? 0,
          message: "",
        });
        setSelectedIds((previous) => previous.filter((id) => recordIds.has(id)));
        setExpandedGroups((previous) => {
          const available = new Set(groups.map((group) => group.group_id));
          const kept = previous.filter((id) => available.has(id));
          if (kept.length) return kept;
          return groups.length ? [groups[0].group_id] : [];
        });
      })
      .catch((error) =>
        setState({
          status: "error",
          groups: [],
          totalGroups: 0,
          totalRecords: 0,
          message: error.message,
        }),
      );
  }, []);

  useEffect(() => {
    if (!open) {
      setSelectedId(null);
      setSelectedIds([]);
      setExpandedGroups([]);
      return undefined;
    }
    load();
    closeRef.current?.focus();
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, [open, load]);

  useEffect(() => {
    if (!open) return undefined;
    function handleKeyDown(event) {
      if (event.key === "Escape") {
        if (selectedId) return;
        onClose();
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose, selectedId]);

  const allRecords = state.groups.flatMap((group) =>
    (group.records ?? []).map((item) => ({ ...item, group_id: group.group_id })),
  );
  const selectedRecords = allRecords.filter((item) => selectedIds.includes(item.record_id));
  const selectedGroupId = selectedRecords[0]?.group_id ?? null;
  const canInterpret =
    selectedIds.length >= 1 && selectedIds.length <= 5 && selectedGroupId !== null;
  const selectionHint =
    selectedIds.length === 5
      ? "已达上限 5 条"
      : selectedGroupId
        ? "已锁定当前组，取消选择后可换组"
        : "";

  function toggleGroup(groupId) {
    setExpandedGroups((previous) =>
      previous.includes(groupId)
        ? previous.filter((id) => id !== groupId)
        : [...previous, groupId],
    );
  }

  function toggleSelection(recordId, groupId) {
    setSelectedIds((previous) => {
      if (previous.includes(recordId)) {
        return previous.filter((id) => id !== recordId);
      }
      if (previous.length >= 5) return previous;
      if (selectedGroupId && selectedGroupId !== groupId) return previous;
      return [...previous, recordId];
    });
  }

  function openInterpret() {
    if (!canInterpret) return;
    navigate("/history/interpret", { state: { recordIds: selectedIds } });
    onClose();
  }

  if (!open) return null;

  return (
    <>
      <div className="drawer-overlay" onClick={onClose}>
        <aside
          className="history-drawer"
          role="dialog"
          aria-modal="true"
          aria-labelledby="history-drawer-title"
          onClick={(event) => event.stopPropagation()}
        >
          <header className="drawer-head">
            <div>
              <p className="kicker">History</p>
              <h2 id="history-drawer-title">历史检验记录</h2>
            </div>
            <div className="drawer-actions">
              <button
                className="drawer-action"
                type="button"
                disabled={state.status === "loading"}
                onClick={load}
              >
                刷新
              </button>
              <button
                ref={closeRef}
                className="drawer-close"
                type="button"
                aria-label="关闭历史检验记录"
                onClick={onClose}
              >
                ×
              </button>
            </div>
          </header>

          <div className="drawer-body">
            {state.status === "loading" && (
              <div className="drawer-status" role="status">
                <b>正在读取历史记录…</b>
                <span>只读取本机 output/history，不会重新计算。</span>
              </div>
            )}

            {state.status === "error" && (
              <div className="drawer-status is-error" role="alert">
                <b>历史记录读取失败</b>
                <span>{state.message}</span>
                <button className="btn btn-secondary" type="button" onClick={load}>
                  重试
                </button>
              </div>
            )}

            {state.status === "ready" && state.groups.length === 0 && (
              <div className="drawer-status">
                <b>还没有已完成的检验记录</b>
                <span>完成一次 verified 检验后，记录会自动出现在这里。</span>
              </div>
            )}

            {state.status === "ready" && state.groups.length > 0 && (
              <>
                <p className="drawer-summary">
                  共 {state.totalGroups} 组 · {state.totalRecords} 条 · 只读，不重算
                </p>
                <div className="history-groups">
                  {state.groups.map((group) => {
                    const expanded = expandedGroups.includes(group.group_id);
                    const groupSelected = selectedGroupId === group.group_id;
                    return (
                      <section
                        key={group.group_id}
                        className={`history-group ${expanded ? "is-open" : ""} ${
                          groupSelected ? "is-active" : ""
                        }`}
                      >
                        <button
                          className="history-group-head"
                          type="button"
                          aria-expanded={expanded}
                          onClick={() => toggleGroup(group.group_id)}
                        >
                          <span className="history-chevron" aria-hidden="true">
                            {expanded ? "▾" : "▸"}
                          </span>
                          <span className="history-group-main">
                            <span className="history-group-title">
                              <span className="history-group-name">
                                {group.dataset?.label || "未命名数据"}
                              </span>
                              {group.legacy ? (
                                <span className="history-badge is-legacy">早期记录</span>
                              ) : (
                                <span className="history-badge is-instance">
                                  实例 {shortId(group)}
                                </span>
                              )}
                            </span>
                            <span className="history-group-a" title={formatASummary(group)}>
                              {formatASummary(group)}
                            </span>
                          </span>
                          <span className="history-group-meta">
                            <span>{group.count} 条</span>
                            <time dateTime={group.latest_at}>
                              {formatTime(group.latest_at)}
                            </time>
                          </span>
                        </button>

                        {expanded && (
                          <ul className="history-list history-group-records">
                            {(group.records ?? []).map((item) => {
                              const checked = selectedIds.includes(item.record_id);
                              const blockedByOtherGroup = Boolean(
                                selectedGroupId && selectedGroupId !== group.group_id,
                              );
                              const disabled =
                                !checked && (selectedIds.length >= 5 || blockedByOtherGroup);
                              return (
                                <li
                                  key={item.record_id}
                                  className={`history-item ${checked ? "is-selected" : ""}`}
                                >
                                  <input
                                    className="history-check"
                                    type="checkbox"
                                    checked={checked}
                                    disabled={disabled}
                                    title={
                                      blockedByOtherGroup
                                        ? "只能选择同一组的记录"
                                        : selectedIds.length >= 5
                                          ? "已达上限 5 条"
                                          : undefined
                                    }
                                    aria-label={`选择 ${item.title}`}
                                    onChange={() =>
                                      toggleSelection(item.record_id, group.group_id)
                                    }
                                  />
                                  <button
                                    className="history-item-main"
                                    type="button"
                                    onClick={() => setSelectedId(item.record_id)}
                                  >
                                    <span className="history-item-top">
                                      <span className="history-type">
                                        {CARD_TYPE_LABEL[item.card_type] ?? item.card_type}
                                      </span>
                                      <span className="history-item-title">{item.title}</span>
                                      <time
                                        className="history-time"
                                        dateTime={item.created_at}
                                      >
                                        {formatTime(item.created_at)}
                                      </time>
                                    </span>
                                    <span className="history-headline">{item.headline}</span>
                                    <span className="history-meta">
                                      <span>{INTENT_LABEL[item.intent] ?? item.intent}</span>
                                      <span>
                                        {item.has_panel ? "含面板快照" : "无面板快照"}
                                      </span>
                                      {item.evidence_available ? (
                                        <span className="is-ok">有证据</span>
                                      ) : null}
                                    </span>
                                  </button>
                                </li>
                              );
                            })}
                          </ul>
                        )}
                      </section>
                    );
                  })}
                </div>
              </>
            )}
          </div>

          {state.status === "ready" && state.totalRecords > 0 && (
            <div className="history-select-bar">
              <div className="history-select-info">
                <b>已选 {selectedIds.length}/5</b>
                <span>{selectionHint || "选择同一组的 1–5 条记录"}</span>
              </div>
              <button
                className="btn btn-primary"
                type="button"
                disabled={!canInterpret}
                onClick={openInterpret}
              >
                {selectedIds.length === 1 ? "AI 解读这条结果" : "AI 解读检验结果"}
              </button>
            </div>
          )}

          <footer className="drawer-foot">只记录 verified 结果 · 记录只增不删</footer>
        </aside>
      </div>
      {selectedId ? (
        <HistoryDetail recordId={selectedId} onClose={() => setSelectedId(null)} />
      ) : null}
    </>
  );
}
