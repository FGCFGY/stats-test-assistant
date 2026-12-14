import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { fetchHistory } from "../api/client.js";
import HistoryDetail from "./HistoryDetail.jsx";

const CARD_TYPE_LABEL = { test: "检验", estimate: "估计", check: "检查" };
const INTENT_LABEL = {
  compare: "比较",
  relation: "关系",
  risk: "比例与风险",
  quality: "数据质量",
};

function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}`;
}

export default function HistoryDrawer({ open, onClose }) {
  const navigate = useNavigate();
  const [state, setState] = useState({ status: "loading", items: [], total: 0, message: "" });
  const [selectedId, setSelectedId] = useState(null);
  const [selectedIds, setSelectedIds] = useState([]);
  const closeRef = useRef(null);

  const load = useCallback(() => {
    setState((previous) => ({ ...previous, status: "loading", message: "" }));
    fetchHistory()
      .then((data) => {
        const items = data.items ?? [];
        setState({
          status: "ready",
          items,
          total: data.total ?? 0,
          message: "",
        });
        setSelectedIds((previous) =>
          previous.filter((id) => items.some((item) => item.record_id === id)),
        );
      })
      .catch((error) =>
        setState({ status: "error", items: [], total: 0, message: error.message }),
      );
  }, []);

  useEffect(() => {
    if (!open) {
      setSelectedId(null);
      setSelectedIds([]);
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

  const selectedItems = state.items.filter((item) => selectedIds.includes(item.record_id));
  const fingerprints = new Set(
    selectedItems.map((item) => item.dataset?.fingerprint ?? ""),
  );
  const sameDataset = fingerprints.size <= 1;
  const canInterpret =
    selectedIds.length >= 1 && selectedIds.length <= 5 && sameDataset;
  const selectionHint = !sameDataset
    ? "只能选择同一数据集的记录"
    : selectedIds.length === 5
      ? "已达上限 5 条"
      : "";

  function toggleSelection(recordId) {
    setSelectedIds((previous) => {
      if (previous.includes(recordId)) {
        return previous.filter((id) => id !== recordId);
      }
      if (previous.length >= 5) return previous;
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

          {state.status === "ready" && state.items.length === 0 && (
            <div className="drawer-status">
              <b>还没有已完成的检验记录</b>
              <span>完成一次 verified 检验后，记录会自动出现在这里。</span>
            </div>
          )}

          {state.status === "ready" && state.items.length > 0 && (
            <>
              <p className="drawer-summary">共 {state.total} 条 · 只读，不重算</p>
              <ul className="history-list">
                {state.items.map((item) => {
                  const checked = selectedIds.includes(item.record_id);
                  return (
                    <li
                      key={item.record_id}
                      className={`history-item ${checked ? "is-selected" : ""}`}
                    >
                      <input
                        className="history-check"
                        type="checkbox"
                        checked={checked}
                        disabled={!checked && selectedIds.length >= 5}
                        aria-label={`选择 ${item.title}`}
                        onChange={() => toggleSelection(item.record_id)}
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
                          <time className="history-time" dateTime={item.created_at}>
                            {formatTime(item.created_at)}
                          </time>
                        </span>
                        <span className="history-headline">{item.headline}</span>
                        <span className="history-meta">
                          <span>{item.dataset?.label ?? "未命名数据"}</span>
                          <span>{INTENT_LABEL[item.intent] ?? item.intent}</span>
                          <span>{item.has_panel ? "含面板快照" : "无面板快照"}</span>
                          {item.evidence_available ? <span className="is-ok">有证据</span> : null}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </>
          )}
        </div>

        {state.status === "ready" && state.items.length > 0 && (
          <div className="history-select-bar">
            <div className="history-select-info">
              <b>已选 {selectedIds.length}/5</b>
              <span>{selectionHint || "选择同一数据集的 1–5 条记录"}</span>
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
