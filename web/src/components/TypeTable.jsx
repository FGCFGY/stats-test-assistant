import { useState } from "react";

export const COLUMN_TYPES = [
  "continuous",
  "count",
  "binary",
  "categorical",
  "ordinal",
  "id",
  "constant",
  "text",
  "datetime",
];

export default function TypeTable({
  columns,
  draft,
  suggestions,
  onChange,
  onSuggest,
  onToggleAll,
  showAll,
  aiState,
  sourceFor,
}) {
  const visible = showAll ? columns : columns.slice(0, 5);
  const changed = Object.values(draft).filter(Boolean).length;

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>类型判定</h2>
          <p className="card-sub">先按列取值自动判定；AI 只给建议，人工核对后随「应用数据口径」写入 A。</p>
        </div>
        <div className="type-actions">
          {columns.length > 5 && (
            <button className="text-link" type="button" onClick={onToggleAll}>
              {showAll ? "收起" : `查看全部 ${columns.length} 列`}
            </button>
          )}
          <button
            className="ai-btn"
            type="button"
            onClick={onSuggest}
            disabled={aiState.status === "loading"}
          >
            <span className="ai-dot" aria-hidden="true" />
            {aiState.status === "loading" ? "AI 判定中…" : "开启 AI 判定"}
          </button>
        </div>
      </div>

      {aiState.message && (
        <p
          className={aiState.status === "error" ? "hint is-error" : "hint"}
          role={aiState.status === "error" ? "alert" : "status"}
        >
          {aiState.message}
        </p>
      )}

      <div className="type-table-wrap">
        <table className="type-table">
          <thead>
            <tr>
              <th>列名</th>
              <th>自动类型</th>
              <th>改为</th>
              <th>来源</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((column) => {
              const value = draft[column.name] ?? "";
              return (
                <tr key={column.name}>
                  <td>{column.name}</td>
                  <td>
                    <span className={`type-badge is-${column.auto_type}`}>{column.auto_type}</span>
                  </td>
                  <td>
                    <select
                      className="type-select"
                      value={value}
                      onChange={(event) => onChange(column.name, event.target.value)}
                    >
                      <option value="">保持自动</option>
                      {COLUMN_TYPES.map((type) => (
                        <option key={type} value={type}>
                          {type}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="type-source">{sourceFor(column.name, value)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="hint">
        已修改 {changed} 列；留空即保持自动类型。AI 只接收列名与少量样例，不发送全量数据。
      </p>
    </section>
  );
}
