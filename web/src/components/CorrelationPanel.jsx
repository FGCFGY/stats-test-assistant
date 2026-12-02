import { useEffect, useState } from "react";

import { fetchPanel } from "../api/client.js";
import NullDistribution from "./NullDistribution.jsx";

const OUTLIER_OPTIONS = [
  { value: "keep", label: "保留离群" },
  { value: "iqr", label: "IQR 剔除" },
  { value: "winsorize", label: "1%–99% 缩尾" },
];

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  if (number !== 0 && Math.abs(number) < 0.0001) return "<0.0001";
  return String(Number(number.toPrecision(digits)));
}

export default function CorrelationPanel({ sessionId, onCaliberChange }) {
  const [panel, setPanel] = useState(null);
  const [state, setState] = useState("loading");
  const [activeMethod, setActiveMethod] = useState(null);
  const [alpha, setAlpha] = useState(0.05);
  const [xOutlier, setXOutlier] = useState("keep");
  const [yOutlier, setYOutlier] = useState("keep");

  async function load(xMode, yMode) {
    setState("loading");
    try {
      const payload = await fetchPanel(sessionId, {
        x_outlier: xMode,
        y_outlier: yMode,
      });
      setPanel(payload);
      setActiveMethod(
        (prev) => prev ?? payload.current_method ?? payload.rows?.[0]?.method ?? null,
      );
      onCaliberChange?.(xMode === "keep" && yMode === "keep");
      setState("ready");
    } catch {
      setState("error");
    }
  }

  useEffect(() => {
    load("keep", "keep");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  if (state === "loading" && !panel) {
    return <p className="hint">正在计算面板…</p>;
  }
  if (state === "error" && !panel) {
    return (
      <p className="evidence-inline-error" role="alert">
        面板计算失败，请返回方案后重试。
      </p>
    );
  }
  if (!panel) return null;

  const activeRow = panel.rows.find((row) => row.method === activeMethod) ?? panel.rows[0];
  const decision =
    activeRow.p_value === null || activeRow.p_value === undefined
      ? "unavailable"
      : activeRow.p_value < alpha
        ? "reject"
        : "not_reject";
  const caliber = panel.caliber ?? {};
  const critical =
    activeRow.null_kind === "t"
      ? activeRow.t_crit?.[alpha.toFixed(2)]
      : activeRow.r_crit?.[alpha.toFixed(2)];
  const criticalLow =
    critical === undefined || critical === null ? null : -Number(critical);
  const criticalHigh =
    critical === undefined || critical === null ? null : Number(critical);
  const permutationB = activeRow.B ?? panel.permutation_B ?? 1000;
  const chartHint =
    activeRow.null_kind === "t"
      ? `零分布为 t(df=${activeRow.df}) 近似；红色虚线为观测统计量，淡红区域为当前 α=${alpha.toFixed(2)} 的双侧拒绝域；判定以 p 与 α 比较为准。`
      : `模拟零分布（B=${permutationB}）；红色虚线为观测统计量，淡红区域为当前 α=${alpha.toFixed(2)} 的双侧拒绝域；判定以 p 与 α 比较为准。`;

  return (
    <>
      <div className="panel-controls">
        <div className="caliber-block">
          <div className="form-row">
            <label className="field">
              <span>变量 X 离群口径</span>
              <select
                value={xOutlier}
                disabled={state === "loading"}
                onChange={(event) => setXOutlier(event.target.value)}
              >
                {OUTLIER_OPTIONS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>变量 Y 离群口径</span>
              <select
                value={yOutlier}
                disabled={state === "loading"}
                onChange={(event) => setYOutlier(event.target.value)}
              >
                {OUTLIER_OPTIONS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="caliber-actions">
            <button
              className="btn btn-primary"
              type="button"
              disabled={state === "loading"}
              onClick={() => load(xOutlier, yOutlier)}
            >
              应用口径
            </button>
            <button
              className="btn btn-secondary"
              type="button"
              disabled={state === "loading"}
              onClick={() => {
                setXOutlier("keep");
                setYOutlier("keep");
                load("keep", "keep");
              }}
            >
              恢复主结论口径
            </button>
            <span className="hint">
              面板样本 n={formatNumber(caliber.n_panel, 8)}（缺失：成对移除）
              {caliber.dropped_total ? `；剔除 ${caliber.dropped_total} 行` : ""}
              {caliber.winsorized_x || caliber.winsorized_y
                ? `；缩尾 X ${caliber.winsorized_x} / Y ${caliber.winsorized_y} 个值`
                : ""}
            </span>
          </div>
        </div>

        <div className="alpha-block">
          <p className="alpha-label">显著性水平 α</p>
          <p className="alpha-value num">{alpha.toFixed(2)}</p>
          <input
            className="alpha-slider"
            type="range"
            min="0.01"
            max="0.20"
            step="0.01"
            value={alpha}
            onChange={(event) => setAlpha(Number(event.target.value))}
          />
          <div className="alpha-scale">
            <span>0.01</span>
            <span>0.05</span>
            <span>0.10</span>
            <span>0.15</span>
            <span>0.20</span>
          </div>
        </div>
      </div>

      <div className="method-cards">
        {panel.rows.map((row) => (
          <button
            key={row.method}
            type="button"
            className={`method-card ${row.method === activeRow.method ? "is-active" : ""}`}
            onClick={() => setActiveMethod(row.method)}
          >
            <div className="method-card-head">
              <b>{row.label}</b>
              {row.method === panel.current_method && (
                <span className="badge badge-ok">当前方案</span>
              )}
            </div>
            <p className="num">p = {formatNumber(row.p_value)}</p>
            <p className="num">估计 {formatNumber(row.estimate)}</p>
            <span className="method-note">
              {row.null_kind === "t" ? "H0 理论分布" : "模拟零分布"}
            </span>
          </button>
        ))}
      </div>

      <div
        className={
          decision === "reject"
            ? "verdict-banner is-reject"
            : decision === "not_reject"
              ? "verdict-banner is-keep"
              : "verdict-banner is-neutral"
        }
        role="status"
      >
        <b>{activeRow.label}</b>
        <span>H0：{activeRow.h0}</span>
        <span>
          α={alpha.toFixed(2)} →{" "}
          {decision === "reject"
            ? "拒绝 H0"
            : decision === "not_reject"
              ? "不拒绝 H0"
              : "无法判定"}
        </span>
      </div>

      <div className="explore-grid">
        <div>
          <h3 className="sub-title">{activeRow.label} · 零分布</h3>
          <NullDistribution
            values={activeRow.null_values}
            curve={activeRow.null_curve}
            observed={activeRow.statistic}
            label={activeRow.label}
            criticalLow={criticalLow}
            criticalHigh={criticalHigh}
            hint={chartHint}
          />
        </div>

        <div>
          <h3 className="sub-title">翻转矩阵</h3>
          <div className="table-wrap matrix-wrap">
            <table className="preview-table">
              <thead>
                <tr>
                  <th>方法</th>
                  {(panel.alpha_grid ?? []).map((item) => (
                    <th key={item} className="num">
                      {item.toFixed(2)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(panel.rows ?? []).map((row) => (
                  <tr key={row.method}>
                    <td>{row.label}</td>
                    {(panel.alpha_grid ?? []).map((item) => {
                      const value =
                        row.p_value === null || row.p_value === undefined
                          ? "unavailable"
                          : row.decision[item.toFixed(2)];
                      return (
                        <td key={item}>
                          <span
                            className={
                              value === "reject"
                                ? "decision is-reject"
                                : value === "not_reject"
                                  ? "decision is-keep"
                                  : "decision"
                            }
                          >
                            {value === "reject" ? "拒绝" : value === "not_reject" ? "不拒绝" : "—"}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="hint">淡红=拒绝 H0，淡绿=不拒绝 H0；横向看每个方法在哪个 α 上翻转。</p>
          <p className="hint">{panel.note}</p>
        </div>
      </div>
    </>
  );
}
