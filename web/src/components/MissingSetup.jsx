import RunProgress from "./RunProgress.jsx";

const SEVERITY_LABEL = {
  low: "低",
  medium: "中",
  high: "高",
  very_high: "很高",
};
const SEVERITY_CLASS = {
  low: "is-ok",
  medium: "is-warn",
  high: "is-warn",
  very_high: "is-fail",
};

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function formatPct(value, digits = 1) {
  if (value === null || value === undefined) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export default function MissingSetup({
  candidates,
  selected,
  onToggle,
  onToggleAll,
  prepared,
  onGenerate,
  onRun,
  prepareState,
  runState,
  runMessage,
  progressJob,
  busy,
}) {
  const selectedSet = new Set(selected);
  const allSelected =
    candidates.length > 0 && selected.length === candidates.length;
  const blocked = prepared?.block_reason;

  return (
    <>
      <section className="card">
        <div className="card-head">
          <div>
            <h2>选择检查列</h2>
            <p className="card-sub">
              默认全选所有列；可以取消不想看的列。至少保留 1 列，缺失率按 A 后的工作数据计算。
            </p>
          </div>
          <span className="card-note">质量 · 缺失率与模式</span>
        </div>

        <div className="quality-toolbar">
          <span className="hint">
            已选 <b>{selected.length}</b> / {candidates.length} 列
          </span>
          <div className="prop-actions">
            <button
              className="btn btn-secondary"
              type="button"
              disabled={busy || allSelected}
              onClick={() => onToggleAll(true)}
            >
              全选
            </button>
            <button
              className="btn btn-secondary"
              type="button"
              disabled={busy || selected.length === 0}
              onClick={() => onToggleAll(false)}
            >
              清空
            </button>
          </div>
        </div>

        <div className="quality-column-picker">
          {candidates.map((item) => (
            <label className="quality-column-item" key={item.name}>
              <input
                type="checkbox"
                checked={selectedSet.has(item.name)}
                disabled={busy}
                onChange={() => onToggle(item.name)}
              />
              <span className="quality-column-name">
                {item.name}
                <span className="quality-column-meta">
                  {item.type}
                  {item.is_target ? " · 目标列" : ""}
                  {item.is_id ? " · ID" : ""}
                  {item.is_constant ? " · 常量" : ""}
                </span>
              </span>
              <span className="quality-column-rate">{formatPct(item.missing_rate)}</span>
            </label>
          ))}
        </div>

        <div className="selection-actions">
          <button
            className="btn btn-primary"
            type="button"
            disabled={busy || selected.length === 0}
            onClick={onGenerate}
          >
            {busy ? "正在检查…" : prepared ? "重新生成方案" : "生成检查方案"}
          </button>
          <span className="hint">
            本卡只做描述性检查，没有 p 值、没有置信区间，也不接 AI。
          </span>
        </div>

        {prepareState.status === "error" && (
          <div className="load-status is-error" role="alert">
            <b>方案生成失败</b>
            <span>{prepareState.message}</span>
          </div>
        )}
      </section>

      {blocked && (
        <section className="card blocked-card">
          <div className="card-head">
            <h2>方案被阻断</h2>
            <span className="badge badge-danger">blocked</span>
          </div>
          <p className="blocked-reason">{blocked}</p>
          <p className="hint">A 去重后没有可用行，不展示统计数字，也不生成正式证据。</p>
        </section>
      )}

      {prepared && !blocked && (
        <section className="scheme-card card">
          <div className="scheme-head">
            <div>
              <p className="kicker">Generated plan</p>
              <h2>检查方案</h2>
              <p className="card-sub">
                按列缺失、行级缺失模式与 complete-case；只描述，不替用户决定删除或填补。
              </p>
            </div>
            <span className="badge badge-ok">已生成</span>
          </div>

          <div className="plan-grid">
            <div>
              <span>检查列</span>
              <b className="num">{formatCount(prepared.summary.n_columns)}</b>
            </div>
            <div>
              <span>A 后行数</span>
              <b className="num">{formatCount(prepared.summary.n_after_a)}</b>
            </div>
            <div>
              <span>完整行</span>
              <b className="num">{formatCount(prepared.summary.n_complete)}</b>
            </div>
            <div>
              <span>排除行</span>
              <b className="num">{formatCount(prepared.summary.n_excluded)}</b>
            </div>
            <div>
              <span>排除比例</span>
              <b className="num">{formatPct(prepared.summary.excluded_rate)}</b>
            </div>
            <div>
              <span>缺失模式</span>
              <b className="num">{formatCount(prepared.patterns.n_patterns_total)}</b>
            </div>
          </div>

          <div className="table-wrap quality-table-wrap">
            <table className="type-table">
              <thead>
                <tr>
                  <th>列</th>
                  <th>类型</th>
                  <th>缺失</th>
                  <th>原生</th>
                  <th>哨兵</th>
                  <th>缺失率</th>
                  <th>分段</th>
                </tr>
              </thead>
              <tbody>
                {prepared.columns.map((item) => (
                  <tr key={item.name}>
                    <td>
                      {item.name}
                      {item.is_target ? " · 目标" : ""}
                    </td>
                    <td>{item.type}</td>
                    <td className="num">{formatCount(item.n_missing_total)}</td>
                    <td className="num">{formatCount(item.n_missing_native)}</td>
                    <td className="num">{formatCount(item.n_missing_sentinel)}</td>
                    <td className="num">{formatPct(item.missing_rate, 2)}</td>
                    <td>
                      <span className={`chip ${SEVERITY_CLASS[item.severity] ?? ""}`}>
                        {SEVERITY_LABEL[item.severity] ?? item.severity}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="card-head" style={{ marginTop: 14 }}>
            <h3>行缺失模式（Top 10 + 其他）</h3>
            <span className="card-note">
              全缺失行 {formatCount(prepared.patterns.all_missing_rows)} · 无缺失行{" "}
              {formatCount(prepared.patterns.no_missing_rows)}
            </span>
          </div>
          <div className="table-wrap">
            <table className="type-table">
              <thead>
                <tr>
                  <th>模式</th>
                  <th>缺失列</th>
                  <th>行数</th>
                  <th>占比</th>
                </tr>
              </thead>
              <tbody>
                {prepared.patterns.top_patterns.map((item) => (
                  <tr key={item.pattern_id}>
                    <td className="mono">{item.pattern_id}</td>
                    <td>{item.missing_columns.join("、") || "无缺失"}</td>
                    <td className="num">{formatCount(item.n_rows)}</td>
                    <td className="num">{formatPct(item.row_share, 2)}</td>
                  </tr>
                ))}
                {prepared.patterns.other_patterns.n_patterns > 0 && (
                  <tr>
                    <td>其他模式</td>
                    <td>—</td>
                    <td className="num">
                      {formatCount(prepared.patterns.other_patterns.n_rows)}
                    </td>
                    <td className="num">
                      {formatPct(prepared.patterns.other_patterns.row_share, 2)}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="quality-complete">
            <b>Complete-case：</b>完整行 {formatCount(prepared.complete_case.n_complete)}，
            排除 {formatCount(prepared.complete_case.n_excluded)} 行（
            {formatPct(prepared.complete_case.excluded_rate)}）。本卡不替用户决定删除或填补。
          </div>

          <div className="scheme-actions">
            <button
              className="btn btn-primary"
              type="button"
              disabled={busy || runState === "loading"}
              onClick={onRun}
            >
              {runState === "loading" ? "正在计算…" : "开始检查"}
            </button>
            <span className="hint">
              {runState === "loading"
                ? "计算完成前不展示任何中间数字。"
                : "方案已确认，可以开始检查。"}
            </span>
          </div>

          {runState === "loading" && (
            <RunProgress
              job={progressJob}
              hint="本卡为闭式计算，通常很快完成；进度按后端阶段实时更新。"
            />
          )}

          {runState === "error" && (
            <div className="load-status is-error" role="alert">
              <b>检查失败</b>
              <span>{runMessage || "请重试；若反复失败，请返回修改检查列。"}</span>
            </div>
          )}
        </section>
      )}

      {!prepared && prepareState.status !== "loading" && (
        <p className="hint scheme-empty">
          生成方案后，这里会显示按列缺失、行模式与 complete-case。
        </p>
      )}
    </>
  );
}
