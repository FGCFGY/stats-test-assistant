import RunProgress from "./RunProgress.jsx";

const VERDICT_LABEL = { pass: "满足", warn: "警示", fail: "不满足", info: "参考" };
const VERDICT_CLASS = { pass: "is-ok", warn: "is-warn", fail: "is-fail" };

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

export default function ProportionSetup({
  candidates,
  column,
  eventLevel,
  onColumn,
  onEventLevel,
  prepared,
  onGenerate,
  onRun,
  prepareState,
  runState,
  runMessage,
  progressJob,
  acked,
  onAck,
  busy,
}) {
  const selected = candidates.find((item) => item.name === column);
  const levels = selected?.levels ?? [];
  const warnings = (prepared?.preconditions ?? []).filter(
    (item) => item.verdict === "warn",
  );
  const blocked = prepared?.block_reason;
  const canGenerate =
    Boolean(column) && eventLevel !== "" && eventLevel !== null && eventLevel !== undefined;

  return (
    <>
      <section className="card">
        <div className="card-head">
          <div>
            <h2>选择事件列与事件水平</h2>
            <p className="card-sub">
              只列二分类列；constant 0/1 边界列也会出现。事件水平决定分子，选反了比例会变成 1−p。
            </p>
          </div>
          <span className="card-note">比例与风险 · 单组比例</span>
        </div>

        <div className="form-row">
          <label className="field">
            <span>事件列</span>
            <select
              value={column}
              disabled={busy}
              onChange={(event) => onColumn(event.target.value)}
            >
              {candidates.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}（{item.type}，缺失 {(item.missing_rate * 100).toFixed(1)}%）
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>事件水平</span>
            <select
              value={eventLevel === null || eventLevel === undefined ? "" : eventLevel}
              disabled={busy || levels.length === 0}
              onChange={(event) => onEventLevel(event.target.value)}
            >
              <option value="">请选择事件水平</option>
              {levels.map((item) => (
                <option key={item.index} value={item.index}>
                  {item.label}（计数 {formatCount(item.count)}）
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="selection-actions">
          <button
            className="btn btn-primary"
            type="button"
            disabled={busy || !canGenerate}
            onClick={onGenerate}
          >
            {busy ? "正在检查前提…" : prepared ? "重新生成方案" : "生成方案"}
          </button>
          <span className="hint">
            正式方法固定为 Wilson，Clopper-Pearson 只做对照；本卡不使用 AI 选方法。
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
          <p className="hint">阻断不生成任何统计数字；请调整事件列、事件水平或数据口径后重新生成方案。</p>
        </section>
      )}

      {prepared && !blocked && prepared.method && (
        <section className="scheme-card card">
          <div className="scheme-head">
            <div>
              <p className="kicker">Generated plan</p>
              <h2>方案确认</h2>
              <p className="card-sub">
                本卡只估计比例，不做假设检验；方法对比展示 Wilson 与 Clopper-Pearson 的区间差异。
              </p>
            </div>
            <span className="badge badge-ok">已生成</span>
          </div>

          <div className="method-row">
            <span className="badge badge-ok">正式方法</span>
            <h3>{prepared.method.label}</h3>
            <span className="mono">95% CI · 双侧</span>
            <span className="card-note">对照：Clopper-Pearson</span>
          </div>

          <p className="why">理由：{prepared.method.why}</p>

          <div className="plan-grid">
            <div>
              <span>分析样本</span>
              <b className="num">{formatCount(prepared.sample.n_analysis)}</b>
            </div>
            <div>
              <span>事件 / 非事件</span>
              <b className="num">
                {formatCount(prepared.sample.events)} / {formatCount(prepared.sample.non_events)}
              </b>
            </div>
            <div>
              <span>事件水平</span>
              <b>{prepared.event_level_label}</b>
            </div>
            <div>
              <span>α</span>
              <b className="num">0.05 · 双侧</b>
            </div>
            <div>
              <span>缺失 / 哨兵</span>
              <b className="num">
                {formatCount(prepared.sample.missing_native)} / {formatCount(prepared.sample.missing_sentinel)}
              </b>
            </div>
            <div>
              <span>去重</span>
              <b className="num">{formatCount(prepared.sample.excluded_duplicates)}</b>
            </div>
          </div>

          <div className="chips">
            {prepared.preconditions.map((item) => (
              <span key={item.id} className={`chip ${VERDICT_CLASS[item.verdict] ?? ""}`}>
                {item.name} {VERDICT_LABEL[item.verdict] ?? item.verdict}
              </span>
            ))}
          </div>

          {warnings.length > 0 && (
            <div className="warning-box">
              <p className="warning-title">分析前提示（{warnings.length} 类）</p>
              {warnings.map((item) => (
                <div className="warning-item" key={item.id}>
                  <b>{item.name}</b>
                  <p>{item.handling}</p>
                </div>
              ))}
              <label className="ack">
                <input
                  type="checkbox"
                  checked={acked}
                  onChange={(event) => onAck(event.target.checked)}
                />
                我已知晓以上提示，继续
              </label>
            </div>
          )}

          <div className="scheme-actions">
            <button
              className="btn btn-primary"
              type="button"
              disabled={busy || runState === "loading" || (warnings.length > 0 && !acked)}
              onClick={onRun}
            >
              {runState === "loading" ? "正在计算…" : "开始计算"}
            </button>
            <span className="hint">
              {runState === "loading"
                ? "计算完成前不展示任何中间数字。"
                : warnings.length > 0 && !acked
                  ? "勾选提示后可开始计算。"
                  : "方案已确认，可以开始计算。"}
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
              <b>计算失败</b>
              <span>{runMessage || "请重试；若反复失败，请返回修改方案。"}</span>
            </div>
          )}

          <details className="boundary-box">
            <summary>结论边界（{prepared.boundary.length} 条）</summary>
            <ul>
              {prepared.boundary.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </details>
        </section>
      )}

      {!prepared && prepareState.status !== "loading" && (
        <p className="hint scheme-empty">
          生成方案后，这里会显示事件水平、样本流、前提警示与固定 Wilson 方案。
        </p>
      )}
    </>
  );
}
