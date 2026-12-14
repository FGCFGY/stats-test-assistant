import { useState } from "react";

import { Link } from "react-router-dom";

import MethodName from "../components/MethodName.jsx";
import RunProgress from "../components/RunProgress.jsx";
import ScatterPlot from "../components/ScatterPlot.jsx";

const METHOD_LABELS = {
  pearson: "Pearson 相关",
  spearman: "Spearman 秩相关",
  permutation_corr: "置换相关检验",
};

const METHOD_NOTES = {
  pearson: "线性关系；对离群点敏感",
  spearman: "单调关系；对偏态与离群更稳",
  permutation_corr: "以 Pearson r 为统计量的独立性检验",
};

const VERDICT_LABEL = { pass: "满足", warn: "提示", fail: "不满足", info: "参考" };
const VERDICT_CLASS = { pass: "is-ok", warn: "is-warn", fail: "is-fail" };

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

export default function RelationPanel({
  candidates,
  x,
  y,
  onX,
  onY,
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
  pair,
  useLlm,
  onUseLlm,
}) {
  const warnings = (prepared?.preconditions ?? []).filter(
    (item) => item.verdict === "warn",
  );
  const blocked = prepared?.block_reason;
  const methodId = prepared?.method?.method;

  return (
    <>
      <section className="card">
        <div className="card-head">
          <div>
            <h2>选择两个变量</h2>
            <p className="card-sub">
              只列连续与计数列；计数列按连续处理。分类、有序分类不在本期范围。
            </p>
          </div>
          <span className="card-note">关系 · 两变量相关</span>
        </div>

        <div className="form-row">
          <label className="field">
            <span>变量 X</span>
            <select value={x} disabled={busy} onChange={(event) => onX(event.target.value)}>
              {candidates.map((item) => (
                <option key={item.name} value={item.name} disabled={item.name === y}>
                  {item.name}（{item.type}，缺失 {(item.missing_rate * 100).toFixed(1)}%）
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>变量 Y</span>
            <select value={y} disabled={busy} onChange={(event) => onY(event.target.value)}>
              {candidates.map((item) => (
                <option key={item.name} value={item.name} disabled={item.name === x}>
                  {item.name}（{item.type}，缺失 {(item.missing_rate * 100).toFixed(1)}%）
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="selection-actions">
          <button
            className="btn btn-primary"
            type="button"
            disabled={busy || !x || !y || x === y}
            onClick={() => onGenerate()}
          >
            {busy ? "正在检查前提…" : prepared ? "重新生成方案" : "生成方案"}
          </button>
          <label className="ai-check">
            <input
              type="checkbox"
              checked={useLlm}
              disabled={busy}
              onChange={(event) => onUseLlm(event.target.checked)}
            />
            使用 AI 选方法
          </label>
          <span className="hint">方法由规则推荐，可在下方改用其他方法；改变量后方案失效。</span>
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
          <p className="hint">阻断不生成任何统计数字；请调整变量或数据口径后重新生成方案。</p>
        </section>
      )}

      {prepared && !blocked && prepared.method && (
        <section className="scheme-card card">
          <div className="scheme-head">
            <div>
              <p className="kicker">Generated plan</p>
              <h2>方案确认</h2>
              <p className="card-sub">
                三个方法检验的是三种「关系」定义；不一致不代表结论不稳，而是关系形态不同。
              </p>
            </div>
            <span className="badge badge-ok">已生成</span>
          </div>

          {pair && (
            <div className="scatter-block">
              <div className="scatter-frame">
                <ScatterPlot data={pair} height={170} />
              </div>
              <p className="scatter-note">
                图只用于判断关系形状，不作为结论；同一 X 对应多个 Y 属正常（X 为计数列时更明显）。
                成对样本 {formatCount(pair.n_pairs)}
                {pair.sampled ? `，已等距抽样至 ${formatCount(pair.n_points)} 点` : ""}
                {pair.excluded_pair_missing
                  ? `，剔除缺失 ${formatCount(pair.excluded_pair_missing)} 对`
                  : ""}
                {pair.excluded_pair_missing_sentinel
                  ? `，其中哨兵转缺失 ${formatCount(pair.excluded_pair_missing_sentinel)} 对`
                  : ""}
                。
              </p>
            </div>
          )}

          <div className="relation-method-grid">
            {Object.keys(METHOD_LABELS).map((id) => (
              <button
                key={id}
                type="button"
                className={id === methodId ? "relation-method is-active" : "relation-method"}
                disabled={busy}
                onClick={() => onGenerate(id)}
              >
                <b>
                  <MethodName code={id} label={METHOD_LABELS[id]} />
                </b>
                <span>{METHOD_NOTES[id]}</span>
                {id === methodId && <i>当前方案</i>}
              </button>
            ))}
          </div>

          <p className="why">理由：{prepared.method.why}</p>

          <div className="plan-grid">
            <div>
              <span>α</span>
              <b className="num">{prepared.method.params.alpha} · 双侧</b>
            </div>
            <div>
              <span>成对样本</span>
              <b className="num">{formatCount(prepared.sample.n_pairs)}</b>
            </div>
            <div>
              <span>成对缺失</span>
              <b className="num">{formatCount(prepared.sample.excluded_pair_missing)}</b>
            </div>
            <div>
              <span>方法来源</span>
              <b>{prepared.method.source === "user" ? "用户改选" : prepared.method.source === "agent1" ? "AI 选择" : prepared.method.source === "fallback" ? "兜底" : "规则推荐"}</b>
            </div>
          </div>

          <div className="chips">
            {prepared.preconditions.map((item) => (
              <span key={item.id} className={`chip ${VERDICT_CLASS[item.verdict] ?? ""}`}>
                {item.name} {VERDICT_LABEL[item.verdict] ?? item.verdict}
              </span>
            ))}
          </div>

          {prepared.preconditions
            .filter(
              (item) =>
                item.verdict === "info" &&
                (item.id === "pre_skew" || item.id === "pre_outlier"),
            )
            .map((item) => (
              <p className="hint" key={item.id}>
                {item.name}提示：{item.handling}
              </p>
            ))}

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
              hint="进度按后端已完成的置换次数实时更新，计算完成前不展示中间数字。"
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
          选好两列后生成方案，这里会显示推荐方法、前提检查、提示与结论边界。
        </p>
      )}

      <p className="hint">
        目标列仅用于项目级数据口径，本卡不使用目标列。
        <Link to="/data"> 调整数据与口径</Link>
      </p>
    </>
  );
}
