import { useState } from "react";
import { Link } from "react-router-dom";

import MethodName from "./MethodName.jsx";
import ProportionPanel from "./ProportionPanel.jsx";
import Stepper from "./Stepper.jsx";
import TopBar from "./TopBar.jsx";

const VERDICT_LABEL = { pass: "满足", warn: "警示", fail: "不满足", info: "参考" };
const VERDICT_CLASS = { pass: "is-ok", warn: "is-warn", fail: "is-fail" };
const EVIDENCE_LABEL = { evidence: "证据 JSON", report: "证据报告" };

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function formatPct(value, digits = 2) {
  if (value === null || value === undefined) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function formatPp(value) {
  if (value === null || value === undefined) return "—";
  return `${(Number(value) * 100).toFixed(2)} pp`;
}

function MethodComparison({ comparison, pHat }) {
  const methods = comparison?.methods ?? [];
  if (!methods.length) {
    return <p className="hint">方法对比数据不可用。</p>;
  }
  const lows = methods.map((item) => item.low);
  const highs = methods.map((item) => item.high);
  const pad = Math.max((Math.max(...highs) - Math.min(...lows)) * 0.18, 0.006);
  const axisLow = Math.max(0, Math.min(...lows) - pad);
  const axisHigh = Math.min(1, Math.max(...highs) + pad);
  const span = axisHigh - axisLow || 1;
  const left = (value) => ((value - axisLow) / span) * 100;
  const width = (low, high) => ((high - low) / span) * 100;

  return (
    <div className="prop-method-compare">
      {methods.map((item) => (
        <div className="prop-method-row" key={item.method}>
          <div className="prop-method-label">
            <b>
              <MethodName code={item.method} label={item.label} />
            </b>
            <span>{item.method === "wilson" ? "正式方法" : "对照方法"}</span>
          </div>
          <div className="prop-track">
            <span
              className={item.method === "wilson" ? "prop-range" : "prop-range is-cp"}
              style={{ left: `${left(item.low)}%`, width: `${width(item.low, item.high)}%` }}
            />
            {pHat !== null && pHat !== undefined && (
              <span className="prop-point" style={{ left: `${left(pHat)}%` }} />
            )}
          </div>
          <div className="prop-method-value">
            <span className="num">[{formatPct(item.low)}, {formatPct(item.high)}]</span>
            <span>{formatPp(item.width)}</span>
          </div>
        </div>
      ))}
      <div className="prop-axis-labels">
        <span>{formatPct(axisLow)}</span>
        <span>横轴放大</span>
        <span>{formatPct(axisHigh)}</span>
      </div>
    </div>
  );
}

function SampleFlow({ descriptive }) {
  const events = descriptive.events ?? 0;
  const nonEvents = descriptive.non_events ?? 0;
  const total = events + nonEvents;
  const eventShare = total > 0 ? (events / total) * 100 : 0;
  return (
    <>
      <div className="prop-stack">
        <div className="prop-stack-events" style={{ width: `${eventShare}%` }}>
          事件 {formatCount(events)} · {eventShare.toFixed(1)}%
        </div>
        <div className="prop-stack-nonevents" style={{ width: `${100 - eventShare}%` }}>
          非事件 {formatCount(nonEvents)} · {(100 - eventShare).toFixed(1)}%
        </div>
      </div>
      <div className="prop-flow">
        <span>原始 <b>{formatCount(descriptive.n_total_raw)}</b></span>
        <span>去重 <b>{formatCount(descriptive.excluded_duplicates)}</b></span>
        <span>A 后 <b>{formatCount(descriptive.n_after_a)}</b></span>
        <span>缺失 <b>{formatCount(descriptive.missing_total)}</b></span>
        <span>哨兵 <b>{formatCount(descriptive.missing_sentinel)}</b></span>
        <span className="is-strong">分析 <b>{formatCount(descriptive.n_analysis)}</b></span>
      </div>
      <p className="hint">缺失与哨兵不进入分母；本卡不做插补。</p>
    </>
  );
}

function MainTab({ data }) {
  const result = data.result ?? {};
  const descriptive = data.blocks?.descriptive ?? {};
  const comparison = data.card_extras?.method_comparison;

  return (
    <>
      <section className="card conclusion-card">
        <div className="card-head">
          <div>
            <p className="kicker">Main conclusion</p>
            <h2>样本比例与 95% CI</h2>
          </div>
          <span className="badge badge-ok">Wilson 95% CI</span>
        </div>

        <p className="conclusion-sentence">
          {descriptive.column} 中「事件 = {descriptive.event_level_label}」的样本比例为{" "}
          <b>{formatPct(result.p_hat)}</b>，95% CI{" "}
          <b>[{formatPct(result.ci_wilson?.[0])}, {formatPct(result.ci_wilson?.[1])}]</b>。
        </p>
        <p className="conclusion-direction">
          这是样本估计，不是总体真值；本卡没有 H0，也没有 p 值。
        </p>

        <dl className="conclusion-stats">
          <div>
            <dt>样本比例 p̂</dt>
            <dd className="num">{formatPct(result.p_hat)}</dd>
          </div>
          <div>
            <dt>Wilson 95% CI</dt>
            <dd className="num">
              {formatPct(result.ci_wilson?.[0])} ~ {formatPct(result.ci_wilson?.[1])}
            </dd>
          </div>
          <div>
            <dt>CP 95% CI</dt>
            <dd className="num">
              {formatPct(result.ci_clopper_pearson?.[0])} ~{" "}
              {formatPct(result.ci_clopper_pearson?.[1])}
            </dd>
          </div>
          <div>
            <dt>分析样本</dt>
            <dd className="num">{formatCount(result.n_analysis)}</dd>
          </div>
          <div>
            <dt>事件 / 非事件</dt>
            <dd className="num">
              {formatCount(result.events)} / {formatCount(result.non_events)}
            </dd>
          </div>
          <div>
            <dt>缺失率</dt>
            <dd className="num">{formatPct(descriptive.missing_rate, 1)}</dd>
          </div>
        </dl>

        <p className="hint">
          95% CI 表示长期覆盖率，不是「p 落在本次区间内的概率是 95%」；0 事件也不等于总体比例为 0。
        </p>
      </section>

      <section className="card">
        <div className="card-head">
          <div>
            <h2>方法对比：Wilson vs Clopper-Pearson</h2>
            <p className="card-sub">
              两种方法估计同一个 p，只是区间构造不同；横轴按本次区间放大。
            </p>
          </div>
          <span className="card-note">不是两个检验</span>
        </div>
        <MethodComparison comparison={comparison} pHat={result.p_hat} />
      </section>

      <section className="card">
        <div className="card-head">
          <h2>样本流与事件构成</h2>
          <span className="card-note">p̂ 的分子和分母</span>
        </div>
        <SampleFlow descriptive={descriptive} />
      </section>
    </>
  );
}

function SupportTab({ data, sessionId }) {
  const descriptive = data.blocks?.descriptive ?? {};
  const caliber = data.blocks?.caliber ?? {};
  const preconditions = data.blocks?.preconditions ?? [];
  const boundary = data.blocks?.boundary ?? data.boundary ?? [];
  const evidence = data.evidence ?? {};

  return (
    <>
      <section className="card">
        <div className="card-head">
          <h2>口径与 A 摘要</h2>
          <span className="card-note">只读，来自引擎</span>
        </div>
        <dl className="facts">
          <div>
            <dt>事件列</dt>
            <dd>{descriptive.column}</dd>
          </div>
          <div>
            <dt>事件水平</dt>
            <dd>{descriptive.event_level_label}</dd>
          </div>
          <div>
            <dt>目标列</dt>
            <dd>{caliber.target ?? "—"}</dd>
          </div>
          <div>
            <dt>目标是否用于推断</dt>
            <dd>{caliber.target_used_for_inference ? "是" : "否"}</dd>
          </div>
          <div>
            <dt>正式方法</dt>
            <dd>{caliber.method}</dd>
          </div>
          <div>
            <dt>对照方法</dt>
            <dd>{caliber.comparison_method}</dd>
          </div>
          <div>
            <dt>α</dt>
            <dd className="num">{caliber.alpha}</dd>
          </div>
          <div>
            <dt>分析样本</dt>
            <dd className="num">{formatCount(descriptive.n_analysis)}</dd>
          </div>
        </dl>
        <p className="hint">
          目标列仅作项目级口径；若选中的就是目标列，则作为事件列使用，事件水平默认正类。
        </p>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>前提</h2>
          <span className="card-note">{preconditions.length} 条</span>
        </div>
        <div className="table-wrap">
          <table className="type-table">
            <thead>
              <tr>
                <th>前提</th>
                <th>判定</th>
                <th>处理</th>
              </tr>
            </thead>
            <tbody>
              {preconditions.map((item) => (
                <tr key={item.id}>
                  <td>{item.name}</td>
                  <td>
                    <span className={`chip ${VERDICT_CLASS[item.verdict] ?? ""}`}>
                      {VERDICT_LABEL[item.verdict] ?? item.verdict}
                    </span>
                  </td>
                  <td>{item.handling}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>方法与证据</h2>
          <span className="card-note">{evidence.available ? "可下载" : "无正式证据"}</span>
        </div>
        <p className="why">解释来源：{data.explanation?.source ?? "template"}（模板，无 AI 数字）</p>
        <p className="hint">{data.explanation?.text}</p>
        {evidence.available ? (
          <div className="evidence-links">
            {(evidence.files ?? []).map((kind) => (
              <a
                key={kind}
                className="btn btn-secondary"
                href={`/api/sessions/${sessionId}/evidence/${kind}`}
              >
                下载 {EVIDENCE_LABEL[kind] ?? kind}
              </a>
            ))}
          </div>
        ) : (
          <p className="hint">当前结果没有正式证据包。</p>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <h2>结论边界</h2>
        </div>
        <ul className="boundary-list">
          {boundary.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </>
  );
}

export default function ProportionResult({ data, sessionId }) {
  const result = data.result ?? {};
  const descriptive = data.blocks?.descriptive ?? {};
  const [tab, setTab] = useState("main");

  return (
    <>
      <TopBar note="Step 04 · 分析结果" />

      <main className="container page">
        <div className="page-head result-head">
          <div>
            <Link className="back-link" to="/variables">
              ← 返回变量与方案
            </Link>
            <p className="kicker">STEP 04 · RESULT</p>
            <h1>单组比例</h1>
            <p className="lede">
              {descriptive.column} · 事件 = {descriptive.event_level_label} · n=
              {formatCount(result.n_analysis)} · Wilson 95% CI
            </p>
            <Stepper active={3} />
          </div>
          <span className={data.status === "verified" ? "badge badge-ok" : "badge badge-warn"}>
            {data.status}
          </span>
        </div>

        <div className="tabs" role="tablist">
          <button
            className={tab === "main" ? "tab is-active" : "tab"}
            type="button"
            onClick={() => setTab("main")}
          >
            主结论
          </button>
          <button
            className={tab === "explore" ? "tab is-active" : "tab"}
            type="button"
            onClick={() => setTab("explore")}
          >
            探索性检验
          </button>
          <button
            className={tab === "support" ? "tab is-active" : "tab"}
            type="button"
            onClick={() => setTab("support")}
          >
            可信支撑
          </button>
        </div>

        {tab === "explore" ? (
          <section className="card">
            <div className="card-head">
              <div>
                <h2>探索性检验 / 稳健性面板</h2>
                <p className="card-sub">
                  主结论不变；这里展示精度曲线与覆盖模拟，不进入正式证据包。
                </p>
              </div>
              <span className="card-note">演示与教学</span>
            </div>
            <ProportionPanel sessionId={sessionId} pHat={result.p_hat} />
          </section>
        ) : tab === "support" ? (
          <SupportTab data={data} sessionId={sessionId} />
        ) : (
          <MainTab data={data} />
        )}
      </main>
    </>
  );
}
