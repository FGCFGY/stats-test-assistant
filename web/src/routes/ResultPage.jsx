import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { fetchPanel, fetchResult } from "../api/client.js";
import MissingResult from "../components/MissingResult.jsx";
import MethodName from "../components/MethodName.jsx";
import NullDistribution from "../components/NullDistribution.jsx";
import ProportionResult from "../components/ProportionResult.jsx";
import RelationResult from "../components/RelationResult.jsx";
import Stepper from "../components/Stepper.jsx";
import TopBar from "../components/TopBar.jsx";
import { useSession } from "../state/SessionContext.jsx";

const TABS = [
  { id: "conclusion", label: "主结论" },
  { id: "explore", label: "探索性检验" },
  { id: "support", label: "可信支撑" },
];

const VERDICT_LABEL = { pass: "满足", warn: "警示", fail: "不满足", info: "参考" };
const VERDICT_CLASS = { pass: "is-ok", warn: "is-warn", fail: "is-fail" };

function formatNum(value, digits = 4) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return String(Number(number.toPrecision(digits)));
}

function formatP(value) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  if (number < 0.001) return "< 0.001";
  return Number(number.toPrecision(4)).toString();
}

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function CIBar({ estimate, low, high, alpha }) {
  if (low === null || high === null || estimate === null) {
    return <p className="hint">均值差或置信区间不可用。</p>;
  }
  const lo = Math.min(low, 0);
  const hi = Math.max(high, 0);
  const span = hi - lo || 1;
  const left = ((low - lo) / span) * 100;
  const width = ((high - low) / span) * 100;
  const point = ((estimate - lo) / span) * 100;
  const zero = ((0 - lo) / span) * 100;
  return (
    <div className="ci-block">
      <div className="ci-track">
        <span className="ci-range" style={{ left: `${left}%`, width: `${width}%` }} />
        <span className="ci-zero" style={{ left: `${zero}%` }} />
        <span className="ci-point" style={{ left: `${point}%` }} />
      </div>
      <div className="ci-labels">
        <span className="num">{formatNum(low, 5)}</span>
        <span className="ci-caption">
          95% CI · 均值差 {formatNum(estimate)} · α={alpha}
        </span>
        <span className="num">{formatNum(high, 5)}</span>
      </div>
    </div>
  );
}

function DecisionCell({ decision }) {
  if (decision === "reject") return <span className="decision is-reject">拒绝</span>;
  if (decision === "not_reject") return <span className="decision is-keep">不拒绝</span>;
  return <span className="decision">—</span>;
}

function ConclusionTab({ data }) {
  const test = data.blocks.test;
  const estimate = data.blocks.estimate;
  const descriptive = data.blocks.descriptive;
  const effects = estimate?.effect_sizes ?? data.test?.effect_sizes ?? [];
  const hedges = effects.find((item) => item.name === "hedges_g");
  const auc = effects.find((item) => item.name === "auc");
  const significant = test?.decision === "拒绝 H0";
  const g1 = descriptive?.groups?.[0] ?? data.facts.group1;
  const g2 = descriptive?.groups?.[1] ?? data.facts.group2;

  return (
    <>
      <section className="card conclusion-card">
        <div className="card-head">
          <div>
            <p className="kicker">Main conclusion</p>
            <h2>
              {significant ? "已检出统计显著差异" : "未发现统计显著差异"}
            </h2>
          </div>
          <span className={significant ? "badge badge-ok" : "badge badge-muted"}>
            {test?.decision ?? "—"}
          </span>
        </div>

        <p className="conclusion-sentence">
          {g1?.label} 组与 {g2?.label} 组的 <b>{descriptive?.variable}</b> 均值
          {significant ? "存在" : "未发现"}统计显著差异（α={test?.alpha ?? 0.05}）。
        </p>
        <p className="conclusion-direction">方向：{estimate?.direction ?? "—"}；本结果不说明因果。</p>

        <dl className="conclusion-stats">
          <div>
            <dt>均值差</dt>
            <dd className="num">{formatNum(estimate?.estimate)}</dd>
          </div>
          <div>
            <dt>p 值</dt>
            <dd className="num">{formatP(test?.p_value)}</dd>
          </div>
          <div>
            <dt>Hedges&apos; g</dt>
            <dd className="num">{formatNum(hedges?.value)}</dd>
          </div>
          <div>
            <dt>AUC</dt>
            <dd className="num">{formatNum(auc?.value)}</dd>
          </div>
          <div>
            <dt>分析样本</dt>
            <dd className="num">{formatCount(data.sample_flow.n_analysis)}</dd>
          </div>
          <div>
            <dt>B 值</dt>
            <dd className="num">{data.test?.bootstrap_B ?? "—"}</dd>
          </div>
        </dl>

        <CIBar
          estimate={estimate?.estimate ?? null}
          low={estimate?.ci?.[0] ?? null}
          high={estimate?.ci?.[1] ?? null}
          alpha={test?.alpha ?? 0.05}
        />

        <p className="hint">
          分组：{g1?.label} n={formatCount(g1?.n)} / {g2?.label} n={formatCount(g2?.n)}；
          方法：{data.method?.label ?? data.test?.method}。
        </p>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>描述统计</h2>
          <span className="card-note">只读，来自引擎</span>
        </div>
        <table className="type-table">
          <thead>
            <tr>
              <th>组</th>
              <th>n</th>
              <th>均值</th>
              <th>中位数</th>
              <th>SD</th>
              <th>偏度</th>
            </tr>
          </thead>
          <tbody>
            {[g1, g2].filter(Boolean).map((group) => (
              <tr key={group.label}>
                <td>{group.label}</td>
                <td className="num">{formatCount(group.n)}</td>
                <td className="num">{formatNum(group.mean)}</td>
                <td className="num">{formatNum(group.median)}</td>
                <td className="num">{formatNum(group.sd)}</td>
                <td className="num">{formatNum(group.skewness)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}

function ExploreTab({ sessionId }) {
  const [panel, setPanel] = useState({ status: "loading", data: null, message: "" });
  const [caliber, setCaliber] = useState({ missing: "", outlier: "" });
  const [alpha, setAlpha] = useState(0.05);
  const [selectedId, setSelectedId] = useState(null);

  function loadPanel(payload) {
    setPanel({ status: "loading", data: null, message: "" });
    fetchPanel(sessionId, payload)
      .then((data) => {
        setPanel({ status: "ready", data, message: "" });
        const applied = data.sample?.caliber ?? {};
        setCaliber({
          missing: applied.missing ?? data.options.default.missing,
          outlier: applied.outlier ?? data.options.default.outlier,
        });
      })
      .catch((err) => setPanel({ status: "error", data: null, message: err.message }));
  }

  useEffect(() => {
    loadPanel({});
  }, [sessionId]);

  if (panel.status === "loading") {
    return (
      <div className="load-status is-loading" role="status">
        <b>正在生成稳健性面板…</b>
      </div>
    );
  }
  if (panel.status === "error") {
    return (
      <div className="load-status is-error" role="alert">
        <b>面板生成失败</b>
        <span>{panel.message}</span>
        <button className="btn btn-secondary" type="button" onClick={() => loadPanel({})}>
          重试
        </button>
      </div>
    );
  }

  const data = panel.data;
  const methods = data.run.methods;
  const main = methods.find((item) => item.is_main) ?? methods[0];
  const hasChart = (item) =>
    Boolean(item.null_values?.length) ||
    Boolean(item.null_curve?.x?.length > 1);
  const withChart =
    methods.find((item) => item.is_main && hasChart(item)) ??
    methods.find((item) => hasChart(item)) ??
    main;
  const selected = methods.find((item) => item.method_id === selectedId) ?? withChart;
  const matrix = data.flip_matrix;
  const crit = selected.crit?.[alpha.toFixed(2)];
  const selectedDecision =
    selected.p_value !== null && selected.p_value !== undefined && selected.p_value < alpha
      ? "reject"
      : "not_reject";

  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>探索性检验</h2>
          <p className="card-sub">
            主结论不变；这里只展示不同方法、不同口径下结论是否一致。
          </p>
        </div>
        <span className="card-note">{data.is_default ? "主结论口径" : "面板口径"}</span>
      </div>

      <div className="panel-controls">
        <div className="caliber-block">
          <div className="form-row">
            <label className="field">
              <span>缺失值口径</span>
              <select
                value={caliber.missing}
                onChange={(event) =>
                  setCaliber((value) => ({ ...value, missing: event.target.value }))
                }
              >
                {data.options.missing.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>离群值口径</span>
              <select
                value={caliber.outlier}
                onChange={(event) =>
                  setCaliber((value) => ({ ...value, outlier: event.target.value }))
                }
              >
                {data.options.outlier.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="caliber-actions">
            <button
              className="btn btn-primary"
              type="button"
              onClick={() => loadPanel({ missing: caliber.missing, outlier: caliber.outlier })}
            >
              应用口径
            </button>
            <button className="btn btn-secondary" type="button" onClick={() => loadPanel({})}>
              恢复主结论口径
            </button>
            <span className="hint">
              当前{data.is_default ? "采用主结论口径" : "为面板口径"} · n=
              {formatCount(data.sample?.n_after)}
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
            max="0.2"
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
        {methods.map((method) => {
          return (
            <button
              key={method.method_id}
              type="button"
              className={`method-card ${selected.method_id === method.method_id ? "is-active" : ""}`}
              onClick={() => setSelectedId(method.method_id)}
            >
              <div className="method-card-head">
                <b>
                  <MethodName code={method.method_id} label={method.label} />
                </b>
                {method.is_main && <span className="badge badge-ok">主方法</span>}
              </div>
              <p className="num">p = {formatP(method.p_value)}</p>
              <p className="num">估计 {formatNum(method.estimate)}</p>
              <span className="method-note">
                {method.null_kind === "t"
                  ? "H0 理论分布"
                  : method.null_kind === "permutation"
                    ? "模拟零分布"
                    : "无零分布"}
              </span>
            </button>
          );
        })}
      </div>

      <div
        className={`verdict-banner ${
          selectedDecision === "reject" ? "is-reject" : "is-keep"
        }`}
        role="status"
      >
        <b>{selected.label}</b>
        <span>H0：μ1 = μ2（两组均值相等）</span>
        <span>
          α={alpha.toFixed(2)} → {selectedDecision === "reject" ? "拒绝 H0" : "不拒绝 H0"}
        </span>
      </div>

      <div className="explore-grid">
        <div>
          <h3 className="sub-title">{selected.label} · 零分布</h3>
          <NullDistribution
            values={selected.null_values}
            curve={selected.null_curve}
            observed={selected.estimate}
            label={selected.label}
            criticalLow={crit?.low ?? null}
            criticalHigh={crit?.high ?? null}
          />
        </div>
        <div>
          <h3 className="sub-title">翻转矩阵</h3>
          <div className="table-wrap matrix-wrap">
            <table className="preview-table">
              <thead>
                <tr>
                  <th>方法</th>
                  {matrix.alpha_grid.map((value) => (
                    <th key={value} className="num">
                      {Number(value).toFixed(2)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.rows.map((row) => (
                  <tr key={row.method_id}>
                    <td>{row.label}</td>
                    {row.decisions.map((decision, index) => (
                      <td key={index}>
                        <DecisionCell decision={decision} />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="hint">{matrix.summary}</p>
          <p className="hint">{data.run.summary}</p>
        </div>
      </div>
    </section>
  );
}

function SupportTab({ data, sessionId }) {
  const evidenceLabels = {
    report: "report.md",
    evidence: "evidence.json",
    data_profile: "data_profile.json",
  };
  const sample = data.sample_flow;
  return (
    <>
      <section className="card">
        <div className="card-head">
          <h2>前提检查</h2>
          <span className="card-note">{data.preconditions.length} 条</span>
        </div>
        <table className="type-table">
          <thead>
            <tr>
              <th>前提</th>
              <th>判定</th>
              <th>处理</th>
              <th>阈值</th>
            </tr>
          </thead>
          <tbody>
            {data.preconditions.map((item) => (
              <tr key={item.id}>
                <td>{item.name}</td>
                <td>
                  <span className={`chip ${VERDICT_CLASS[item.verdict] ?? ""}`}>
                    {VERDICT_LABEL[item.verdict] ?? item.verdict}
                  </span>
                </td>
                <td>{item.handling}</td>
                <td className="type-source">{item.threshold}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>口径与不变量</h2>
          <span className="card-note">
            {data.card.id} · {data.card.version}
          </span>
        </div>
        <dl className="facts">
          <div>
            <dt>分析样本</dt>
            <dd className="num">{formatCount(sample.n_analysis)}</dd>
          </div>
          <div>
            <dt>原始样本</dt>
            <dd className="num">{formatCount(sample.n_total_raw)}</dd>
          </div>
          <div>
            <dt>目标缺失排除</dt>
            <dd className="num">{formatCount(sample.excluded_target_missing)}</dd>
          </div>
          <div>
            <dt>变量缺失排除</dt>
            <dd className="num">{formatCount(sample.excluded_variable_missing_total)}</dd>
          </div>
          <div>
            <dt>去重排除</dt>
            <dd className="num">{formatCount(sample.excluded_duplicates)}</dd>
          </div>
          <div>
            <dt>seed</dt>
            <dd className="num">{data.seed}</dd>
          </div>
          <div>
            <dt>方法参数</dt>
            <dd>{JSON.stringify(data.method?.params ?? {})}</dd>
          </div>
          <div>
            <dt>执行来源</dt>
            <dd>{data.execution_source}</dd>
          </div>
        </dl>
        <ul className="boundary-list">
          {data.invariants.map((item) => (
            <li key={item.id} className={item.passed ? "is-ok" : "is-fail"}>
              {item.passed ? "通过" : "未通过"} · {item.detail}
            </li>
          ))}
        </ul>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>方法与证据</h2>
          <span className="card-note">{data.evidence.available ? "可下载" : "无正式证据"}</span>
        </div>
        <p className="why">理由：{data.method?.why ?? "—"}</p>
        {data.evidence.available ? (
          <div className="evidence-links">
            {data.evidence.files.map((kind) => (
              <a
                key={kind}
                className="btn btn-secondary"
                href={`/api/sessions/${sessionId}/evidence/${kind}`}
              >
                下载 {evidenceLabels[kind] ?? kind}
              </a>
            ))}
          </div>
        ) : data.status === "verified" ? (
          <p className="evidence-inline-error" role="alert">
            {data.evidence.message ?? "证据包写入失败，结论数字仍然有效；可稍后重试计算。"}
          </p>
        ) : (
          <p className="hint">当前结果没有正式证据包（被阻断、失败或探索性结果不生成）。</p>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <h2>结论边界</h2>
        </div>
        <ul className="boundary-list">
          {data.blocks.boundary.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </>
  );
}

export default function ResultPage() {
  const { sessionId, status } = useSession();
  const [state, setState] = useState({ status: "loading", data: null, message: "" });
  const [tab, setTab] = useState("conclusion");

  function loadResult() {
    if (!sessionId) return;
    setState({ status: "loading", data: null, message: "" });
    fetchResult(sessionId)
      .then((data) => setState({ status: "ready", data, message: "" }))
      .catch((err) =>
        setState({
          status: err.code === "RESULT_NOT_FOUND" ? "empty" : "error",
          data: null,
          message: err.message,
        }),
      );
  }

  useEffect(() => {
    loadResult();
  }, [sessionId]);

  if (!sessionId) {
    return (
      <>
        <TopBar note="Step 04 · 分析结果" />
        <main className="container page">
          <div className="status-card">
            <h2>还没有可展示的结果</h2>
            <p>请先上传数据、生成方案并完成计算。</p>
            <Link className="btn btn-primary" to="/">
              回到上传
            </Link>
          </div>
        </main>
      </>
    );
  }

  if (state.status === "loading" || status === "loading") {
    return (
      <>
        <TopBar note="Step 04 · 分析结果" />
        <main className="container page">
          <div className="status-card" role="status">
            <h2>正在读取结果…</h2>
            <p>统计数字在读取完成前不显示。</p>
          </div>
        </main>
      </>
    );
  }

  if (state.status === "empty") {
    return (
      <>
        <TopBar note="Step 04 · 分析结果" />
        <main className="container page">
          <div className="status-card">
            <h2>还没有计算结果</h2>
            <p>{state.message}</p>
            <Link className="btn btn-primary" to="/variables">
              返回变量与方案
            </Link>
          </div>
        </main>
      </>
    );
  }

  if (state.status === "error") {
    return (
      <>
        <TopBar note="Step 04 · 分析结果" />
        <main className="container page">
          <div className="status-card">
            <h2>结果读取失败</h2>
            <p>{state.message}</p>
            <button className="btn btn-primary" type="button" onClick={loadResult}>
              重试
            </button>
          </div>
        </main>
      </>
    );
  }

  const data = state.data;
  if (data.card_id === "missing_profile" && data.run_status !== "blocked" && data.status !== "failed") {
    return <MissingResult data={data} sessionId={sessionId} />;
  }
  if (data.card_id === "prop_one_group" && data.run_status !== "blocked" && data.status !== "failed") {
    return <ProportionResult data={data} sessionId={sessionId} />;
  }
  if (data.card_id === "corr_two_vars" && data.run_status !== "blocked" && data.status !== "failed") {
    return <RelationResult data={data} sessionId={sessionId} />;
  }
  if (data.run_status === "blocked" || data.status === "failed") {
    const blocked = data.run_status === "blocked";
    return (
      <>
        <TopBar note="Step 04 · 分析结果" />
        <main className="container page">
          <div className="status-card">
            <p className="kicker">
              {blocked ? "RUN STATUS · BLOCKED" : "RESULT STATUS · FAILED"}
            </p>
            <h2>{blocked ? "本次计算被阻断" : "本次计算失败"}</h2>
            <p>{blocked ? data.block_reason : data.message ?? "请重试或修改方案。"}</p>
            <p className="hint">
              {blocked
                ? "被阻断时不生成任何统计数字，也不提供证据下载。"
                : "失败时不展示统计数字，也不提供证据下载。"}
            </p>
            <Link className="btn btn-primary" to="/variables">
              返回变量与方案
            </Link>
          </div>
        </main>
      </>
    );
  }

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
            <h1>分析结果</h1>
            <p className="lede">
              {data.facts.variable} · {data.method?.label ?? "—"} · 分析样本{" "}
              {formatCount(data.sample_flow.n_analysis)}
            </p>
            <Stepper active={3} />
          </div>
          <span className={data.status === "verified" ? "badge badge-ok" : "badge badge-warn"}>
            {data.status}
          </span>
        </div>

        {data.status === "experimental" && (
          <div className="banner-warn" role="status">
            探索性结果，未经同等验证，不进入正式证据包。
          </div>
        )}

        <nav className="tabs" aria-label="结果分区">
          {TABS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={tab === item.id ? "tab is-active" : "tab"}
              onClick={() => setTab(item.id)}
            >
              {item.label}
            </button>
          ))}
        </nav>

        {tab === "conclusion" && <ConclusionTab data={data} />}
        {tab === "explore" && <ExploreTab sessionId={sessionId} />}
        {tab === "support" && <SupportTab data={data} sessionId={sessionId} />}
      </main>
    </>
  );
}
