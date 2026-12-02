import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { fetchPair } from "../api/client.js";
import CorrelationPanel from "./CorrelationPanel.jsx";
import ScatterPlot from "./ScatterPlot.jsx";
import Stepper from "./Stepper.jsx";
import TopBar from "./TopBar.jsx";

const EVIDENCE_LABELS = { report: "report.md", evidence: "evidence.json" };

function formatNumber(value, digits = 4) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  if (number !== 0 && Math.abs(number) < 0.0001) return "<0.0001";
  return String(Number(number.toPrecision(digits)));
}

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

const SOURCE_LABELS = {
  rule: "规则推荐",
  agent1: "AI 选择",
  user: "用户改选",
  fallback: "兜底",
};

function sourceLabel(source) {
  return SOURCE_LABELS[source] ?? source ?? "—";
}

function SupportTab({ data, sessionId }) {
  const preconditions = data.blocks?.preconditions ?? [];
  const boundary = data.blocks?.boundary ?? data.boundary ?? [];
  const sample = data.sample_flow ?? {};
  const caliber = data.blocks?.caliber ?? {};
  const method = data.method ?? {};
  const params = method.params ?? {};
  const evidence = data.evidence ?? {};

  return (
    <>
      <section className="card">
        <div className="card-head">
          <h2>前提检查</h2>
          <span className="card-note">{preconditions.length} 条</span>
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
            {preconditions.map((item) => (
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
            {data.card_id} · {data.card_version}
          </span>
        </div>
        <dl className="facts">
          <div>
            <dt>成对样本</dt>
            <dd className="num">{formatCount(sample.n_pairs)}</dd>
          </div>
          <div>
            <dt>总行数</dt>
            <dd className="num">{formatCount(sample.n_total)}</dd>
          </div>
          <div>
            <dt>剔除成对缺失</dt>
            <dd className="num">{formatCount(sample.excluded_pair_missing)}</dd>
          </div>
          <div>
            <dt>其中原生缺失</dt>
            <dd className="num">{formatCount(sample.excluded_pair_missing_native)}</dd>
          </div>
          <div>
            <dt>其中哨兵转缺失</dt>
            <dd className="num">{formatCount(sample.excluded_pair_missing_sentinel)}</dd>
          </div>
          <div>
            <dt>α</dt>
            <dd className="num">{caliber.alpha ?? params.alpha ?? "—"}</dd>
          </div>
          <div>
            <dt>方法</dt>
            <dd>{method.label ?? method.method ?? "—"}</dd>
          </div>
          <div>
            <dt>方法来源</dt>
            <dd>{sourceLabel(method.source)}</dd>
          </div>
          <div>
            <dt>置换 B</dt>
            <dd className="num">{caliber.permutation_B ?? params.B ?? "—"}</dd>
          </div>
          <div>
            <dt>seed</dt>
            <dd className="num">{params.seed ?? "—"}</dd>
          </div>
        </dl>
        <ul className="boundary-list">
          {(data.invariants ?? []).map((item, index) => (
            <li key={`${item.name}-${index}`} className={item.passed ? "is-ok" : "is-fail"}>
              {item.passed ? "通过" : "未通过"} · {item.name}
            </li>
          ))}
        </ul>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>方法与证据</h2>
          <span className="card-note">{evidence.available ? "可下载" : "无正式证据"}</span>
        </div>
        <p className="why">理由：{method.why ?? "—"}</p>
        {method.deviation_reason && (
          <p className="hint">改选说明：{method.deviation_reason}</p>
        )}
        {evidence.available ? (
          <div className="evidence-links">
            {(evidence.files ?? []).map((kind) => (
              <a
                key={kind}
                className="btn btn-secondary"
                href={`/api/sessions/${sessionId}/evidence/${kind}`}
              >
                下载 {EVIDENCE_LABELS[kind] ?? kind}
              </a>
            ))}
          </div>
        ) : evidence.message ? (
          <p className="evidence-inline-error" role="alert">
            {evidence.message}
          </p>
        ) : (
          <p className="hint">当前结果没有正式证据包（被阻断、失败或探索性结果不生成）。</p>
        )}
      </section>

      <section className="card">
        <div className="card-head">
          <h2>解释</h2>
          <span className="card-note">
            {data.explanation?.source === "agent4" ? "AI 解释" : "模板"}
          </span>
        </div>
        <p className="why">{data.explanation?.text ?? "—"}</p>
        <p className="hint">
          事实引用：{(data.explanation?.fact_refs ?? []).join("、") || "—"}；
          边界引用：{(data.explanation?.boundary_refs ?? []).join("、") || "—"}
        </p>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>结论边界</h2>
          <span className="card-note">{boundary.length} 条</span>
        </div>
        <ul className="boundary-list">
          {boundary.map((item, index) => (
            <li key={index}>{item}</li>
          ))}
        </ul>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>A 摘要</h2>
          <span className="card-note">本卡未使用目标列</span>
        </div>
        <dl className="facts">
          <div>
            <dt>目标列</dt>
            <dd>{data.analysis_context?.target ?? "—"}</dd>
          </div>
          <div>
            <dt>正类</dt>
            <dd>{data.analysis_context?.positive_class ?? "—"}</dd>
          </div>
          <div>
            <dt>目标确认</dt>
            <dd>{data.analysis_context?.target_confirmed ? "是" : "否"}</dd>
          </div>
        </dl>
        <p className="hint">
          目标列与正类仅用于项目级数据口径（去重、哨兵、类型），不进入相关分析。
        </p>
      </section>
    </>
  );
}

export default function RelationResult({ data, sessionId }) {
  const test = data.blocks?.test ?? {};
  const estimate = data.blocks?.estimate ?? {};
  const descriptive = data.blocks?.descriptive ?? {};
  const decision = test.decision;
  const decisionLabel =
    decision === "reject" ? "拒绝 H0" : decision === "not_reject" ? "不拒绝 H0" : "无法判定";
  const decisionClass =
    decision === "reject"
      ? "badge badge-danger"
      : decision === "not_reject"
        ? "badge badge-ok"
        : "badge badge-muted";
  const xName = descriptive.x?.name;
  const yName = descriptive.y?.name;

  const [pair, setPair] = useState(null);
  const [tab, setTab] = useState("main");
  const [panelDefault, setPanelDefault] = useState(true);

  useEffect(() => {
    if (!sessionId || !xName || !yName) return undefined;
    let alive = true;
    fetchPair(sessionId, xName, yName)
      .then((payload) => {
        if (alive) setPair(payload);
      })
      .catch(() => {
        if (alive) setPair(null);
      });
    return () => {
      alive = false;
    };
  }, [sessionId, xName, yName]);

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
            <h1>两变量相关</h1>
            <p className="lede">
              {xName} 与 {yName} · 成对样本 {formatNumber(descriptive.n_pairs, 8)} · {test.method}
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
            role="tab"
            onClick={() => setTab("main")}
          >
            主结论
          </button>
          <button
            className={tab === "explore" ? "tab is-active" : "tab"}
            type="button"
            role="tab"
            onClick={() => setTab("explore")}
          >
            探索性检验
          </button>
          <button
            className={tab === "support" ? "tab is-active" : "tab"}
            type="button"
            role="tab"
            onClick={() => setTab("support")}
          >
            可信支撑
          </button>
        </div>

        {tab === "explore" ? (
          <section className="card">
            <div className="card-head">
              <div>
                <h2>探索性检验</h2>
                <p className="card-sub">
                  主结论不变；这里只展示不同方法、不同口径下结论是否一致。
                </p>
              </div>
              <span className="card-note">
                {panelDefault ? "主结论口径" : "面板口径"}
              </span>
            </div>
            <CorrelationPanel
              sessionId={sessionId}
              onCaliberChange={setPanelDefault}
            />
          </section>
        ) : tab === "support" ? (
          <SupportTab data={data} sessionId={sessionId} />
        ) : (
          <>
            <section className="card">
              <div className="card-head">
                <div>
                  <h2>结论</h2>
                  <p className="card-sub">
                    本次检验的是{test.relation}关系（{test.method}），H0：{test.h0}
                  </p>
                </div>
                <span className={decisionClass}>
                  {decisionLabel}
                </span>
              </div>

              <dl className="facts">
                <div>
                  <dt>相关系数</dt>
                  <dd className="num">{formatNumber(estimate.value)}</dd>
                </div>
                <div>
                  <dt>95% CI</dt>
                  <dd className="num">
                    {estimate.ci_low === null || estimate.ci_low === undefined
                      ? "置换无区间"
                      : `${formatNumber(estimate.ci_low)} ~ ${formatNumber(estimate.ci_high)}`}
                  </dd>
                </div>
                <div>
                  <dt>方向</dt>
                  <dd>{estimate.direction}</dd>
                </div>
                <div>
                  <dt>强度</dt>
                  <dd>{estimate.strength}</dd>
                </div>
                <div>
                  <dt>p 值</dt>
                  <dd className="num">{formatNumber(test.p_value)}</dd>
                </div>
                <div>
                  <dt>成对样本</dt>
                  <dd className="num">{formatNumber(descriptive.n_pairs, 8)}</dd>
                </div>
              </dl>

              {estimate.ci_note && (
                <p className="hint">{estimate.ci_note}</p>
              )}
              {estimate.ci_crosses_zero !== null &&
                estimate.ci_crosses_zero !== undefined && (
                  <p className="hint">
                    95% CI {estimate.ci_crosses_zero ? "跨 0" : "不跨 0"}。
                  </p>
                )}

              <p className="hint">
                剔除成对缺失 {formatNumber(descriptive.excluded_pair_missing, 8)} 对
                {descriptive.excluded_pair_missing_sentinel
                  ? `（其中哨兵转缺失 ${formatNumber(descriptive.excluded_pair_missing_sentinel, 8)} 对）`
                  : ""}
                ；方法来源：
                {test.source === "user"
                  ? "用户改选"
                  : test.source === "agent1"
                    ? "AI"
                    : test.source === "fallback"
                      ? "兜底"
                      : "规则推荐"}。
              </p>
              {test.fallback_note && (
                <p className="hint" role="status">
                  {test.fallback_note}
                </p>
              )}
            </section>

            <section className="card">
              <div className="card-head">
                <h2>样本分布</h2>
                <span className="card-note">
                  {pair ? `${formatNumber(pair.n_points, 8)} 点` : "—"}
                </span>
              </div>
              <div className="scatter-frame">
                <ScatterPlot data={pair} height={240} />
              </div>
              <p className="scatter-note">
                只展示分布形状，不做拟合，不代表因果；同一 X 对应多个 Y 属正常（X 为计数列时更明显）
                {pair?.sampled ? `；已等距抽样至 ${formatNumber(pair.n_points, 8)} 点` : ""}。
              </p>
            </section>
          </>
        )}
      </main>
    </>
  );
}
