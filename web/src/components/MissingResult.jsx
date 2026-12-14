import { useState } from "react";
import { Link } from "react-router-dom";

import Stepper from "./Stepper.jsx";
import TopBar from "./TopBar.jsx";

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
const EVIDENCE_LABEL = { evidence: "证据 JSON", report: "证据报告" };

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function formatPct(value, digits = 2) {
  if (value === null || value === undefined) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function MainTab({ data }) {
  const result = data.result ?? {};
  const descriptive = data.blocks?.descriptive ?? {};
  const columns = descriptive.columns ?? [];
  const patterns = descriptive.patterns ?? {};
  const complete = descriptive.complete_case ?? {};

  return (
    <>
      <section className="card conclusion-card">
        <div className="card-head">
          <div>
            <p className="kicker">Main conclusion</p>
            <h2>缺失体检结果</h2>
          </div>
          <span className="badge badge-ok">描述性检查</span>
        </div>
        <p className="conclusion-sentence">
          本次检查 <b>{formatCount(result.n_columns)}</b> 列；A 后{" "}
          <b>{formatCount(result.n_after_a)}</b> 行，完整行{" "}
          <b>{formatCount(result.n_complete)}</b> 行，排除{" "}
          <b>{formatCount(result.n_excluded)}</b> 行（
          {formatPct(result.excluded_rate)}）。
        </p>
        <p className="conclusion-direction">
          本卡只描述缺失，没有 p 值、没有置信区间，也不能判定缺失机制。
        </p>
        <dl className="conclusion-stats">
          <div>
            <dt>检查列</dt>
            <dd className="num">{formatCount(result.n_columns)}</dd>
          </div>
          <div>
            <dt>A 后行数</dt>
            <dd className="num">{formatCount(result.n_after_a)}</dd>
          </div>
          <div>
            <dt>完整行</dt>
            <dd className="num">{formatCount(result.n_complete)}</dd>
          </div>
          <div>
            <dt>排除比例</dt>
            <dd className="num">{formatPct(result.excluded_rate)}</dd>
          </div>
          <div>
            <dt>全缺失行</dt>
            <dd className="num">{formatCount(result.all_missing_rows)}</dd>
          </div>
          <div>
            <dt>缺失模式</dt>
            <dd className="num">{formatCount(result.n_patterns_total)}</dd>
          </div>
        </dl>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>按列缺失</h2>
          <span className="card-note">按缺失率降序</span>
        </div>
        <div className="table-wrap">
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
                <th>唯一值</th>
              </tr>
            </thead>
            <tbody>
              {columns.map((item) => (
                <tr key={item.name}>
                  <td>
                    {item.name}
                    {item.is_target ? " · 目标" : ""}
                    {item.is_id ? " · ID" : ""}
                    {item.is_constant ? " · 常量" : ""}
                  </td>
                  <td>{item.type}</td>
                  <td className="num">{formatCount(item.n_missing_total)}</td>
                  <td className="num">{formatCount(item.n_missing_native)}</td>
                  <td className="num">{formatCount(item.n_missing_sentinel)}</td>
                  <td className="num">{formatPct(item.missing_rate)}</td>
                  <td>
                    <span className={`chip ${SEVERITY_CLASS[item.severity] ?? ""}`}>
                      {SEVERITY_LABEL[item.severity] ?? item.severity}
                    </span>
                  </td>
                  <td className="num">{formatCount(item.n_unique_non_missing)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>行缺失模式</h2>
          <span className="card-note">
            全缺失 {formatCount(patterns.all_missing_rows)} 行 · 无缺失{" "}
            {formatCount(patterns.no_missing_rows)} 行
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
              {(patterns.top_patterns ?? []).map((item) => (
                <tr key={item.pattern_id}>
                  <td className="mono">{item.pattern_id}</td>
                  <td>{item.missing_columns.join("、") || "无缺失"}</td>
                  <td className="num">{formatCount(item.n_rows)}</td>
                  <td className="num">{formatPct(item.row_share)}</td>
                </tr>
              ))}
              {patterns.other_patterns?.n_patterns > 0 && (
                <tr>
                  <td>其他模式</td>
                  <td>—</td>
                  <td className="num">{formatCount(patterns.other_patterns.n_rows)}</td>
                  <td className="num">{formatPct(patterns.other_patterns.row_share)}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <p className="hint">不展示行号与原始值；模式只说明“哪些列一起缺失”。</p>
      </section>

      <section className="card">
        <div className="card-head">
          <h2>完整样本</h2>
          <span className="card-note">complete-case</span>
        </div>
        <div className="plan-grid">
          <div>
            <span>完整行</span>
            <b className="num">{formatCount(complete.n_complete)}</b>
          </div>
          <div>
            <span>排除行</span>
            <b className="num">{formatCount(complete.n_excluded)}</b>
          </div>
          <div>
            <span>排除比例</span>
            <b className="num">{formatPct(complete.excluded_rate)}</b>
          </div>
        </div>
        <p className="hint">
          只给数字，不替用户决定删除或填补；complete-case 可能引入选择偏差。
        </p>
      </section>
    </>
  );
}

function SupportTab({ data, sessionId }) {
  const caliber = data.blocks?.caliber ?? {};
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
            <dt>检查列</dt>
            <dd>{(caliber.selected_columns ?? []).join("、") || "—"}</dd>
          </div>
          <div>
            <dt>缺失定义</dt>
            <dd>{caliber.missing_definition}</dd>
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
            <dt>原始行 / 去重</dt>
            <dd className="num">
              {formatCount(caliber.n_total_raw)} / {formatCount(caliber.excluded_duplicates)}
            </dd>
          </div>
          <div>
            <dt>A 后行数</dt>
            <dd className="num">{formatCount(caliber.n_after_a)}</dd>
          </div>
          <div>
            <dt>去重口径</dt>
            <dd>{caliber.dedup_mode}</dd>
          </div>
          <div>
            <dt>哨兵</dt>
            <dd>{caliber.sentinel_enabled ? "启用" : "未启用"}</dd>
          </div>
          <div>
            <dt>模式 Top K</dt>
            <dd className="num">{caliber.patterns_top_k}</dd>
          </div>
          <div>
            <dt>数据规则版本</dt>
            <dd>{caliber.data_rules_version ?? "—"}</dd>
          </div>
        </dl>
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

export default function MissingResult({ data, sessionId }) {
  const result = data.result ?? {};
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
            <h1>缺失率与模式</h1>
            <p className="lede">
              检查 {formatCount(result.n_columns)} 列 · A 后{" "}
              {formatCount(result.n_after_a)} 行 · 完整行{" "}
              {formatCount(result.n_complete)} 行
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
            className={tab === "support" ? "tab is-active" : "tab"}
            type="button"
            onClick={() => setTab("support")}
          >
            可信支撑
          </button>
        </div>

        {tab === "support" ? (
          <SupportTab data={data} sessionId={sessionId} />
        ) : (
          <MainTab data={data} />
        )}
      </main>
    </>
  );
}
