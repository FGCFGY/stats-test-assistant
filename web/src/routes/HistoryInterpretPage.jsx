import { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";

import { interpretHistory } from "../api/client.js";
import TopBar from "../components/TopBar.jsx";

const CARD_TYPE_LABEL = { test: "检验", estimate: "估计", check: "检查" };
const BOUNDARIES = [
  "AI 自由解读，非正式结论。",
  "可能包含模型生成的数字，需人工复核。",
  "不进入证据包，不改变历史记录。",
];

function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  const pad = (number) => String(number).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}`;
}

function SelectedRecords({ records }) {
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>选中的历史记录</h2>
          <p className="card-sub">只读快照，不重新计算，也不修改原记录。</p>
        </div>
        <span className="card-note">{records.length} 条</span>
      </div>
      <div className="interpret-records">
        {records.map((record) => (
          <article className="interpret-record" key={record.record_id}>
            <div className="interpret-record-top">
              <span className="history-type">
                {CARD_TYPE_LABEL[record.card_type] ?? record.card_type}
              </span>
              <b>{record.title}</b>
              <time>{formatTime(record.created_at)}</time>
            </div>
            <p className="interpret-record-dataset">{record.dataset?.label ?? "未命名数据"}</p>
            <p className="interpret-record-headline">{record.headline}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

function Facts({ records, facts }) {
  const grouped = new Map();
  for (const fact of facts) {
    if (!grouped.has(fact.record_id)) grouped.set(fact.record_id, []);
    grouped.get(fact.record_id).push(fact);
  }
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>后端事实摘要</h2>
          <p className="card-sub">由确定性代码从记录中抽取；AI 只据此解读。</p>
        </div>
        <span className="card-note">{facts.length} 条事实</span>
      </div>
      {facts.length === 0 ? (
        <p className="hint">这些记录没有可提取的事实。</p>
      ) : (
        records.map((record) => {
          const items = grouped.get(record.record_id) ?? [];
          if (!items.length) return null;
          return (
            <div className="interpret-fact-group" key={record.record_id}>
              <h3>{record.title}</h3>
              <table className="type-table">
                <thead>
                  <tr>
                    <th>事实</th>
                    <th>值</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((fact) => (
                    <tr key={fact.fact_id}>
                      <td>{fact.label}</td>
                      <td className="num">{fact.display}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        })
      )}
    </section>
  );
}

function AiText({ interpretation }) {
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState("");

  async function copy() {
    try {
      await navigator.clipboard.writeText(interpretation.text);
      setCopied(true);
      setCopyError("");
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopyError("复制失败，请手动选择文本。");
    }
  }

  return (
    <section className="card interpret-ai-card">
      <div className="card-head">
        <div>
          <h2>AI 自由解读</h2>
          <p className="card-sub">
            模型 {interpretation.model || "—"} · 生成于 {formatTime(interpretation.generated_at)}
          </p>
        </div>
        <div className="interpret-actions">
          <span className="badge badge-warn">非正式</span>
          <button className="btn btn-secondary" type="button" onClick={copy}>
            {copied ? "已复制" : "复制解读"}
          </button>
        </div>
      </div>
      <div className="interpret-text">{interpretation.text}</div>
      {copyError ? (
        <p className="evidence-inline-error" role="alert">
          {copyError}
        </p>
      ) : null}
      <p className="interpret-disclaimer">{interpretation.disclaimer}</p>
    </section>
  );
}

export default function HistoryInterpretPage() {
  const location = useLocation();
  const recordIds = location.state?.recordIds;
  const selectedCount = recordIds?.length ?? 0;
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState({
    status: selectedCount ? "loading" : "empty",
    data: null,
    message: "",
    code: "",
  });

  useEffect(() => {
    if (!recordIds?.length) {
      setState({ status: "empty", data: null, message: "", code: "" });
      return undefined;
    }
    let alive = true;
    setState({ status: "loading", data: null, message: "", code: "" });
    interpretHistory(recordIds)
      .then((data) => {
        if (alive) setState({ status: "ready", data, message: "", code: "" });
      })
      .catch((error) => {
        if (alive) {
          setState({
            status: "error",
            data: null,
            message: error.message,
            code: error.code ?? "",
          });
        }
      });
    return () => {
      alive = false;
    };
  }, [recordIds, attempt]);

  return (
    <>
      <TopBar backTo="/" backLabel="返回历史" note="History · AI 解读" />

      <main className="container page">
        <div className="page-head">
          <div>
            <p className="kicker">HISTORY · INTERPRET</p>
            <h1>AI 解读检验结果</h1>
            <p className="lede">
              {selectedCount === 1
                ? "单条解读 · 基于该次记录的确定性事实"
                : selectedCount > 1
                  ? `${selectedCount} 条记录对照 · 同一数据集`
                  : "从历史记录中选择 1–5 条后进入"}
            </p>
          </div>
          <span className="badge badge-warn">非正式参考</span>
        </div>

        {state.status === "empty" && (
          <div className="status-card">
            <h2>没有可解读的记录</h2>
            <p>直接打开本页时没有可解读的选择；请回到历史记录，勾选 1–5 条后点击「AI 解读」。</p>
            <Link className="btn btn-primary" to="/">
              返回历史记录
            </Link>
          </div>
        )}

        {state.status === "loading" && (
          <div className="status-card" role="status">
            <h2>正在请求 AI 解读…</h2>
            <p>解读不写回记录、不进入证据包；统计数字以确定性代码结果为准。</p>
          </div>
        )}

        {state.status === "error" && (
          <div className="status-card">
            <p className="kicker">AI UNAVAILABLE</p>
            <h2>AI 解读失败</h2>
            <p>{state.message}</p>
            <p className="hint">
              请确认 config.local.json 已配置模型 API Key，或稍后重试；失败时不会生成假解读。
            </p>
            <div className="interpret-error-actions">
              <button
                className="btn btn-primary"
                type="button"
                onClick={() => setAttempt((value) => value + 1)}
              >
                重试
              </button>
              <Link className="btn btn-secondary" to="/">
                返回历史记录
              </Link>
            </div>
          </div>
        )}

        {state.status === "ready" && state.data && (
          <>
            <SelectedRecords records={state.data.records} />
            <Facts records={state.data.records} facts={state.data.facts} />
            <AiText interpretation={state.data.interpretation} />
            <section className="card">
              <div className="card-head">
                <h2>固定边界</h2>
                <span className="card-note">不随模型输出改变</span>
              </div>
              <ul className="boundary-list">
                {BOUNDARIES.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </section>
          </>
        )}
      </main>
    </>
  );
}
