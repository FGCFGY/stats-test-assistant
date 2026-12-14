import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { chooseIntent } from "../api/client.js";
import ASummaryCard from "../components/ASummaryCard.jsx";
import Stepper from "../components/Stepper.jsx";
import TopBar from "../components/TopBar.jsx";
import { useSession } from "../state/SessionContext.jsx";

function CompareIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
      <path d="M5 19V10M12 19V5M19 19v-6" />
      <path d="M3 19h18" />
    </svg>
  );
}

function RelationIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
      <circle cx="7" cy="8" r="1.4" />
      <circle cx="16" cy="6" r="1.4" />
      <circle cx="10" cy="16" r="1.4" />
      <circle cx="18" cy="14" r="1.4" />
      <path d="M8.2 8.6l6.6-1.8M7.8 9.3l1.8 5.4M11.3 15.5l5.3-1.2" />
    </svg>
  );
}

function RiskIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
      <circle cx="12" cy="12" r="7.2" />
      <path d="M12 4.8v7.2h7.2" />
    </svg>
  );
}

function QualityIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      <rect x="4" y="4" width="16" height="16" rx="2.5" />
      <path d="M8 9h8M8 12.5h8M8 16h5" />
    </svg>
  );
}

const INTENTS = [
  {
    id: "compare",
    title: "比较",
    question: "同一个量，在两组之间会有什么样的差异？",
    cta: "开始比较",
    available: true,
    icon: <CompareIcon />,
    points: [
      ["常见问题", "两组均值有没有差异、差异有多大、结论稳不稳。"],
      ["常用方法", "Welch t 检验、置换检验，配 Hedges' g 与 95% 置信区间。"],
      ["前提", "两组独立、变量近似连续；方差不齐时用 Welch，不用合并方差 t。"],
    ],
    note: "先问“差多少”，再问“显不显著”。",
  },
  {
    id: "relation",
    title: "关系",
    question: "两个变量之间，会一起变化吗？",
    cta: "开始相关分析",
    available: true,
    icon: <RelationIcon />,
    points: [
      ["常见问题", "两个变量是否一起变化、相关有多强、换方法后结论是否一致。"],
      ["常用方法", "Pearson r、Spearman ρ、置换相关，配 r 的 95% 置信区间。"],
      ["前提", "Pearson 要求近似线性、无明显离群点；否则改用 Spearman 或置换相关。"],
    ],
    note: "相关不等于因果。",
  },
  {
    id: "risk",
    title: "比例与风险",
    question: "这件事在整体里，占多大比例？",
    cta: "开始比例估计",
    available: true,
    icon: <RiskIcon />,
    points: [
      ["常见问题", "某个事件在整体里占多大比例、这个估计的区间有多宽。"],
      ["常用方法", "Wilson 区间、Clopper-Pearson 精确区间，以及单比例检验。"],
      ["前提", "二分类事件、样本独立；事件数很少时优先用精确区间。"],
    ],
    note: "比例小的时候，区间比点估计更有信息。",
  },
  {
    id: "quality",
    title: "质量",
    question: "这份数据本身，靠得住吗？",
    cta: "开始数据体检",
    available: true,
    icon: <QualityIcon />,
    points: [
      ["常见问题", "缺失、重复、哨兵码和异常值会不会改变这次结论。"],
      ["常用方法", "缺失率与缺失模式、complete-case 分析、去重与哨兵码核查。"],
      ["前提", "先确认缺失与重复的处理口径，再谈检验结果。"],
    ],
    note: "数据本身不可靠，方法再对也白搭。",
  },
];

export default function IntentPage() {
  const navigate = useNavigate();
  const { sessionId, context, status, error } = useSession();
  const [state, setState] = useState({ status: "idle", message: "" });

  async function handleIntent(intentId) {
    if (!sessionId) return;
    setState({ status: "loading", message: "" });
    try {
      await chooseIntent(sessionId, intentId);
      navigate("/variables");
    } catch (err) {
      setState({ status: "error", message: err.message });
    }
  }

  if (status === "loading" && !context) {
    return (
      <>
        <TopBar note="Step 02 · 分析意图" />
        <main className="container page">
          <div className="status-card" role="status">
            <h2>正在读取会话…</h2>
          </div>
        </main>
      </>
    );
  }

  if (!sessionId || !context) {
    return (
      <>
        <TopBar note="Step 02 · 分析意图" />
        <main className="container page">
          <div className="status-card">
            <h2>{status === "error" ? "会话读取失败" : "还没有可分析的数据"}</h2>
            <p>{status === "error" ? error : "请先上传或载入示例数据，并确认数据与口径。"}</p>
            <Link className="btn btn-primary" to="/">
              回到上传
            </Link>
          </div>
        </main>
      </>
    );
  }

  const busy = state.status === "loading";
  const chip = `${context.file.name} · n=${context.file.n_total.toLocaleString("zh-CN")} · 目标 ${context.target.column}`;

  return (
    <>
      <TopBar backTo="/data" backLabel="返回数据就绪" data={chip} />

      <main className="container page">
        <div className="intent-shell">
          <ASummaryCard context={context} />

          <section className="intent-main">
            <div className="intent-head">
              <div>
                <p className="kicker">STEP 02 · INTENT</p>
                <h1>这份数据集，你更关心哪些问题？</h1>
                <p className="lede">
                  从一个问题出发，用专业的统计分析回答你的问题，系统为你自动匹配恰当的方法。
                </p>
              </div>
            </div>

            <Stepper active={1} />

            {!context.target.confirmed && (
              <div className="gate-notice">
                项目级数据口径待确认；请先回数据页确认，确认后才能进入变量与方案。
              </div>
            )}

            <div className="intent-grid">
              {INTENTS.map((intent) => (
                <article
                  key={intent.id}
                  className={`intent-card ${intent.available ? "is-available" : "is-soon"}`}
                >
                  <div className="intent-card-head">
                    <span className="intent-icon" aria-hidden="true">
                      {intent.icon}
                    </span>
                    <h2>{intent.title}</h2>
                    <p className="intent-question">{intent.question}</p>
                  </div>
                  <ul className="intent-points">
                    {intent.points.map(([label, text]) => (
                      <li key={label}>
                        <b>{label}</b>：{text}
                      </li>
                    ))}
                  </ul>
                  <p className="intent-note">{intent.note}</p>
                  <div className="intent-foot">
                    {intent.available ? (
                      <button
                        className="intent-cta"
                        type="button"
                        disabled={busy}
                        onClick={() => handleIntent(intent.id)}
                      >
                        {busy ? "正在进入…" : intent.cta}
                      </button>
                    ) : (
                      <span className="intent-cta is-disabled">等待开放</span>
                    )}
                  </div>
                </article>
              ))}
            </div>

            {state.status === "error" && (
              <div className="load-status is-error" role="alert">
                <b>无法进入</b>
                <span>{state.message}</span>
              </div>
            )}

            <div className="intent-helper">
              <span>
                <b>不知道选哪个？</b> 从“比较”开始：它覆盖最常见的两组差异问题，也会顺带体检数据质量。
              </span>
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
