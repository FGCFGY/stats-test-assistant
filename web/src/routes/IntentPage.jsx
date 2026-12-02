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
    question: "两组有差别吗？",
    example: "例：违约组与非违约组的收入均值是否不同？差异有多大，结论有多稳？",
    tags: ["两组均值差异", "Welch t / 置换检验", "效应量 + 95% CI"],
    footNote: "第一张任务卡",
    cta: "开始比较 →",
    available: true,
    icon: <CompareIcon />,
  },
  {
    id: "relation",
    title: "关系",
    question: "两个变量有关系吗？",
    example: "例：收入与逾期天数是否相关？相关有多强，结论有多稳？",
    tags: ["两变量相关", "Pearson / Spearman", "r + 95% CI"],
    footNote: "第二张任务卡",
    cta: "开始相关分析 →",
    available: true,
    icon: <RelationIcon />,
  },
  {
    id: "risk",
    title: "比例与风险",
    question: "比例或坏率是多少？",
    example: "例：不同客群的违约率差多少？这个差异在样本波动下还站得住吗？",
    tags: ["比例检验", "风险差 / 风险比", "规划中"],
    footNote: "任务卡规划中",
    icon: <RiskIcon />,
  },
  {
    id: "quality",
    title: "质量",
    question: "数据本身可靠吗？",
    example: "例：缺失、重复、哨兵码和异常值是否会影响这次检验？",
    tags: ["数据体检", "口径敏感性", "规划中"],
    footNote: "任务卡规划中",
    icon: <QualityIcon />,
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
                <h1>你想回答哪类问题？</h1>
                <p className="lede">
                  选一个方向，系统会匹配任务卡并检查前提；方法、阈值和结论都由确定性代码给出。
                </p>
              </div>
              <div className="intent-legend">
                <span>
                  <i className="dot" aria-hidden="true" />
                  当前可用
                </span>
                <span>
                  <i className="dot is-soon" aria-hidden="true" />
                  规划中
                </span>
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
                  <div className="intent-top">
                    <span className="intent-icon" aria-hidden="true">
                      {intent.icon}
                    </span>
                    {intent.available ? (
                      <span className="badge badge-ok">可用</span>
                    ) : (
                      <span className="badge badge-muted">即将支持</span>
                    )}
                  </div>
                  <h2>{intent.title}</h2>
                  <p className="intent-question">{intent.question}</p>
                  <p className="intent-example">{intent.example}</p>
                  <div className="intent-tags">
                    {intent.tags.map((tag) => (
                      <span key={tag}>{tag}</span>
                    ))}
                  </div>
                  <div className="intent-foot">
                    {intent.available ? (
                      <button
                        className="intent-link"
                        type="button"
                        disabled={busy}
                        onClick={() => handleIntent(intent.id)}
                      >
                        {busy ? "正在进入…" : intent.cta}
                      </button>
                    ) : (
                      <span className="intent-link is-disabled">等待开放</span>
                    )}
                    <span className="intent-foot-note">{intent.footNote}</span>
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

            <div className="intent-notice">
              <span className="notice-icon">i</span>
              <span>
                当前已开放「比较 · 两组均值差异」与「关系 · 两变量相关」；比例与风险、质量会按任务卡逐步开放，不在 UI 里放假的入口。
              </span>
            </div>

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
