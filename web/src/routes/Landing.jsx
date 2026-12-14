import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { fetchDatasets, loadDemo, uploadCsv } from "../api/client.js";
import useExplanation from "../components/ExplanationCard.jsx";
import TopBar from "../components/TopBar.jsx";
import { useSession } from "../state/SessionContext.jsx";

const LAYERS = [
  {
    step: "04",
    title: "结论：不只是一句“显著”",
    text: "效应量、置信区间、稳健性，一起决定这句话能说到哪。",
    tag: "表面",
    primary: true,
  },
  {
    step: "03",
    title: "方案：方法和前提",
    text: "在任务卡白名单里选方法，逐条检查前提，不满足就换方法或降级结论。",
    tag: "方法层",
  },
  {
    step: "02",
    title: "口径：目标、类型、去重、哨兵",
    text: "口径一变，样本就变；样本变了，结论不能沿用。",
    tag: "数据层",
  },
  {
    step: "01",
    title: "数据：一张表",
    text: "数据本身决定这次检验能问什么。",
    tag: "底层",
  },
];

const SAMPLE_EXPLAIN = {
  renewal_demo: "sample_renewal",
  corr_demo: "sample_corr",
  credit_sample: "sample_credit",
};

const SAMPLE_LABEL = {
  renewal_demo: "课程续报 · 模拟",
  corr_demo: "相关方法 · 模拟",
  credit_sample: "信用评分样例",
};

export default function Landing() {
  const navigate = useNavigate();
  const { context, adopt, clear } = useSession();
  const fileRef = useRef(null);
  const trackRef = useRef(null);
  const [state, setState] = useState({ status: "idle", message: "" });
  const [datasets, setDatasets] = useState([]);
  const [demoOpen, setDemoOpen] = useState(false);
  const demoOpenedAt = useRef(0);
  const {
    start: startExplain,
    scheduleHide: scheduleHideExplain,
    close: closeExplain,
    activeKey: explainKey,
    card: explainCard,
  } = useExplanation();

  useEffect(() => {
    let alive = true;
    fetchDatasets()
      .then((data) => {
        if (alive) setDatasets(data.items ?? []);
      })
      .catch(() => {
        if (alive) setDatasets([]);
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    function handleKey(event) {
      if (event.key === "Escape") setDemoOpen(false);
    }
    function handlePointerDown(event) {
      if (trackRef.current && !trackRef.current.contains(event.target)) {
        setDemoOpen(false);
      }
    }
    document.addEventListener("keydown", handleKey);
    document.addEventListener("pointerdown", handlePointerDown);
    return () => {
      document.removeEventListener("keydown", handleKey);
      document.removeEventListener("pointerdown", handlePointerDown);
    };
  }, []);

  function toggleDemo() {
    demoOpenedAt.current = Date.now();
    setDemoOpen((open) => !open);
  }

  function handleTrackBlur(event) {
    if (!event.currentTarget.contains(event.relatedTarget)) {
      setDemoOpen(false);
    }
  }

  async function run(action, pending) {
    setState({ status: "loading", message: pending });
    try {
      const data = await action();
      adopt(data);
      setState({ status: "idle", message: "" });
    } catch (error) {
      setState({ status: "error", message: error.message });
    }
  }

  function handleReset() {
    closeExplain();
    setDemoOpen(false);
    setState({ status: "idle", message: "" });
    clear();
  }

  function handleFile(file) {
    closeExplain();
    setDemoOpen(false);
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setState({ status: "error", message: "只支持 CSV 文件（.csv）。" });
      return;
    }
    run(() => uploadCsv(file), "正在上传并检查文件契约…");
  }

  function handleDemo(datasetId) {
    closeExplain();
    setDemoOpen(false);
    run(() => loadDemo(datasetId), "正在载入示例数据…");
  }

  function startSampleExplain(item, element) {
    if (Date.now() - demoOpenedAt.current < 600) return;
    startExplain(SAMPLE_EXPLAIN[item.id], element);
  }

  const busy = state.status === "loading";
  const fmt = (value) => Number(value ?? 0).toLocaleString("zh-CN");

  return (
    <>
      <TopBar />

      <main className="container landing-main">
        <section className="landing-hero">
          <div
            ref={trackRef}
            className={`landing-track${demoOpen ? " is-open" : ""}`}
            onBlur={handleTrackBlur}
          >
            <div className="landing-copy">
              <p className="kicker">统计慢镜头 · 会讲解的统计检验助手</p>
              <h1>
                将一次统计分析，
                <br />
                从细节处展开。
              </h1>
              <p className="landing-lede">结果、前提、口径、边界，一层一层看清楚。</p>

              <button
                className="landing-down-btn"
                type="button"
                onClick={() => {
                  document.getElementById("stack")?.scrollIntoView({
                    behavior: "smooth",
                    block: "start",
                  });
                }}
              >
                往下看：剖面 01–04
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M12 5v14" />
                  <path d="M6.5 13.5L12 19l5.5-5.5" />
                </svg>
              </button>
            </div>

            <div
              className="landing-sample"
              id="landing-sample-panel"
              aria-hidden={!demoOpen}
            >
              <div className="landing-sample-inner">
                <div className="landing-sample-head">
                  <h2>教学示例数据</h2>
                  <span>{datasets.length} 份</span>
                </div>

                <div className="landing-sample-list">
                  {datasets.length === 0 ? (
                    <p className="landing-sample-empty">示例数据暂不可用，可直接上传 CSV。</p>
                  ) : (
                    datasets.map((item) => (
                      <button
                        key={item.id}
                        className={`landing-sample-item${
                          explainKey === SAMPLE_EXPLAIN[item.id] ? " is-explained" : ""
                        }`}
                        type="button"
                        disabled={busy || !item.available}
                        tabIndex={demoOpen ? 0 : -1}
                        onMouseEnter={(event) =>
                          startSampleExplain(item, event.currentTarget)
                        }
                        onMouseLeave={scheduleHideExplain}
                        onFocus={(event) =>
                          startSampleExplain(item, event.currentTarget)
                        }
                        onBlur={scheduleHideExplain}
                        onClick={() => handleDemo(item.id)}
                      >
                        <b title={item.label}>{SAMPLE_LABEL[item.id] ?? item.label}</b>
                        <i>
                          {item.available
                            ? `${item.n_total.toLocaleString("zh-CN")} × ${item.n_columns}`
                            : "不可用"}
                        </i>
                      </button>
                    ))
                  )}
                </div>

                <div className="landing-sample-foot">
                  <button
                    className="landing-sample-upload"
                    type="button"
                    disabled={busy}
                    tabIndex={demoOpen ? 0 : -1}
                    onClick={() => {
                      setDemoOpen(false);
                      fileRef.current?.click();
                    }}
                  >
                    上传自己的 CSV →
                  </button>
                </div>
              </div>
            </div>

            <div className="landing-upload-wrap">
              <button
                className="landing-demo-tab"
                type="button"
                aria-expanded={demoOpen}
                aria-controls="landing-sample-panel"
                title={demoOpen ? "收起教学示例数据" : "展开教学示例数据"}
                onClick={toggleDemo}
              >
                使用教学演示数据
              </button>

              <div className={`landing-upload-card${context ? " is-ready" : ""}`}>
                <div className="landing-layer-head">
                  <div>
                    <span className="landing-layer-tag">第 0 层</span>
                    <h2>数据</h2>
                  </div>
                  {context ? (
                    <span className="landing-upload-badge is-ready">已选择</span>
                  ) : (
                    <span className="landing-upload-badge">CSV</span>
                  )}
                </div>

                <input
                  ref={fileRef}
                  className="file-input"
                  type="file"
                  accept=".csv,text/csv"
                  tabIndex={-1}
                  onChange={(event) => {
                    handleFile(event.target.files?.[0]);
                    event.target.value = "";
                  }}
                />

                {context ? (
                  <>
                    <div className="landing-data-summary">
                      <div className="landing-data-file">
                        <div className="landing-data-row">
                          <span className="landing-data-label">数据文件名：</span>
                          <b title={context.file.name}>{context.file.name}</b>
                        </div>
                        <div className="landing-data-row">
                          <span className="landing-data-label">数据行列数：</span>
                          <b>
                            {fmt(context.file.n_total)} 行 × {fmt(context.file.n_columns)} 列
                          </b>
                        </div>
                      </div>
                    </div>

                    <button
                      className="btn btn-primary landing-upload-submit"
                      type="button"
                      disabled={busy}
                      onClick={() => navigate("/data")}
                    >
                      确认选择此数据
                    </button>
                    <button className="landing-reselect" type="button" onClick={handleReset}>
                      重新选择数据
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      className="landing-dropzone"
                      type="button"
                      disabled={busy}
                      onClick={() => fileRef.current?.click()}
                      onDragOver={(event) => event.preventDefault()}
                      onDrop={(event) => {
                        event.preventDefault();
                        handleFile(event.dataTransfer.files?.[0]);
                      }}
                    >
                      <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M12 16V5" />
                        <path d="M7.5 9.5L12 5l4.5 4.5" />
                        <path d="M4 16.5v2A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5v-2" />
                      </svg>
                      <b>拖拽 CSV，或点击选择</b>
                      <span>单表行级 · 20 MB 以内</span>
                    </button>

                    <button
                      className="btn btn-primary landing-upload-submit"
                      type="button"
                      disabled={busy}
                      onClick={() => fileRef.current?.click()}
                    >
                      选择 CSV 文件
                    </button>
                  </>
                )}

                {state.status === "loading" && (
                  <div className="load-status is-loading" role="status" aria-live="polite">
                    <b>{state.message}</b>
                    <span>统计数字在计算完成前不显示。</span>
                  </div>
                )}

                {state.status === "error" && (
                  <div className="load-status is-error" role="alert">
                    <b>载入失败</b>
                    <span>{state.message}</span>
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="landing-stack" id="stack">
          <div className="landing-stack-head">
            <div>
              <p className="kicker">剖面 01–04 · 一次检验</p>
              <h2>你看到的结论，下面压着三层工作</h2>
              <p className="landing-stack-sub">
                第 0 层是数据，下面四层是检验；从上往下看是一条结论，从下往上看是一次完整的检验。
              </p>
            </div>
            <div className="landing-stack-legend">
              表面 · 结论
              <br />
              底层 · 数据
            </div>
          </div>

          <div className="landing-stack-wrap">
            <div className="landing-slabs">
              {LAYERS.map((layer) => (
                <article
                  key={layer.step}
                  className={`landing-slab${layer.primary ? "" : " is-secondary"}${
                    explainKey === layer.step ? " is-explained" : ""
                  }`}
                  data-step={layer.step}
                  tabIndex={0}
                  onMouseEnter={(event) => startExplain(layer.step, event.currentTarget)}
                  onMouseLeave={scheduleHideExplain}
                  onFocus={(event) => startExplain(layer.step, event.currentTarget)}
                  onBlur={scheduleHideExplain}
                >
                  <div className="landing-slab-index">{layer.step}</div>
                  <div>
                    <h3>{layer.title}</h3>
                    <p>{layer.text}</p>
                  </div>
                  <div className="landing-slab-side">
                    <span className="landing-slab-tag">{layer.tag}</span>
                    <span className="explain-hint">悬停讲解</span>
                  </div>
                </article>
              ))}
            </div>
          </div>

          <p className="landing-stack-foot">四层都过关，结论才站得住。</p>
        </section>
      </main>
      {explainCard}
    </>
  );
}
