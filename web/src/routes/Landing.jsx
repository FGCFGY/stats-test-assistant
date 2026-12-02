import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { fetchDatasets, loadDemo, uploadCsv } from "../api/client.js";
import TopBar from "../components/TopBar.jsx";
import { useSession } from "../state/SessionContext.jsx";

const STEPS = [
  { index: "01 / UPLOAD", title: "上传一张表", text: "CSV 单表、行级观测。" },
  { index: "02 / DATA", title: "确认数据与口径", text: "目标、类型、去重、哨兵码。" },
  { index: "03 / SCHEME", title: "选意图与生成方案", text: "方法、前提、B 值与警示清单。" },
  { index: "04 / RESULT", title: "看结论与稳健性", text: "效应量、置信区间、翻转矩阵。" },
];

export default function Landing() {
  const navigate = useNavigate();
  const { adopt } = useSession();
  const fileRef = useRef(null);
  const pickerRef = useRef(null);
  const [state, setState] = useState({ status: "idle", message: "" });
  const [datasets, setDatasets] = useState([]);
  const [menuOpen, setMenuOpen] = useState(false);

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
    if (!menuOpen) return undefined;
    function handlePointerDown(event) {
      if (pickerRef.current && !pickerRef.current.contains(event.target)) {
        setMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handlePointerDown);
    return () => document.removeEventListener("mousedown", handlePointerDown);
  }, [menuOpen]);

  async function run(action, pending) {
    setState({ status: "loading", message: pending });
    try {
      const data = await action();
      adopt(data);
      navigate("/data");
    } catch (error) {
      setState({ status: "error", message: error.message });
    }
  }

  function handleFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setState({ status: "error", message: "只支持 CSV 文件（.csv）。" });
      return;
    }
    run(() => uploadCsv(file), "正在上传并检查文件契约…");
  }

  const busy = state.status === "loading";

  return (
    <>
      <TopBar />

      <main className="container">
        <section className="hero">
          <div className="hero-copy">
            <p className="kicker">统计检验助手</p>
            <h1>从一个问题，到一个可信的结论。</h1>
            <p className="lede">匹配方法、检查前提、给出效应量与可复现证据。</p>
            <p className="scope-note">仅支持单表行级 CSV 与二分类目标；时序、面板与多表关联不在范围内。</p>
          </div>

          <div className="visual-wrap">
            <div className="upload-card">
              <h2>上传数据</h2>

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

              <button
                className="dropzone dropzone-button"
                type="button"
                disabled={busy}
                onClick={() => fileRef.current?.click()}
                onDragOver={(event) => event.preventDefault()}
                onDrop={(event) => {
                  event.preventDefault();
                  handleFile(event.dataTransfer.files?.[0]);
                }}
              >
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M12 16V5" />
                  <path d="M7.5 9.5L12 5l4.5 4.5" />
                  <path d="M4 16.5v2A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5v-2" />
                </svg>
                <b>拖拽文件到这里，或点击选择</b>
                <span>CSV · 单表行级 · 20 MB 以内</span>
              </button>

              <div className="upload-actions">
                <button
                  className="btn btn-primary"
                  type="button"
                  disabled={busy}
                  onClick={() => fileRef.current?.click()}
                >
                  选择文件
                </button>

                {datasets.length > 0 ? (
                  <div className="demo-picker" ref={pickerRef}>
                    <button
                      className="btn btn-secondary demo-trigger"
                      type="button"
                      disabled={busy}
                      aria-haspopup="listbox"
                      aria-expanded={menuOpen}
                      onClick={() => setMenuOpen((value) => !value)}
                    >
                      载入示例数据
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M6 9l6 6 6-6" />
                      </svg>
                    </button>

                    {menuOpen && (
                      <ul className="demo-menu" role="listbox" aria-label="示例数据集">
                        {datasets.map((item) => (
                          <li key={item.id}>
                            <button
                              className="demo-option"
                              type="button"
                              role="option"
                              aria-selected={false}
                              disabled={busy || !item.available}
                              onClick={() => {
                                setMenuOpen(false);
                                run(() => loadDemo(item.id), `正在载入${item.label}…`);
                              }}
                            >
                              <span className="demo-option-head">
                                <b>{item.label}</b>
                                <span className={`demo-badge is-${item.kind}`}>
                                  {item.kind === "synthetic" ? "模拟数据" : "历史实测"}
                                </span>
                              </span>
                              <span className="demo-option-meta">
                                {item.available
                                  ? `${item.n_total.toLocaleString("zh-CN")} 行 × ${item.n_columns} 列 · ${item.file}`
                                  : "文件不可用"}
                              </span>
                              <span className="demo-option-note">{item.note}</span>
                            </button>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                ) : (
                  <button
                    className="btn btn-secondary"
                    type="button"
                    disabled={busy}
                    onClick={() => run(() => loadDemo(), "正在载入示例数据…")}
                  >
                    载入示例数据
                  </button>
                )}
              </div>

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
        </section>

        <details className="flow-details" id="steps">
          <summary>
            <span className="flow-left">
              <span className="flow-icon">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M4 7h16M4 12h10M4 17h7" />
                </svg>
              </span>
              <b className="flow-title">流程说明</b>
            </span>
            <span className="flow-right">
              <span className="flow-count">4 步</span>
              <span className="flow-chevron-box">
                <svg className="flow-chevron" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M6 9l6 6 6-6" />
                </svg>
              </span>
            </span>
          </summary>

          <div className="flow-body">
            <div className="steps-grid">
              {STEPS.map((step) => (
                <article className="step-card" key={step.index}>
                  <div className="step-top">
                    <span className="step-icon">
                      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M5 12h14M12 5v14" />
                      </svg>
                    </span>
                    <span className="step-index">{step.index}</span>
                  </div>
                  <h3>{step.title}</h3>
                  <p>{step.text}</p>
                </article>
              ))}
            </div>
          </div>
        </details>

        <footer className="site-foot">数字由确定性代码生成 · 不替代研究判断</footer>
      </main>
    </>
  );
}
