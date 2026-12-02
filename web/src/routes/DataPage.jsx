import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { applySettings, fetchPreview, fetchTargets, suggestTypes } from "../api/client.js";
import Stepper from "../components/Stepper.jsx";
import TopBar from "../components/TopBar.jsx";
import TypeTable from "../components/TypeTable.jsx";
import { useSession } from "../state/SessionContext.jsx";

const NON_TARGET_TYPES = new Set(["id", "text", "datetime", "constant"]);

function formatCount(value) {
  return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
}

function Preview({ state, onRetry }) {
  if (state.status === "loading") {
    return (
      <div className="load-status is-loading" role="status">
        <b>正在读取数据预览…</b>
      </div>
    );
  }
  if (state.status === "error") {
    return (
      <div className="load-status is-error" role="alert">
        <b>预览失败</b>
        <span>{state.error}</span>
        <button className="btn btn-secondary" type="button" onClick={onRetry}>
          重试
        </button>
      </div>
    );
  }
  if (!state.data) return null;

  const { rows, columns, n_total_raw } = state.data;
  return (
    <div className="table-wrap">
      <table className="preview-table">
        <thead>
          <tr>
            {columns.map((name) => (
              <th key={name}>{name}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((name) => (
                <td key={name}>{row[name] === null || row[name] === undefined ? "—" : String(row[name])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="table-note">
        仅展示前 {formatCount(rows.length)} 行，共 {formatCount(n_total_raw)} 行。
      </p>
    </div>
  );
}

export default function DataPage() {
  const navigate = useNavigate();
  const { sessionId, context, status, error, adopt, clear } = useSession();

  const [previewState, setPreviewState] = useState({ status: "idle", data: null, error: null });
  const [targetsState, setTargetsState] = useState({ status: "idle", data: null, message: "" });
  const [target, setTarget] = useState("");
  const [positive, setPositive] = useState("");
  const [dedupMode, setDedupMode] = useState("keep");
  const [duplicateId, setDuplicateId] = useState("");
  const [sentinelEnabled, setSentinelEnabled] = useState(false);
  const [sentinelText, setSentinelText] = useState("96,98,-1,0");
  const [sentinelOverridesText, setSentinelOverridesText] = useState("{}");
  const [typeDraft, setTypeDraft] = useState({});
  const [suggestions, setSuggestions] = useState({});
  const [showAllTypes, setShowAllTypes] = useState(false);
  const [aiState, setAiState] = useState({ status: "idle", message: "" });
  const [applyState, setApplyState] = useState({ status: "idle", message: "" });

  // A 变化后，所有控件回填到最新生效口径
  useEffect(() => {
    if (!context) return;
    const settings = context.settings;
    setTarget(context.target.column);
    setPositive(String(context.target.positive ?? ""));
    setDedupMode(settings.dedup_mode);
    setDuplicateId(settings.duplicate_id_column ?? "");
    setSentinelEnabled(settings.sentinel_enabled);
    setSentinelText(
      settings.sentinel_codes.length ? settings.sentinel_codes.join(",") : "96,98,-1,0",
    );
    setSentinelOverridesText(
      Object.keys(settings.sentinel_overrides).length
        ? JSON.stringify(settings.sentinel_overrides)
        : "{}",
    );
    setTypeDraft(settings.type_overrides ?? {});
    setSuggestions({});
  }, [context]);

  useEffect(() => {
    if (!sessionId) return undefined;
    let alive = true;
    setTargetsState({ status: "loading", data: null, message: "" });
    fetchTargets(sessionId)
      .then((data) => {
        if (alive) setTargetsState({ status: "ready", data, message: "" });
      })
      .catch((err) => {
        if (alive) setTargetsState({ status: "error", data: null, message: err.message });
      });
    return () => {
      alive = false;
    };
  }, [sessionId, context?.dataset_instance_id]);

  useEffect(() => {
    if (!sessionId) return undefined;
    let alive = true;
    setPreviewState({ status: "loading", data: null, error: null });
    fetchPreview(sessionId, 20, duplicateId || null)
      .then((data) => {
        if (alive) setPreviewState({ status: "ready", data, error: null });
      })
      .catch((err) => {
        if (alive) setPreviewState({ status: "error", data: null, error: err.message });
      });
    return () => {
      alive = false;
    };
  }, [sessionId, duplicateId]);

  function reloadPreview() {
    if (!sessionId) return;
    setPreviewState({ status: "loading", data: null, error: null });
    fetchPreview(sessionId, 20, duplicateId || null)
      .then((data) => setPreviewState({ status: "ready", data, error: null }))
      .catch((err) => setPreviewState({ status: "error", data: null, error: err.message }));
  }

  function parseSentinel() {
    if (!sentinelEnabled) return { codes: [], overrides: {} };
    const codes = sentinelText
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean)
      .map(Number);
    if (codes.length === 0 || codes.some((code) => Number.isNaN(code))) {
      throw new Error("哨兵码必须是逗号分隔的整数，例如 96,98,-1,0。");
    }
    let overrides;
    try {
      overrides = JSON.parse(sentinelOverridesText || "{}");
    } catch {
      throw new Error('列级覆盖必须是合法 JSON，例如 {"Income": [0]}。');
    }
    if (typeof overrides !== "object" || overrides === null || Array.isArray(overrides)) {
      throw new Error("列级覆盖必须是 JSON 对象，例如 {\"Income\": [0]}。");
    }
    for (const [name, value] of Object.entries(overrides)) {
      overrides[name] = Array.isArray(value) ? value : [value];
    }
    return { codes, overrides };
  }

  async function handleApply() {
    if (!context || !sessionId) return;
    let sentinel;
    try {
      sentinel = parseSentinel();
    } catch (err) {
      setApplyState({ status: "error", message: err.message });
      return;
    }

    const payload = {
      dedup_mode: dedupMode,
      duplicate_id_column: dedupMode === "drop" ? duplicateId || null : null,
      sentinel_enabled: sentinelEnabled,
      sentinel_codes: sentinel.codes,
      sentinel_overrides: sentinel.overrides,
      type_overrides: Object.fromEntries(
        Object.entries(typeDraft).filter(([, value]) => value),
      ),
      target,
      positive: positive === "" ? null : positive,
    };

    setApplyState({ status: "loading", message: "正在应用数据口径…" });
    try {
      const result = await applySettings(sessionId, payload);
      adopt({ session_id: sessionId, context: result.context });
      setApplyState({
        status: "done",
        message: result.a_changed ? "A_i 已更新：旧方案与结果已清空。" : "A_i 未变化。",
      });
    } catch (err) {
      setApplyState({ status: "error", message: err.message });
    }
  }

  async function handleSuggest() {
    if (!sessionId) return;
    setAiState({ status: "loading", message: "" });
    try {
      const data = await suggestTypes(sessionId);
      setSuggestions(data.suggestions);
      setTypeDraft((draft) => ({ ...draft, ...data.suggestions }));
      setAiState({ status: "done", message: data.message });
    } catch (err) {
      setAiState({ status: "error", message: err.message });
    }
  }

  if (status === "loading" && !context) {
    return (
      <>
        <TopBar note="Step 01 · 数据与口径" />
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
        <TopBar note="Step 01 · 数据与口径" />
        <main className="container page">
          <div className="status-card">
            <h2>{status === "error" ? "会话读取失败" : "还没有载入数据"}</h2>
            <p>{status === "error" ? error : "请先上传 CSV 或载入示例数据，再确认数据与口径。"}</p>
            <Link className="btn btn-primary" to="/">
              回到上传
            </Link>
          </div>
        </main>
      </>
    );
  }

  const candidates = targetsState.data?.candidates ?? [];
  const selectedCandidate = candidates.find((item) => item.column === target) ?? null;
  const targetOptions = candidates.length
    ? candidates.map((item) => ({ name: item.column }))
    : context.columns
        .filter((column) => column.n_unique === 2 && !NON_TARGET_TYPES.has(column.type))
        .map((column) => ({ name: column.name }));
  if (!targetOptions.some((column) => column.name === context.target.column)) {
    targetOptions.unshift({ name: context.target.column });
  }

  const sameTarget = target === context.target.column;
  const positiveOptions = selectedCandidate
    ? [selectedCandidate.positive, selectedCandidate.negative]
    : sameTarget
      ? [
          {
            value: context.target.positive,
            label: context.target.positive_label,
            n: context.target.n_positive,
          },
          {
            value: context.target.negative,
            label: context.target.negative_label,
            n: context.target.n_negative,
          },
        ]
      : [];
  const targetLabels = positiveOptions.map((item) => item.label);
  const missingRate = selectedCandidate
    ? selectedCandidate.n_missing / Math.max(1, selectedCandidate.n_total)
    : 0;
  const positiveShare = selectedCandidate
    ? (selectedCandidate.positive.n /
        Math.max(1, selectedCandidate.positive.n + selectedCandidate.negative.n)) *
      100
    : 0;
  const busy = applyState.status === "loading";

  const duplicates = previewState.data?.duplicates;
  let duplicateHint = "正在统计重复行…";
  if (duplicates) {
    const full = formatCount(duplicates.full);
    duplicateHint =
      duplicates.with_ignore === null || duplicates.with_ignore === undefined
        ? `全列完全重复 ${full} 行；去重按原始值判断，发生在哨兵转换之前。`
        : `全列完全重复 ${full} 行；忽略 ${duplicates.ignore_column} 后重复 ${formatCount(
            duplicates.with_ignore,
          )} 行。`;
  }

  function sourceFor(name, value) {
    if (!value) return name === context.target.column ? "目标列" : "自动";
    if (suggestions[name] === value) return "AI 建议";
    if (
      context.settings.type_overrides[name] === value &&
      context.settings.type_override_sources[name] === "llm"
    ) {
      return "AI 建议";
    }
    return "人工";
  }

  return (
    <>
      <TopBar note="Step 01 · 数据与口径" />

      <main className="container page">
        <div className="page-head">
          <Link className="back-link" to="/">
            ← 返回上传
          </Link>
          <p className="kicker">STEP 01 · DATA</p>
          <h1>数据与口径</h1>
          <p className="lede">确认文件契约、目标、类型、去重与哨兵，生成这一份数据的 A。</p>
          <Stepper active={0} />
        </div>

        <section className="card">
          <div className="card-head">
            <h2>文件契约</h2>
            <span className="badge badge-ok">A_i {context.dataset_instance_short}</span>
          </div>
          <dl className="facts">
            <div>
              <dt>文件</dt>
              <dd>{context.file.name}</dd>
            </div>
            <div>
              <dt>编码</dt>
              <dd>{context.file.encoding ?? "—"}</dd>
            </div>
            <div>
              <dt>原始行数</dt>
              <dd className="num">{formatCount(context.file.n_total_raw)}</dd>
            </div>
            <div>
              <dt>列数</dt>
              <dd className="num">{formatCount(context.file.n_columns)}</dd>
            </div>
            <div>
              <dt>工作行数</dt>
              <dd className="num">{formatCount(context.file.n_total)}</dd>
            </div>
            <div>
              <dt>去重排除</dt>
              <dd className="num">{formatCount(context.excluded_duplicates)}</dd>
            </div>
            <div>
              <dt>目标列</dt>
              <dd>
                {context.target.column}（{context.target.positive_label} / {context.target.negative_label}）
              </dd>
            </div>
            <div>
              <dt>目标缺失</dt>
              <dd className="num">{formatCount(context.target.n_missing)}</dd>
            </div>
          </dl>
        </section>

        <details className="card preview-card">
          <summary className="preview-summary">
            <div>
              <h2>数据预览</h2>
              <p className="preview-summary-sub">原始表只读；展开查看前 20 行。</p>
            </div>
            <span className="preview-summary-right">
              前 20 行 · 原始表
              <svg className="preview-chevron" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M6 9l6 6 6-6" />
              </svg>
            </span>
          </summary>
          <div className="preview-body">
            <Preview state={previewState} onRetry={reloadPreview} />
          </div>
        </details>

        <TypeTable
          columns={context.columns}
          draft={typeDraft}
          suggestions={suggestions}
          showAll={showAllTypes}
          aiState={aiState}
          onChange={(name, value) =>
            setTypeDraft((draft) => ({ ...draft, [name]: value }))
          }
          onSuggest={handleSuggest}
          onToggleAll={() => setShowAllTypes((value) => !value)}
          sourceFor={sourceFor}
        />

        <div className="bottom-grid">
          <section className="card">
            <div className="card-head">
              <h2>数据口径</h2>
              <span className="card-note">{dedupMode === "drop" ? "剔除重复" : "保留重复"}</span>
            </div>

            <div className="field">
              <span>行级去重</span>
              <div className="segmented">
                <button
                  type="button"
                  className={dedupMode === "drop" ? "is-active" : ""}
                  aria-pressed={dedupMode === "drop"}
                  onClick={() => setDedupMode("drop")}
                >
                  剔除重复行
                </button>
                <button
                  type="button"
                  className={dedupMode === "keep" ? "is-active" : ""}
                  aria-pressed={dedupMode === "keep"}
                  onClick={() => {
                    setDedupMode("keep");
                    setDuplicateId("");
                  }}
                >
                  保留重复行
                </button>
              </div>
            </div>

            <label className="field">
              <span>判断重复的 ID 列</span>
              <select
                value={duplicateId}
                disabled={dedupMode === "keep"}
                onChange={(event) => setDuplicateId(event.target.value)}
              >
                <option value="">无 ID 列（按全部列判断）</option>
                {context.columns.map((column) => (
                  <option key={column.name} value={column.name}>
                    {column.name}
                  </option>
                ))}
              </select>
            </label>
            <p className="hint">{duplicateHint}</p>

            <div className="divider" />

            <div className="toggle-row">
              <span>启用哨兵码排除</span>
              <button
                type="button"
                role="switch"
                aria-checked={sentinelEnabled}
                className={sentinelEnabled ? "toggle is-on" : "toggle"}
                onClick={() => setSentinelEnabled((value) => !value)}
              >
                <span />
              </button>
            </div>

            <label className="field">
              <span>全局哨兵码（逗号分隔）</span>
              <input
                type="text"
                value={sentinelText}
                disabled={!sentinelEnabled}
                onChange={(event) => setSentinelText(event.target.value)}
              />
            </label>

            <label className="field">
              <span>列级覆盖（JSON，可留空）</span>
              <input
                type="text"
                value={sentinelOverridesText}
                disabled={!sentinelEnabled}
                onChange={(event) => setSentinelOverridesText(event.target.value)}
              />
            </label>
            <p className="hint">默认关闭；只有确认这些码表示缺失时才开启。</p>
          </section>

          <section className="card">
            <div className="card-head">
              <h2>目标与正类</h2>
              <span className="card-note">{context.target.confirmed ? "已确认" : "待确认"}</span>
            </div>

            <label className="field">
              <span>目标变量</span>
              <select
                value={target}
                disabled={busy}
                onChange={(event) => {
                  const next = event.target.value;
                  setTarget(next);
                  const candidate = candidates.find((item) => item.column === next);
                  setPositive(candidate ? String(candidate.positive.value) : "");
                }}
              >
                {targetOptions.map((column) => (
                  <option key={column.name} value={column.name}>
                    {column.name}
                  </option>
                ))}
              </select>
            </label>
            <p className="hint">
              {candidates.length
                ? `候选 ${candidates.length} 个二分类列；当前 ${target} 为 ${targetLabels.join(" / ")}。`
                : targetsState.status === "error"
                  ? "候选目标读取失败；仍可先应用当前目标。"
                  : "正在读取候选目标…"}
            </p>

            <label className="field">
              <span>正类</span>
              <select
                value={positive}
                disabled={busy || positiveOptions.length === 0}
                onChange={(event) => setPositive(event.target.value)}
              >
                {positiveOptions.map((item, index) => (
                  <option key={`${String(item.value)}-${index}`} value={String(item.value ?? "")}>
                    {item.label}（{item.n}）
                  </option>
                ))}
              </select>
            </label>
            <p className="hint">
              {selectedCandidate
                ? `映射：${selectedCandidate.positive.label} → 正类，${selectedCandidate.negative.label} → 负类。`
                : sameTarget
                  ? `映射：${context.target.positive_label} → 正类，${context.target.negative_label} → 负类。`
                  : "正类由系统按取值与频数自动判定，应用后可调整。"}
            </p>

            {selectedCandidate && (
              <div className="target-checks">
                <div className="check-line">
                  <span className="check-dot" aria-hidden="true" />
                  恰好二分类 · {targetLabels.join(" / ")}
                  <b>通过</b>
                </div>
                <div className="check-line">
                  <span className="check-dot" aria-hidden="true" />
                  目标缺失 {selectedCandidate.n_missing} 行 · complete-case
                  <b>{selectedCandidate.n_missing ? "已排除" : "无缺失"}</b>
                </div>
                <div className="group-block">
                  <div className="group-head">
                    <span>分析样本</span>
                    <b className="num">
                      {selectedCandidate.positive.n + selectedCandidate.negative.n}
                    </b>
                  </div>
                  <div className="dist-bar">
                    <i style={{ width: `${positiveShare}%` }} />
                  </div>
                  <div className="group-legend">
                    <span>
                      <b className="num">{selectedCandidate.positive.n}</b>{" "}
                      {selectedCandidate.positive.label} · {positiveShare.toFixed(1)}%
                    </span>
                    <span>
                      <b className="num">{selectedCandidate.negative.n}</b>{" "}
                      {selectedCandidate.negative.label} · {(100 - positiveShare).toFixed(1)}%
                    </span>
                  </div>
                </div>
                {missingRate >= 0.4 && (
                  <p className="hint is-error">目标缺失 ≥40%：应用后无法生成正式证据包。</p>
                )}
              </div>
            )}
          </section>
        </div>

        <div className="apply-bar">
          <button className="btn btn-primary" type="button" onClick={handleApply} disabled={busy || !target}>
            {busy ? "正在应用…" : "应用数据口径"}
          </button>
          <span
            className={
              applyState.status === "done"
                ? "status-line is-ok"
                : applyState.status === "error"
                  ? "status-line is-error"
                  : "status-line"
            }
            role="status"
            aria-live="polite"
          >
            {applyState.message || "确认后生成 A_i；A 一变，旧方案与结果会被清空。"}
          </span>
          <button
            className="btn btn-secondary"
            type="button"
            disabled={!context.target.confirmed}
            title={context.target.confirmed ? "进入分析意图" : "请先应用数据口径确认目标"}
            onClick={() => navigate("/intent")}
          >
            下一步：选择意图
          </button>
          <button className="btn btn-secondary" type="button" onClick={clear}>
            重新上传
          </button>
        </div>
      </main>
    </>
  );
}
